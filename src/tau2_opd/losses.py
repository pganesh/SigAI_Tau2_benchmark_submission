"""Hybrid OPSD + Dr.GRPO advantages, Schulman k3 replay KL, and chunked logprobs.

Pure-Python math helpers are decoupled from PyTorch so CPU unit tests can verify
every edge case locally (even without torch installed), while PyTorch kernels
provide memory-safe chunked logprobs for 12k-token Qwen3-14B sequences on 1x 80GB.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple


def compute_dr_grpo_group_advantages(rewards: Sequence[float]) -> List[float]:
    """Dr.GRPO mean-centered group advantage (avoids std-division noise spikes).

    Returns r_i - mean(r). When all rollouts in a group fail (0/4), returns
    [0.0, 0.0, 0.0, 0.0] so Frontier-Guided OPSD still drives learning cleanly.
    """
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    return [float(r) - mean_r for r in rewards]


def compute_hybrid_token_advantages(
    reward: float,
    grpo_group_adv: float,
    assistant_mask: Sequence[int],
    turn_indices: Sequence[int],
    student_old_logprobs: Sequence[float],
    teacher_logprobs: Optional[Sequence[float]],
    opsd_weight: float = 1.0,
    grpo_weight: float = 0.5,
    opsd_adv_clip: float = 5.0,
    first_error_turn: int = -1,
    gate_by_first_error_turn: bool = True,
) -> List[float]:
    """Combine dense token-level OPSD advantages with sparse Dr.GRPO outcome bonus.

    - Passing rollouts (reward > 0.5): skips OPSD (teacher_logprobs may be None),
      reinforces winning assistant tokens with `grpo_weight * grpo_group_adv`.
    - Failing rollouts (reward <= 0.5): combines clipped token-level reverse-KL
      advantage `log p_self(y_t | x, critique) - log p_old(y_t | x)` with the
      group outcome advantage. When `gate_by_first_error_turn=True` and
      `first_error_turn >= 0`, OPSD is computed ONLY on `first_error_turn`
      (zeroing out both earlier valid turns and broken downstream turns after
      the error so the privileged teacher never scores corrupted states).
    """
    n = len(assistant_mask)
    advantages = [0.0] * n
    is_pass = reward > 0.5

    for t in range(n):
        if assistant_mask[t] == 0:
            continue

        grpo_term = grpo_weight * grpo_group_adv
        if is_pass or teacher_logprobs is None:
            advantages[t] = grpo_term
            continue

        if gate_by_first_error_turn and first_error_turn >= 0:
            if turn_indices[t] >= 0 and turn_indices[t] != first_error_turn:
                advantages[t] = grpo_term
                continue

        raw_opsd = float(teacher_logprobs[t]) - float(student_old_logprobs[t])
        clipped_opsd = max(-opsd_adv_clip, min(opsd_adv_clip, raw_opsd))
        advantages[t] = opsd_weight * clipped_opsd + grpo_term

    return advantages


def schulman_k3_kl_scalar(logp_student: float, logp_teacher: float) -> float:
    """Unbiased, non-negative Schulman k3 estimator for reverse-KL KL(student || teacher).

    k3 = exp(logp_teacher - logp_student) - (logp_teacher - logp_student) - 1 >= 0.
    Clamped in log-ratio to prevent overflow on extreme outliers.
    """
    delta = max(-20.0, min(20.0, logp_teacher - logp_student))
    return math.exp(delta) - delta - 1.0


def should_skip_group_for_all_pass(
    rewards: Sequence[float], skip_all_pass: bool = True
) -> bool:
    """Skip 4/4 all-pass groups (zero GRPO variance & no errors to critique).

    Crucially, NEVER skips 0/4 all-fail groups because Frontier-Guided OPSD extracts
    maximum learning signal from them!
    """
    if not skip_all_pass or not rewards:
        return False
    return all(r > 0.5 for r in rewards)


# ---------------------------------------------------------------------------
# PyTorch GPU kernels (imported lazily so CPU tests work without torch)
# ---------------------------------------------------------------------------


def compute_chunked_token_logprobs(
    model: Any,
    input_ids: Any,
    chunk_size: int = 512,
    requires_grad: bool = True,
    active_mask: Optional[Any] = None,
) -> Any:
    """Compute per-token logprobs log p(x_t | x_<t) without materializing [T, V] logits.

    For Qwen3-14B (V=151,936) and T=12,288, full fp32 logits take ~7.5GB per sequence.
    Computing `lm_head` + `log_softmax` in chunks of 512 tokens keeps peak logit VRAM
    under ~600MB on a single 80GB Colab GPU.

    When `active_mask` (length T, 1 on assistant tokens / 0 on prompt+tool tokens) is
    provided, `lm_head` + `log_softmax` run ONLY on active positions (~5-6x faster
    Phase C/D with bit-for-bit identical gradients on all masked tokens).

    Args:
        model: CausalLM (or PEFT-wrapped CausalLM) with `.base_model` / `.lm_head`.
        input_ids: LongTensor of shape [1, T].
        chunk_size: Number of sequence positions processed per lm_head chunk.
        requires_grad: Whether gradients flow through hidden states & lm_head.
        active_mask: Optional 1D mask (list or Tensor of length T); positions with
            value <= 0 skip `lm_head` and receive 0.0.

    Returns:
        FloatTensor of shape [T], where index 0 is 0.0 and index t >= 1 is
        log p(input_ids[0, t] | input_ids[0, :t]) (on active positions).
    """
    import torch
    import torch.nn.functional as F

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"Expected input_ids shape [1, T], got {tuple(input_ids.shape)}")

    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    with ctx:
        # Access backbone hidden states directly to avoid allocating full [1, T, V] logits
        base_transformer = _resolve_transformer_backbone(model)
        lm_head = _resolve_lm_head(model)

        outputs = base_transformer(
            input_ids=input_ids,
            use_cache=False,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state  # [1, T, H]
        seq_len = hidden.shape[1]

        if seq_len <= 1:
            return torch.zeros(seq_len, device=input_ids.device, dtype=torch.float32)

        # Shift: hidden[:, t] predicts target input_ids[:, t + 1]
        shift_hidden = hidden[0, :-1, :]  # [T - 1, H]
        shift_targets = input_ids[0, 1:]  # [T - 1]

        if active_mask is not None:
            mask_t = (
                active_mask.to(device=input_ids.device, dtype=torch.float32)
                if torch.is_tensor(active_mask)
                else torch.tensor(active_mask, device=input_ids.device, dtype=torch.float32)
            )
            if mask_t.ndim != 1 or mask_t.shape[0] != seq_len:
                raise ValueError(
                    f"active_mask must have shape [{seq_len}], got {tuple(mask_t.shape)}"
                )
            active_idx = torch.nonzero(mask_t[1:] > 0.0, as_tuple=False).squeeze(-1)
            if active_idx.numel() == 0:
                return torch.zeros(seq_len, device=input_ids.device, dtype=torch.float32)
            sel_hidden = shift_hidden.index_select(0, active_idx)
            sel_targets = shift_targets.index_select(0, active_idx)
            n_sel = sel_hidden.shape[0]
            logp_chunks: List[Any] = []
            for start in range(0, n_sel, chunk_size):
                end = min(start + chunk_size, n_sel)
                h_chunk = sel_hidden[start:end, :]
                t_chunk = sel_targets[start:end]
                logits_chunk = lm_head(h_chunk).float()  # [C, V]
                log_probs = F.log_softmax(logits_chunk, dim=-1)
                selected = log_probs.gather(dim=-1, index=t_chunk.unsqueeze(-1)).squeeze(-1)
                logp_chunks.append(selected)
            active_logps = torch.cat(logp_chunks, dim=0)
            out = torch.zeros(seq_len, device=input_ids.device, dtype=torch.float32)
            return out.scatter(0, active_idx + 1, active_logps)

        logp_chunks = []
        for start in range(0, seq_len - 1, chunk_size):
            end = min(start + chunk_size, seq_len - 1)
            h_chunk = shift_hidden[start:end, :]
            t_chunk = shift_targets[start:end]
            logits_chunk = lm_head(h_chunk).float()  # [C, V]
            log_probs = F.log_softmax(logits_chunk, dim=-1)
            selected = log_probs.gather(dim=-1, index=t_chunk.unsqueeze(-1)).squeeze(-1)
            logp_chunks.append(selected)

        zero_first = torch.zeros(1, device=input_ids.device, dtype=torch.float32)
        if logp_chunks:
            return torch.cat([zero_first] + logp_chunks, dim=0)
        return zero_first


def _resolve_transformer_backbone(model: Any) -> Any:
    """Unwrap PEFT + Qwen3ForCausalLM cleanly to reach the `.model` backbone."""
    cur = model
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    if hasattr(cur, "model"):
        return cur.model
    raise AttributeError("Could not locate transformer backbone `.model` on model.")


def _resolve_lm_head(model: Any) -> Any:
    cur = model
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    if hasattr(cur, "lm_head"):
        return cur.lm_head
    return cur.get_output_embeddings()


@dataclass
class LossBreakdown:
    total_loss: float
    policy_loss: float
    kl_ref_loss: float
    mean_ratio: float
    clip_fraction: float
    sft_loss: float = 0.0


def compute_dapo_clipped_loss(
    student_logprobs: Any,
    old_logprobs: Any,
    advantages: Any,
    assistant_mask: Any,
    ref_logprobs: Optional[Any] = None,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_ref_weight: float = 0.02,
    positive_sft_weight: float = 0.0,
    is_positive_example: bool = False,
    normalize_by_active_tokens: bool = True,
) -> Tuple[Any, LossBreakdown]:
    """Compute asymmetric DAPO-clipped policy loss + positive NLL anchor + ref KL.

    - When `normalize_by_active_tokens=True`, the clipped policy loss is divided by the
      count of masked tokens that actually carry non-zero advantage (so post-error gated
      OPSD turns are not diluted 3-5x by zero-advantage earlier turns).
    - When `is_positive_example=True` and `positive_sft_weight > 0`, adds a mild NLL
      self-imitation anchor `-positive_sft_weight * mean(log p_student)` on passing
      rollouts (including 4/4 all-pass groups) to reinforce winning multi-turn tool chains
      and prevent negative-gradient probability leakage.
    """
    import torch

    mask = assistant_mask.float()
    denom = mask.sum().clamp(min=1.0)

    if normalize_by_active_tokens:
        active_mask = mask * (advantages.abs() > 1e-8).float()
        active_count = active_mask.sum()
        policy_denom = active_count.clamp(min=1.0) if float(active_count.item()) > 0.0 else denom
    else:
        policy_denom = denom

    log_ratio = (student_logprobs - old_logprobs).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)

    surr1 = ratio * advantages
    surr2 = clipped_ratio * advantages
    policy_loss = -(torch.minimum(surr1, surr2) * mask).sum() / policy_denom

    sft_loss = torch.tensor(0.0, device=student_logprobs.device, dtype=torch.float32)
    if is_positive_example and positive_sft_weight > 0.0:
        sft_loss = -(student_logprobs * mask).sum() / denom

    kl_loss = torch.tensor(0.0, device=student_logprobs.device, dtype=torch.float32)
    if ref_logprobs is not None and kl_ref_weight > 0.0:
        delta = (ref_logprobs - student_logprobs).clamp(-20.0, 20.0)
        k3 = torch.exp(delta) - delta - 1.0
        kl_loss = (k3 * mask).sum() / denom

    total = policy_loss + positive_sft_weight * sft_loss + kl_ref_weight * kl_loss

    with torch.no_grad():
        clipped = ((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float()
        clip_frac = ((clipped * mask).sum() / denom).item()
        mean_ratio = ((ratio * mask).sum() / denom).item()

    return total, LossBreakdown(
        total_loss=float(total.detach().item()),
        policy_loss=float(policy_loss.detach().item()),
        kl_ref_loss=float(kl_loss.detach().item()),
        mean_ratio=mean_ratio,
        clip_fraction=clip_frac,
        sft_loss=float(sft_loss.detach().item()),
    )


def compute_replay_reverse_kl_loss(
    student_logprobs: Any,
    frozen_airline_logprobs: Any,
    assistant_mask: Any,
) -> Any:
    """Unbiased Schulman k3 reverse-KL KL(pi_student || pi_airline_frozen) for Stage 2."""
    import torch

    mask = assistant_mask.float()
    denom = mask.sum().clamp(min=1.0)
    delta = (frozen_airline_logprobs - student_logprobs).clamp(-20.0, 20.0)
    k3 = torch.exp(delta) - delta - 1.0
    return (k3 * mask).sum() / denom
