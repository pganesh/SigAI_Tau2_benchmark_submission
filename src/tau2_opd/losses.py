"""Hybrid OPSD + Dr.GRPO advantages, Schulman k3 replay KL, and chunked logprobs.

Pure-Python math helpers are decoupled from PyTorch so CPU unit tests can verify
every edge case locally (even without torch installed), while PyTorch kernels
provide memory-safe chunked logprobs for 12k-token Qwen3-14B sequences on 1x 80GB.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


_SHAPING_MUTATING_TOOLS = {
    "book_reservation",
    "cancel_reservation",
    "update_reservation_flights",
    "update_reservation_passengers",
    "update_reservation_baggages",
    "send_certificate",
    "refuel_data",
    "resume_line",
    "suspend_line",
    "enable_roaming",
    "disable_roaming",
    "send_payment_request",
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
}

_PLACEHOLDER_EXACT = {
    "user_id",
    "reservation_id",
    "payment_id",
    "flight_number",
    "unknown",
    "placeholder",
    "tbd",
    "xxx",
    "your_user_id",
    "your_reservation_id",
}
_PLACEHOLDER_BRACKET_RE = re.compile(r"^(?:<[a-zA-Z0-9_ -]+>|\[[a-zA-Z0-9_ -]+\])$")


def _contains_placeholder_value(obj: Any) -> bool:
    if isinstance(obj, str):
        s = obj.strip()
        if not s:
            return False
        if s.lower() in _PLACEHOLDER_EXACT:
            return True
        return bool(_PLACEHOLDER_BRACKET_RE.match(s))
    if isinstance(obj, dict):
        return any(_contains_placeholder_value(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_placeholder_value(v) for v in obj)
    return False


def compute_shaped_episode_reward(
    ep: Any,
    enabled: bool = True,
    penalty_dropped_rt_legs: float = 0.50,
    penalty_spurious_mutation: float = 0.25,
    penalty_missed_mutation: float = 0.25,
    penalty_premature_transfer: float = 0.25,
    penalty_max_turns_loop: float = 0.25,
    penalty_runaway_think: float = 0.15,
    penalty_placeholder_args: float = 0.20,
    bonus_partial_env_assertions: float = 0.25,
) -> Tuple[float, List[str]]:
    """Deterministic verifier-shaped reward for Dr.GRPO advantages ONLY.

    ALL penalties apply ONLY to failed episodes (`base_reward <= 0.5`) so passing
    trajectories NEVER get punished for deep `<think>` reasoning (preventing
    empty-`<think>` reward hacking).
      1. Dropped round-trip legs in `update_reservation_flights` (-0.50)
      2. Spurious `send_certificate` OR mutating on a refusal/no-mutation task (-0.25)
      3. Missed mutation: required a mutating tool, executed zero mutating tools (-0.25)
      4. Malformed unclosed `<think>` (missing `</think>`) on a failed episode (-0.15)
      5. Placeholder tool arguments (e.g. `"user_id"`, `"<reservation_id>"`) (-0.20)
    """
    base_reward = float(ep.reward)
    if not enabled:
        return base_reward, []

    penalties: List[str] = []
    shaped = base_reward

    expected_actions: List[Dict[str, Any]] = list(getattr(ep, "expected_actions", None) or [])
    details: Dict[str, Any] = dict(getattr(ep, "eval_details", None) or {})
    executed_actions: List[Dict[str, Any]] = list(details.get("executed_actions") or [])
    if not executed_actions:
        for t in getattr(ep, "turns", None) or []:
            if getattr(t, "role", None) == "assistant" and getattr(t, "tool_calls", None):
                executed_actions.extend(t.tool_calls)

    # 1. Dropped round-trip legs on update_reservation_flights
    if penalty_dropped_rt_legs > 0.0 and base_reward <= 0.5:
        exp_rt_counts: Dict[str, int] = {}
        for act in expected_actions:
            if str(act.get("name", "")) == "update_reservation_flights":
                args = act.get("arguments") or {}
                rid = str(args.get("reservation_id", "")).strip()
                fls = args.get("flights") or []
                if rid and isinstance(fls, list) and len(fls) >= 2:
                    exp_rt_counts[rid] = max(exp_rt_counts.get(rid, 0), len(fls))
        saw_round_trip_tool_out = any(
            getattr(t, "role", None) == "tool"
            and "round_trip" in str(getattr(t, "content", ""))
            for t in (getattr(ep, "turns", None) or [])
        )
        dropped_rt = False
        for act in executed_actions:
            if str(act.get("name", "")) != "update_reservation_flights":
                continue
            args = act.get("arguments") or {}
            rid = str(args.get("reservation_id", "")).strip()
            fls = args.get("flights") or []
            if isinstance(fls, list):
                if rid in exp_rt_counts and len(fls) < exp_rt_counts[rid]:
                    dropped_rt = True
                    break
                if saw_round_trip_tool_out and len(fls) == 1:
                    dropped_rt = True
                    break
        if dropped_rt:
            shaped -= float(penalty_dropped_rt_legs)
            penalties.append("dropped_roundtrip_legs")

    # 2 & 3. Symmetric mutation shaping on failed episodes (spurious vs. missed mutation)
    if base_reward <= 0.5 and (
        penalty_spurious_mutation > 0.0 or penalty_missed_mutation > 0.0
    ):
        exp_names = [
            str(a.get("name", ""))
            for a in expected_actions
            if str(a.get("requestor", "assistant")) != "user"
        ]
        exec_names = [
            str(a.get("name", ""))
            for a in executed_actions
            if str(a.get("requestor", "assistant")) != "user"
        ]
        spurious_cert = "send_certificate" in exec_names and "send_certificate" not in exp_names
        exp_has_mut = any(n in _SHAPING_MUTATING_TOOLS for n in exp_names)
        exec_has_mut = any(n in _SHAPING_MUTATING_TOOLS for n in exec_names)
        illegal_mut_on_refusal = (not exp_has_mut) and exec_has_mut
        if penalty_spurious_mutation > 0.0 and (spurious_cert or illegal_mut_on_refusal):
            shaped -= float(penalty_spurious_mutation)
            penalties.append(
                "spurious_send_certificate" if spurious_cert else "mutation_on_refusal"
            )
        elif penalty_missed_mutation > 0.0 and exp_has_mut and (not exec_has_mut):
            shaped -= float(penalty_missed_mutation)
            penalties.append("missed_mutation")

    # 3b. Premature transfer_to_human_agents on failed episode when transfer was NOT expected
    if penalty_premature_transfer > 0.0 and base_reward <= 0.5:
        exp_names_tr = {str(a.get("name", "")) for a in expected_actions}
        exec_names_tr = {str(a.get("name", "")) for a in executed_actions}
        if (
            "transfer_to_human_agents" in exec_names_tr
            and "transfer_to_human_agents" not in exp_names_tr
        ):
            shaped -= float(penalty_premature_transfer)
            penalties.append("premature_transfer")

    # 3c. Tool-spam / max_turns loop penalty on failed episodes
    if (
        penalty_max_turns_loop > 0.0
        and base_reward <= 0.5
        and str(getattr(ep, "terminated_reason", "")) == "max_turns"
    ):
        shaped -= float(penalty_max_turns_loop)
        penalties.append("max_turns_loop")

    # 4. Malformed unclosed <think> (missing </think>) — ONLY on failed episodes!
    # Never penalize passing rollouts or normal forced_close_think, or RL reward-hacks
    # <think> into empty `<think>\n\n</think>`.
    if penalty_runaway_think > 0.0 and base_reward <= 0.5:
        has_missing_close_think = False
        for t in getattr(ep, "turns", None) or []:
            if getattr(t, "role", None) != "assistant":
                continue
            content = str(getattr(t, "content", ""))
            if "<think>" in content and "</think>" not in content:
                has_missing_close_think = True
                break
        if has_missing_close_think:
            shaped -= float(penalty_runaway_think)
            penalties.append("missing_close_think")

    # 4. Placeholder tool arguments
    if penalty_placeholder_args > 0.0 and base_reward <= 0.5:
        if any(
            _contains_placeholder_value(act.get("arguments"))
            for act in executed_actions
            if isinstance(act, dict)
        ):
            shaped -= float(penalty_placeholder_args)
            penalties.append("placeholder_args")

    # 5. Bounded partial-credit bonus for multi-assertion Telecom tasks (ONLY on clean
    #    failed episodes, capped strictly < 0.45 so a failure never outranks a 1.0 pass!)
    if (
        bonus_partial_env_assertions > 0.0
        and base_reward <= 0.5
        and str(getattr(ep, "terminated_reason", "")) in ("user_stop", "agent_transfer")
        and details.get("action_match") is not False
    ):
        env_asserts = details.get("env_assertions") or []
        if isinstance(env_asserts, list) and len(env_asserts) >= 2:
            n_met = sum(1 for a in env_asserts if isinstance(a, dict) and a.get("met"))
            if 0 < n_met < len(env_asserts):
                credit = min(0.45, float(bonus_partial_env_assertions) * (n_met / len(env_asserts)))
                shaped += credit
                penalties.append(f"partial_env_assertions_{n_met}of{len(env_asserts)}")

    return shaped, penalties


def compute_dr_grpo_group_advantages(
    rewards: Sequence[float],
    valid_mask: Optional[Sequence[bool]] = None,
) -> List[float]:
    """Dr.GRPO mean-centered group advantage (avoids std-division noise spikes).

    Returns r_i - mean(r). When `valid_mask` is supplied (e.g., to exclude rollouts
    aborted by transient Gemini 504 user-simulator timeouts), the group mean is
    computed strictly over valid rollouts and invalid rollouts receive 0.0 advantage.
    """
    if not rewards:
        return []
    if valid_mask is None:
        mean_r = sum(rewards) / len(rewards)
        return [float(r) - mean_r for r in rewards]
    valid_rewards = [float(r) for r, ok in zip(rewards, valid_mask) if ok]
    if len(valid_rewards) < 2:
        return [0.0 for _ in rewards]
    mean_r = sum(valid_rewards) / len(valid_rewards)
    return [float(r) - mean_r if ok else 0.0 for r, ok in zip(rewards, valid_mask)]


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


_VISION_NAME_TOKENS = (
    "visual",
    "vision_tower",
    "vision_model",
    "multi_modal_projector",
)


def freeze_vision_modules(model: Any) -> int:
    """Freeze any vision-encoder / multimodal-projector parameters so LoRA & grads stay text-only."""
    frozen = 0
    for name, param in model.named_parameters():
        lname = name.lower()
        if any(tok in lname for tok in _VISION_NAME_TOKENS):
            param.requires_grad = False
            frozen += 1
    return frozen


def assert_no_vision_trainable_params(model: Any) -> None:
    """Guardrail: ensure zero trainable LoRA or base weights live inside vision modules."""
    bad = [
        name
        for name, p in model.named_parameters()
        if getattr(p, "requires_grad", False)
        and any(tok in name.lower() for tok in _VISION_NAME_TOKENS)
    ]
    if bad:
        raise RuntimeError(
            f"Unexpected trainable vision parameters detected ({len(bad)}): {bad[:5]}"
        )


def load_text_model_and_tokenizer(
    model_id: str,
    dtype: Any,
    attn_implementation: str = "sdpa",
    device_map: Any = None,
) -> Tuple[Any, Any]:
    """Load a CausalLM (e.g. Qwen3-14B) or native VLM text backbone (e.g. Qwen/Qwen3.5-9B).

    Automatically falls back from `AutoModelForCausalLM` to `AutoModelForImageTextToText`
    (for `Qwen3_5ForConditionalGeneration`) and freezes any vision tower parameters.
    """
    import transformers  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    load_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "attn_implementation": attn_implementation,
        "trust_remote_code": True,
    }
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    model = None
    last_exc: Optional[Exception] = None
    candidate_classes = [AutoModelForCausalLM]
    for cls_name in (
        "AutoModelForImageTextToText",
        "AutoModelForMultimodalLM",
        "AutoModelForVision2Seq",
    ):
        cls = getattr(transformers, cls_name, None)
        if cls is not None:
            candidate_classes.append(cls)

    for cls in candidate_classes:
        try:
            model = cls.from_pretrained(model_id, **load_kwargs)
            break
        except ValueError as exc:
            last_exc = exc
            continue

    if model is None:
        raise RuntimeError(
            f"Failed to load model '{model_id}' with any AutoModel class: {last_exc}"
        ) from last_exc

    n_frozen = freeze_vision_modules(model)
    if hasattr(model, "config"):
        model.config.use_cache = False
        text_cfg = getattr(model.config, "text_config", None)
        if text_cfg is not None:
            text_cfg.use_cache = False
    print(
        f"[model] Loaded {type(model).__name__} from '{model_id}' "
        f"(vision params frozen={n_frozen})",
        flush=True,
    )
    return model, tokenizer


def _resolve_transformer_backbone(model: Any) -> Any:
    """Unwrap PEFT + Qwen3ForCausalLM or Qwen3_5ForConditionalGeneration cleanly to reach the text backbone."""
    cur = model
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    # Multimodal conditional generation (e.g. Qwen3_5ForConditionalGeneration):
    # cur.model is Qwen3_5Model -> cur.model.language_model is Qwen3_5TextModel
    if hasattr(cur, "model") and hasattr(cur.model, "language_model"):
        lm = cur.model.language_model
        return lm.model if hasattr(lm, "model") else lm
    if hasattr(cur, "language_model"):
        lm = cur.language_model
        return lm.model if hasattr(lm, "model") else lm
    if hasattr(cur, "model"):
        return cur.model
    raise AttributeError(
        f"Could not locate text transformer backbone on {type(cur).__name__}."
    )


def _resolve_lm_head(model: Any) -> Any:
    cur = model
    if hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    if hasattr(cur, "lm_head") and cur.lm_head is not None:
        return cur.lm_head
    if hasattr(cur, "language_model") and hasattr(cur.language_model, "lm_head"):
        return cur.language_model.lm_head
    out_emb = cur.get_output_embeddings()
    if out_emb is not None:
        return out_emb
    raise AttributeError(f"Could not locate lm_head on {type(cur).__name__}.")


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
    token_norm_scale: Optional[float] = None,
) -> Tuple[Any, LossBreakdown]:
    """Compute asymmetric DAPO-clipped policy loss + positive NLL anchor + ref KL.

    - When `token_norm_scale` is provided (true Dr.GRPO constant/batch-mean token
      scaling), `policy_loss` divides by `token_norm_scale` instead of each
      episode's own token length. This eliminates the 5-10x per-token gradient
      amplification that causes short empty-`<think>` trajectories to collapse CoT.
    - When `token_norm_scale is None` and `normalize_by_active_tokens=True`, divides
      by the episode's own active token count (legacy per-sequence normalization).
    - When `is_positive_example=True` and `positive_sft_weight > 0`, adds a mild NLL
      self-imitation anchor `-positive_sft_weight * mean(log p_student)` on passing
      rollouts.
    """
    import torch

    mask = assistant_mask.float()
    denom = mask.sum().clamp(min=1.0)

    if token_norm_scale is not None and float(token_norm_scale) > 0.0:
        policy_denom = torch.tensor(
            float(token_norm_scale),
            device=student_logprobs.device,
            dtype=torch.float32,
        )
    elif normalize_by_active_tokens:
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


def compute_weighted_sft_nll_loss(
    student_logprobs: Any,
    token_weights: Any,
) -> Any:
    """Weighted assistant-only negative log-likelihood for cold-start SFT."""
    w = token_weights.float()
    denom = w.sum().clamp(min=1.0)
    return -(student_logprobs * w).sum() / denom
