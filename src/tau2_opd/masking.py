"""Assistant-only token masking, privileged prompt alignment, and <think> capping.

Design invariant (critical for white-box OPSD):
  For a multi-turn trajectory T = [system, u_1, a_1, tool_1, ..., a_K],
  the privileged self-teacher sees ONLY an augmented system prompt:
    T_priv = [system + privileged_guidance, u_1, a_1, tool_1, ..., a_K]
  Because every token AFTER the system prompt is identical, every assistant token
  at position `i` in `student_ids` aligns 1-to-1 with position `i + prefix_delta`
  in `teacher_ids`. We verify this invariant explicitly at construction time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple


ASSISTANT_ROLES = {"assistant"}
NON_ASSISTANT_ROLES = {"system", "user", "tool", "user_tool", "user_tool_result"}


class TokenizerLike(Protocol):
    """Minimal protocol satisfied by HuggingFace tokenizers and unit-test mocks."""

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]: ...

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str: ...


@dataclass
class ChatTurn:
    """Single message in a tau2-bench trajectory.

    In Telecom (dual-control), user-side tool invocations and their outputs MUST
    use role='user' or role='user_tool' / 'user_tool_result' so they are strictly
    masked out (mask=0) from assistant policy gradients.
    """

    role: str
    content: str
    assistant_turn_idx: Optional[int] = None  # 0-based index among assistant turns only
    rollout_token_ids: Optional[List[int]] = None
    rollout_logprobs: Optional[List[float]] = None
    rollout_token_mask: Optional[List[int]] = None  # 0 on harness-injected tokens (e.g. forced </think>)
    tool_calls: Optional[List[Dict[str, Any]]] = None
    forced_close_think: bool = False  # True when Stage 1 hit max_think_tokens_per_turn without </think>


@dataclass
class MaskedTrajectory:
    """Tokenized student sequence + strict assistant-only masks and turn indices."""

    input_ids: List[int]
    assistant_mask: List[int]  # 1 on trainable assistant tokens, 0 elsewhere
    turn_indices: List[int]  # assistant_turn_idx for masked tokens, -1 elsewhere
    old_logprobs: List[float]  # aligned to input_ids (0.0 where mask == 0)
    system_token_len: int
    suffix_token_ids: List[int]  # exact tokens after system message for OPSD alignment
    token_weights: Optional[List[float]] = None  # optional per-token loss weights (e.g. soft <think> weight)


@dataclass
class PrivilegedAlignedPair:
    """Student sequence + privileged teacher sequence with verified 1-to-1 token map."""

    student: MaskedTrajectory
    teacher_input_ids: List[int]
    teacher_assistant_mask: List[int]
    prefix_delta: int  # teacher_pos = student_pos + prefix_delta for all masked tokens


def format_qwen3_turn(turn: ChatTurn) -> Tuple[str, str, str]:
    """Return (header, body, footer) in Qwen3 ChatML format.

    Only `body` + `footer` (`<|im_end|>\\n`) on assistant turns receive mask=1.
    Header (`<|im_start|>assistant\\n`) receives mask=0 because it is forced by the
    chat harness rather than sampled by the policy.
    """
    role = turn.role
    if role in {"user_tool", "user_tool_result"}:
        rendered_role = "user"
    elif role == "tool":
        rendered_role = "user"
    else:
        rendered_role = role

    header = f"<|im_start|>{rendered_role}\n"
    body = turn.content
    if role == "tool" and not body.startswith("<tool_response>"):
        body = f"<tool_response>\n{body}\n</tool_response>"
    footer = "<|im_end|>\n"
    return header, body, footer


def build_masked_trajectory(
    turns: Sequence[ChatTurn],
    tokenizer: TokenizerLike,
    max_seq_len: int = 12288,
) -> MaskedTrajectory:
    """Tokenize a multi-turn trajectory with strict assistant-only loss masking.

    If `rollout_token_ids` and `rollout_logprobs` were recorded directly from vLLM
    for an assistant turn, those exact token IDs are reused so there is zero
    re-tokenization drift between Phase A (rollout) and Phase D (update).
    """
    if not turns or turns[0].role != "system":
        raise ValueError("Trajectory must start with a 'system' turn.")

    input_ids: List[int] = []
    assistant_mask: List[int] = []
    turn_indices: List[int] = []
    old_logprobs: List[float] = []

    system_token_len = 0
    assistant_counter = 0

    for idx, turn in enumerate(turns):
        # Telecom simulator-side device tool logs are kept in `turns` for the Phase-B
        # critic, but are NEVER shown to the support agent during vLLM rollouts or eval.
        # Excluding them here guarantees exact vLLM<->PyTorch prompt alignment & zero leakage.
        if turn.role in {"user_tool", "user_tool_result"}:
            continue
        header, body, footer = format_qwen3_turn(turn)
        header_ids = tokenizer.encode(header, add_special_tokens=False)

        is_assistant = turn.role in ASSISTANT_ROLES
        if is_assistant:
            a_idx = (
                turn.assistant_turn_idx
                if turn.assistant_turn_idx is not None
                else assistant_counter
            )
            assistant_counter += 1

            # Header is prompt-forced (mask = 0)
            input_ids.extend(header_ids)
            assistant_mask.extend([0] * len(header_ids))
            turn_indices.extend([-1] * len(header_ids))
            old_logprobs.extend([0.0] * len(header_ids))

            if turn.rollout_token_ids is not None:
                body_and_footer_ids = list(turn.rollout_token_ids)
                if turn.rollout_logprobs is not None:
                    if len(turn.rollout_logprobs) != len(body_and_footer_ids):
                        raise ValueError(
                            f"Turn {idx}: rollout_logprobs len ({len(turn.rollout_logprobs)}) "
                            f"!= rollout_token_ids len ({len(body_and_footer_ids)})"
                        )
                    turn_lps = list(turn.rollout_logprobs)
                else:
                    turn_lps = [0.0] * len(body_and_footer_ids)
                if turn.rollout_token_mask is not None:
                    if len(turn.rollout_token_mask) != len(body_and_footer_ids):
                        raise ValueError(
                            f"Turn {idx}: rollout_token_mask len ({len(turn.rollout_token_mask)}) "
                            f"!= rollout_token_ids len ({len(body_and_footer_ids)})"
                        )
                    turn_mask = [1 if m else 0 for m in turn.rollout_token_mask]
                else:
                    turn_mask = [1] * len(body_and_footer_ids)
            else:
                body_and_footer_ids = tokenizer.encode(
                    body + footer, add_special_tokens=False
                )
                turn_lps = [0.0] * len(body_and_footer_ids)
                turn_mask = [1] * len(body_and_footer_ids)

            input_ids.extend(body_and_footer_ids)
            assistant_mask.extend(turn_mask)
            turn_indices.extend([a_idx if m == 1 else -1 for m in turn_mask])
            old_logprobs.extend(turn_lps)

            # Match `render_qwen3_prompt`'s `<|im_end|>\n` turn separator between turns
            if turn.rollout_token_ids is not None:
                nl_ids = tokenizer.encode("\n", add_special_tokens=False)
                if nl_ids and (
                    len(body_and_footer_ids) < len(nl_ids)
                    or body_and_footer_ids[-len(nl_ids) :] != nl_ids
                ):
                    input_ids.extend(nl_ids)
                    assistant_mask.extend([0] * len(nl_ids))
                    turn_indices.extend([-1] * len(nl_ids))
                    old_logprobs.extend([0.0] * len(nl_ids))
        else:
            full_ids = header_ids + tokenizer.encode(
                body + footer, add_special_tokens=False
            )
            input_ids.extend(full_ids)
            assistant_mask.extend([0] * len(full_ids))
            turn_indices.extend([-1] * len(full_ids))
            old_logprobs.extend([0.0] * len(full_ids))
            if idx == 0:
                system_token_len = len(full_ids)

    # Truncate gracefully if over max_seq_len (preserve system prefix + suffix up to cap)
    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        assistant_mask = assistant_mask[:max_seq_len]
        turn_indices = turn_indices[:max_seq_len]
        old_logprobs = old_logprobs[:max_seq_len]

    suffix_token_ids = input_ids[system_token_len:]
    return MaskedTrajectory(
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        turn_indices=turn_indices,
        old_logprobs=old_logprobs,
        system_token_len=system_token_len,
        suffix_token_ids=suffix_token_ids,
    )


def build_privileged_teacher_pair(
    student_traj: MaskedTrajectory,
    base_system_prompt: str,
    privileged_guidance: str,
    tokenizer: TokenizerLike,
    max_seq_len: int = 12288,
) -> PrivilegedAlignedPair:
    """Construct privileged self-teacher input_ids with exact 1-to-1 token alignment.

    By concatenating `privileged_system_ids + student_traj.suffix_token_ids` directly,
    we guarantee zero tokenizer boundary drift between student and teacher assistant tokens.
    """
    augmented_system = (
        f"{base_system_prompt.rstrip()}\n\n"
        "<privileged_guidance>\n"
        "Use the private task notes below strictly to evaluate the ideal policy-compliant "
        "next token at every assistant step. Never mention or refer to these private notes.\n"
        f"{privileged_guidance.strip()}\n"
        "</privileged_guidance>"
    )
    sys_turn = ChatTurn(role="system", content=augmented_system)
    header, body, footer = format_qwen3_turn(sys_turn)
    priv_sys_ids = tokenizer.encode(header + body + footer, add_special_tokens=False)

    teacher_input_ids = priv_sys_ids + list(student_traj.suffix_token_ids)
    suffix_mask = student_traj.assistant_mask[student_traj.system_token_len :]
    teacher_assistant_mask = [0] * len(priv_sys_ids) + list(suffix_mask)

    prefix_delta = len(priv_sys_ids) - student_traj.system_token_len

    # If augmented system pushes teacher over max_seq_len, trim BOTH ends symmetrically
    # so student and teacher masked tokens still match 1-to-1.
    if len(teacher_input_ids) > max_seq_len:
        overflow = len(teacher_input_ids) - max_seq_len
        teacher_input_ids = teacher_input_ids[:-overflow]
        teacher_assistant_mask = teacher_assistant_mask[:-overflow]
        trimmed_student = MaskedTrajectory(
            input_ids=student_traj.input_ids[:-overflow],
            assistant_mask=student_traj.assistant_mask[:-overflow],
            turn_indices=student_traj.turn_indices[:-overflow],
            old_logprobs=student_traj.old_logprobs[:-overflow],
            system_token_len=student_traj.system_token_len,
            suffix_token_ids=student_traj.suffix_token_ids[:-overflow],
        )
    else:
        trimmed_student = student_traj

    # Hard alignment assertion: every masked token ID must match identically
    student_masked_ids = [
        tid
        for tid, m in zip(trimmed_student.input_ids, trimmed_student.assistant_mask)
        if m == 1
    ]
    teacher_masked_ids = [
        tid
        for tid, m in zip(teacher_input_ids, teacher_assistant_mask)
        if m == 1
    ]
    if student_masked_ids != teacher_masked_ids:
        raise RuntimeError(
            "Alignment invariant violated between student and privileged teacher tokens!"
        )

    return PrivilegedAlignedPair(
        student=trimmed_student,
        teacher_input_ids=teacher_input_ids,
        teacher_assistant_mask=teacher_assistant_mask,
        prefix_delta=prefix_delta,
    )


_BOLD_THINK_HEADER_RE = re.compile(r"(?m)^[ \t]*\*\*[^*\n]{2,160}\*\*[ \t]*\r?\n+")


def strip_decorative_think_headers(content: str) -> str:
    """Strip Gemini/Neon decorative markdown headers (`**Heading**`) inside `<think>...</think>` only.

    Leaves post-`</think>` tool calls and customer-facing replies completely untouched.
    """
    open_tag = "<think>"
    close_tag = "</think>"
    if open_tag not in content or close_tag not in content:
        return content
    start_idx = content.index(open_tag) + len(open_tag)
    end_idx = content.index(close_tag, start_idx)
    think_body = content[start_idx:end_idx]
    cleaned = _BOLD_THINK_HEADER_RE.sub("", think_body).strip()
    return f"{content[:start_idx]}\n{cleaned}\n{content[end_idx:]}"


def build_sft_trajectory(
    turns: Sequence[ChatTurn],
    tokenizer: TokenizerLike,
    max_seq_len: int = 24576,
    think_token_weight: float = 0.45,
    strip_think_headers: bool = True,
) -> Optional[MaskedTrajectory]:
    """Build a multi-turn cold-start SFT trajectory with soft `<think>` token weighting.

    - System, user, tool, and `<|im_start|>assistant\\n` headers receive weight=0.0 (mask=0).
    - Inside each assistant turn: `<think>...</think>\\n` receives `think_token_weight`
      (e.g. 0.45), while post-`</think>` `<tool_call>` / reply + `<|im_end|>\\n` receives 1.0.
    """
    if not turns or turns[0].role != "system":
        return None

    tw = max(0.0, float(think_token_weight))
    input_ids: List[int] = []
    assistant_mask: List[int] = []
    token_weights: List[float] = []
    turn_indices: List[int] = []
    old_logprobs: List[float] = []
    system_token_len = 0
    assistant_counter = 0

    for idx, turn in enumerate(turns):
        if turn.role in {"user_tool", "user_tool_result"}:
            continue
        is_assistant = turn.role in ASSISTANT_ROLES
        rendered_turn = turn
        if is_assistant and strip_think_headers:
            rendered_turn = ChatTurn(
                role=turn.role,
                content=strip_decorative_think_headers(turn.content),
                assistant_turn_idx=turn.assistant_turn_idx,
            )

        header, body, footer = format_qwen3_turn(rendered_turn)
        header_ids = tokenizer.encode(header, add_special_tokens=False)

        if not is_assistant:
            full_ids = header_ids + tokenizer.encode(body + footer, add_special_tokens=False)
            input_ids.extend(full_ids)
            assistant_mask.extend([0] * len(full_ids))
            token_weights.extend([0.0] * len(full_ids))
            turn_indices.extend([-1] * len(full_ids))
            old_logprobs.extend([0.0] * len(full_ids))
            if idx == 0:
                system_token_len = len(full_ids)
            continue

        a_idx = (
            turn.assistant_turn_idx
            if turn.assistant_turn_idx is not None
            else assistant_counter
        )
        assistant_counter += 1

        # Header is prompt-forced (mask = 0, weight = 0.0)
        input_ids.extend(header_ids)
        assistant_mask.extend([0] * len(header_ids))
        token_weights.extend([0.0] * len(header_ids))
        turn_indices.extend([-1] * len(header_ids))
        old_logprobs.extend([0.0] * len(header_ids))

        close_tag = "</think>"
        if close_tag in body:
            split_at = body.index(close_tag) + len(close_tag)
            while split_at < len(body) and body[split_at] in ("\n", "\r"):
                split_at += 1
            think_part = body[:split_at]
            action_part = body[split_at:]
            think_ids = tokenizer.encode(think_part, add_special_tokens=False)
            action_ids = tokenizer.encode(action_part + footer, add_special_tokens=False)
        else:
            think_ids = []
            action_ids = tokenizer.encode(body + footer, add_special_tokens=False)

        if think_ids:
            t_mask = 1 if tw > 0.0 else 0
            t_turn = a_idx if tw > 0.0 else -1
            input_ids.extend(think_ids)
            assistant_mask.extend([t_mask] * len(think_ids))
            token_weights.extend([tw] * len(think_ids))
            turn_indices.extend([t_turn] * len(think_ids))
            old_logprobs.extend([0.0] * len(think_ids))

        if action_ids:
            input_ids.extend(action_ids)
            assistant_mask.extend([1] * len(action_ids))
            token_weights.extend([1.0] * len(action_ids))
            turn_indices.extend([a_idx] * len(action_ids))
            old_logprobs.extend([0.0] * len(action_ids))

    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        assistant_mask = assistant_mask[:max_seq_len]
        token_weights = token_weights[:max_seq_len]
        turn_indices = turn_indices[:max_seq_len]
        old_logprobs = old_logprobs[:max_seq_len]

    if sum(token_weights) <= 0.0:
        return None

    return MaskedTrajectory(
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        turn_indices=turn_indices,
        old_logprobs=old_logprobs,
        system_token_len=system_token_len,
        suffix_token_ids=input_ids[system_token_len:],
        token_weights=token_weights,
    )


def enforce_think_budget_text(
    generated_text: str,
    max_think_chars_or_tokens: int,
    token_counter: Optional[Callable[[str], int]] = None,
) -> Tuple[str, bool]:
    """Ensure `<think>...</think>` never runs away during a multi-turn rollout.

    Returns (possibly_closed_text, was_truncated). Used both as a safety guard on
    rollout post-processing and as a helper for two-stage vLLM generation where
    we stop `<think>` at `max_think_tokens_per_turn` and force `</think>\\n`.
    """
    open_tag = "<think>"
    close_tag = "</think>"
    if open_tag not in generated_text:
        return generated_text, False

    start = generated_text.index(open_tag) + len(open_tag)
    if close_tag in generated_text[start:]:
        return generated_text, False

    think_body = generated_text[start:]
    length = token_counter(think_body) if token_counter is not None else len(think_body.split())
    if length <= max_think_chars_or_tokens:
        return generated_text, False

    # Close cleanly so the model can immediately emit its tool call or response
    if token_counter is None:
        clipped = " ".join(think_body.split()[:max_think_chars_or_tokens])
    else:
        # Approximate character ratio shrink until within budget
        ratio = max_think_chars_or_tokens / max(length, 1)
        cut = max(1, int(len(think_body) * ratio))
        clipped = think_body[:cut].rstrip()
        while token_counter(clipped) > max_think_chars_or_tokens and len(clipped) > 16:
            clipped = clipped[: int(len(clipped) * 0.9)].rstrip()

    return f"{generated_text[:start]}{clipped}\n{close_tag}\n", True
