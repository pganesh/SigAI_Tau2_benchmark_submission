"""Async Frontier Critic powered by Google GenAI (`gemini-4-neon` / `gemini-4-hydrogen`).

Called ONLY on failed rollouts (reward == 0) during Phase B of each OPD step.
Produces a tight structured diagnosis injected into Qwen3-14B's privileged
self-teacher prompt for exact token-level reverse-KL supervision.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .config import CriticConfig


@dataclass
class CritiqueResult:
    """Structured turn-level error diagnosis + on-policy correction from the frontier critic."""

    first_error_turn: int  # 0-based assistant turn index; -1 if unknown
    violated_rules: List[str] = field(default_factory=list)
    error_summary: str = ""
    recommended_action: str = ""
    corrected_turn: str = ""  # Exact drop-in Qwen3 assistant turn replacement at first_error_turn
    raw_model_used: str = ""

    def to_privileged_guidance(self, expected_actions: Optional[List[Dict[str, Any]]] = None) -> str:
        """Render ultra-concise guidance for Qwen3-14B's `<privileged_guidance>` block.

        Keeps ONLY `violated_rules` and `recommended_action` (omitting verbose summaries
        and raw expected-action JSON) so the privileged self-teacher's prompt stays close
        to the student's length and minimizes formatting/length-shift KL noise.
        """
        lines: List[str] = []
        if self.violated_rules:
            lines.append("Policy rules:")
            for rule in self.violated_rules:
                lines.append(f"- {rule}")
        if self.recommended_action:
            lines.append(f"Next action: {self.recommended_action}")
        if not lines and self.error_summary:
            lines.append(self.error_summary)
        return "\n".join(lines).strip()


CRITIC_SYSTEM_PROMPT = """You are an expert evaluator and black-box frontier teacher for τ²-bench (Airline and Telecom customer-service agents).
You are given:
1. The domain policy rules and available tool schemas.
2. The ground-truth expected tool actions and evaluation assertions that failed.
3. The student agent's failed multi-turn conversation trajectory (with numbered assistant turns: Turn 0, Turn 1, ...).

Respond ONLY with a valid JSON object matching this exact schema:
{
  "first_error_turn": <int: 0-based index of the FIRST assistant turn that made a policy, logic, confirmation, or tool error; -1 if unclear>,
  "violated_rules": [<1 to 3 concise, GENERAL policy or tool-usage rules missed — NEVER include task-specific reservation IDs, flight numbers, user IDs, passenger names, or exact dollar totals>],
  "error_summary": "<1-2 crisp sentences explaining the exact mistake>",
  "recommended_action": "<2-3 crisp sentences describing the GENERAL workflow, lookup sequence, calculations, schema requirements, or user-confirmation steps the agent should follow instead — NEVER leak task-specific reservation IDs, flight numbers, payment IDs, or exact computed dollar answers from ground truth; the student must discover those by calling lookup tools!>",
  "corrected_turn": "<EXACT drop-in replacement for ASSISTANT TURN `first_error_turn` in Qwen3 format: start with a concise `<think>...</think>\\n` (under 100 words), followed by EITHER one or more `<tool_call>\\n{\\"name\\": \\"...\\", \\"arguments\\": {...}}\\n</tool_call>` blocks OR a direct, polite, policy-compliant message to the user (NEVER both a tool call and a user message in the same turn). Use ONLY information already visible in the conversation BEFORE `first_error_turn` — never mention private ground truth or future turns!>"
}
Keep the entire response factual, concise, and strictly valid JSON."""


def resolve_gemini_api_key() -> str:
    """Read GEMINI_API_KEY from environment, local .env file, or Google Colab Secrets."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    # Check local .env in cwd or repo root
    for candidate in (".env", os.path.join(os.path.dirname(__file__), "..", "..", ".env")):
        if os.path.isfile(candidate):
            try:
                with open(candidate, "r", encoding="utf-8") as fh:
                    for raw_line in fh:
                        line = raw_line.strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip('"').strip("'")
                        if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v:
                            os.environ[k] = v
                            return v
            except OSError:
                pass
    try:
        from google.colab import userdata  # type: ignore

        key = userdata.get("GEMINI_API_KEY")
        if key:
            os.environ["GEMINI_API_KEY"] = key
            return key
    except Exception:
        pass
    raise EnvironmentError(
        "GEMINI_API_KEY not found. Set GEMINI_API_KEY in your environment, a local .env file, or Colab Secrets."
    )


def is_fatal_api_error(exc: Exception) -> bool:
    """Return True for non-retryable auth/billing/model errors (401/402/403/404).

    Transient 429 per-minute rate limits include Google's generic "check your plan
    and billing details" footer, so 429 / rate-limit errors (without depleted-credit
    or 401/402/403/404 markers) are explicitly treated as retryable (non-fatal).
    """
    msg = f"{type(exc).__name__}: {exc}".lower()
    hard_fatal = (
        "401",
        "402",
        "403",
        "404",
        "prepayment credits",
        "credits are depleted",
        "api_key_invalid",
        "permission_denied",
        "unauthenticated",
        "not_found",
    )
    if any(m in msg for m in hard_fatal):
        return True
    if any(m in msg for m in ("429", "rate-limits", "retrydelay", "per minute")):
        return False
    return "billing" in msg


def preflight_gemini_check(models: Sequence[str], api_key: Optional[str] = None) -> None:
    """Fail loudly in ~2s BEFORE loading GPUs if Gemini billing/auth/model access is broken."""
    from google import genai  # type: ignore
    from google.genai import types  # type: ignore

    key = api_key or resolve_gemini_api_key()
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30_000))
    seen: List[str] = []
    for m in models:
        if not m or m in seen:
            continue
        seen.append(m)
        try:
            resp = client.models.generate_content(
                model=m,
                contents="Reply with OK.",
                config=types.GenerateContentConfig(max_output_tokens=8),
            )
            _ = resp.text
        except Exception as exc:
            raise RuntimeError(
                f"Gemini API preflight failed for model '{m}': {exc}\n"
                "Check your Google AI Studio credits/billing at https://ai.studio/projects before running GPU training."
            ) from exc
    print(f"[preflight] Gemini API verified OK for models: {seen}", flush=True)


def parse_critique_json(text: str, model_used: str = "") -> CritiqueResult:
    """Parse JSON safely even if wrapped in markdown fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)

    try:
        data = json.loads(cleaned)
        first_turn = int(data.get("first_error_turn", -1))
        rules = data.get("violated_rules", [])
        if isinstance(rules, str):
            rules = [rules]
        return CritiqueResult(
            first_error_turn=first_turn,
            violated_rules=[str(r) for r in rules[:4]],
            error_summary=str(data.get("error_summary", "")).strip(),
            recommended_action=str(data.get("recommended_action", "")).strip(),
            corrected_turn=str(data.get("corrected_turn", "")).strip(),
            raw_model_used=model_used,
        )
    except Exception:
        return CritiqueResult(
            first_error_turn=-1,
            violated_rules=[],
            error_summary=text.strip()[:400],
            recommended_action="",
            raw_model_used=model_used,
        )


def format_trajectory_for_critic(
    domain: str,
    policy_text: str,
    messages: Sequence[Dict[str, Any]],
    expected_actions: Sequence[Dict[str, Any]],
    eval_details: Dict[str, Any],
) -> str:
    """Render a compact, turn-numbered transcript for the frontier critic."""
    transcript_lines: List[str] = []
    a_turn = 0
    for msg in messages:
        role = msg.get("role", "unknown")
        content = str(msg.get("content", ""))
        if role == "system":
            continue
        if role == "assistant":
            transcript_lines.append(f"[ASSISTANT TURN {a_turn}]\n{content}")
            a_turn += 1
        else:
            transcript_lines.append(f"[{role.upper()}]\n{content}")

    return (
        f"DOMAIN: {domain}\n\n"
        f"POLICY EXCERPT:\n{policy_text[:30000]}\n\n"
        f"EXPECTED ACTIONS:\n{json.dumps(list(expected_actions), indent=2, ensure_ascii=False)}\n\n"
        f"EVALUATION FAILURE DETAILS:\n{json.dumps(eval_details, indent=2, ensure_ascii=False)}\n\n"
        f"FAILED TRAJECTORY:\n" + "\n\n".join(transcript_lines)
    )


class FrontierCritic:
    """Async Google GenAI critic (`gemini-4-neon` default, `gemini-4-hydrogen` fallback)."""

    def __init__(self, cfg: CriticConfig, api_key: Optional[str] = None) -> None:
        self.cfg = cfg
        self._api_key = api_key
        self._tls = threading.local()

    def _get_client(self) -> Any:
        client = getattr(self._tls, "client", None)
        if client is None:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore

            key = self._api_key or resolve_gemini_api_key()
            client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=60_000),
            )
            self._tls.client = client
        return client

    def _call_sync(self, prompt: str, model_name: str) -> str:
        from google.genai import types  # type: ignore

        client = self._get_client()
        gen_cfg_kwargs: Dict[str, Any] = {
            "system_instruction": CRITIC_SYSTEM_PROMPT,
            "temperature": self.cfg.temperature,
            "max_output_tokens": self.cfg.max_output_tokens,
            "response_mime_type": "application/json",
        }
        # Configure thinking budget/level when supported by Gemini 4 models
        if self.cfg.thinking_level and hasattr(types, "ThinkingConfig"):
            try:
                gen_cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=self.cfg.thinking_level
                )
            except TypeError:
                pass

        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(**gen_cfg_kwargs),
        )
        return resp.text or ""

    async def critique_one(
        self,
        domain: str,
        policy_text: str,
        messages: Sequence[Dict[str, Any]],
        expected_actions: Sequence[Dict[str, Any]],
        eval_details: Dict[str, Any],
        semaphore: Optional[asyncio.Semaphore] = None,
    ) -> CritiqueResult:
        prompt = format_trajectory_for_critic(
            domain=domain,
            policy_text=policy_text,
            messages=messages,
            expected_actions=expected_actions,
            eval_details=eval_details,
        )
        models_to_try = [self.cfg.model]
        if self.cfg.fallback_model and self.cfg.fallback_model != self.cfg.model:
            models_to_try.append(self.cfg.fallback_model)

        sem = semaphore or asyncio.Semaphore(max(1, self.cfg.max_concurrency))
        async with sem:
            last_err: Optional[Exception] = None
            for model_name in models_to_try:
                for attempt in range(3):
                    try:
                        text = await asyncio.to_thread(self._call_sync, prompt, model_name)
                        return parse_critique_json(text, model_used=model_name)
                    except Exception as exc:
                        if is_fatal_api_error(exc):
                            raise RuntimeError(
                                f"Fatal Gemini critic API error on '{model_name}': {exc}"
                            ) from exc
                        last_err = exc
                        await asyncio.sleep(1.5 * (attempt + 1))

            return CritiqueResult(
                first_error_turn=-1,
                violated_rules=[],
                error_summary=f"Critic unavailable ({last_err}); falling back to expected actions only.",
                recommended_action="",
                raw_model_used="fallback_none",
            )

    async def critique_batch(
        self, failed_items: Sequence[Dict[str, Any]]
    ) -> List[CritiqueResult]:
        # Bind Semaphore to the currently running event loop (safe across repeated asyncio.run calls)
        sem = asyncio.Semaphore(max(1, self.cfg.max_concurrency))
        tasks = [
            self.critique_one(
                domain=item["domain"],
                policy_text=item["policy_text"],
                messages=item["messages"],
                expected_actions=item["expected_actions"],
                eval_details=item["eval_details"],
                semaphore=sem,
            )
            for item in failed_items
        ]
        return list(await asyncio.gather(*tasks))
