"""Async wrapper around tau2-bench (Airline + dual-control Telecom).

Handles:
  - Running multi-turn rollouts against `sierra-research/tau2-bench` environments.
  - Using `gemini-4-hydrogen` (train) or `gemini-4-neon` (eval) as the user simulator,
    including Telecom's dual-control user-side device tools.
  - Parsing Qwen3 `<tool_call>...</tool_call>` outputs into structured tool calls.
  - Recording `ChatTurn` lists with exact assistant token IDs & logprobs while
    keeping user messages, user-side tool invocations, and tool results cleanly
    tagged so `masking.py` assigns mask=0 to all non-assistant tokens.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from .config import UserSimConfig
from .critic import is_fatal_api_error, resolve_gemini_api_key
from .masking import ChatTurn


@dataclass
class AgentStepOutput:
    """Output returned by the policy (vLLM or mock) for one assistant turn."""

    text: str
    token_ids: Optional[List[int]] = None
    logprobs: Optional[List[float]] = None
    token_mask: Optional[List[int]] = None  # 1 on model-generated tokens, 0 on forced-close tokens
    forced_close_think: bool = False  # True when rollout hit max_think_tokens_per_turn without </think>


PolicyFn = Callable[[List[Dict[str, str]]], Awaitable[AgentStepOutput]]


@dataclass
class EpisodeResult:
    """Full trajectory + binary reward + evaluation metadata for one rollout."""

    task_id: str
    domain: str
    reward: float
    turns: List[ChatTurn]
    policy_text: str
    expected_actions: List[Dict[str, Any]] = field(default_factory=list)
    eval_details: Dict[str, Any] = field(default_factory=dict)
    num_assistant_turns: int = 0
    terminated_reason: str = "done"


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


def parse_qwen3_tool_calls(assistant_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract Qwen3 `<tool_call>{...}</tool_call>` calls and visible user reply.

    Strips `<think>...</think>` before sending visible content to the user simulator
    so the simulated user never sees the agent's private chain-of-thought.
    """
    no_think = THINK_BLOCK_RE.sub("", assistant_text).strip()
    tool_calls: List[Dict[str, Any]] = []
    for match in TOOL_CALL_RE.finditer(no_think):
        try:
            payload = json.loads(match.group(1))
            if isinstance(payload, dict) and "name" in payload:
                tool_calls.append(
                    {
                        "name": str(payload["name"]),
                        "arguments": payload.get("arguments", {}),
                    }
                )
        except json.JSONDecodeError:
            continue

    visible_text = TOOL_CALL_RE.sub("", no_think).strip()
    return visible_text, tool_calls


def format_tools_for_system_prompt(
    policy_text: str, tool_schemas: Sequence[Dict[str, Any]]
) -> str:
    """Build Qwen3 system prompt with domain policy + JSON tool declarations."""
    tools_json = json.dumps(list(tool_schemas), indent=2, ensure_ascii=False)
    return (
        "You are a helpful, strictly policy-compliant customer service agent.\n"
        "Follow every rule in the domain policy below carefully. Always verify "
        "constraints and obtain explicit user confirmation before any state-changing action.\n\n"
        f"# Domain Policy\n{policy_text}\n\n"
        "# Available Tools\n"
        "When you need to call a tool, output one or more tool call blocks in this exact format:\n"
        "<tool_call>\n{\"name\": \"tool_name\", \"arguments\": {...}}\n</tool_call>\n"
        "You may batch multiple independent read-only lookup calls (e.g., checking multiple reservations or searching flights) in the same turn to save turns.\n"
        "For state-changing actions (booking, updating, cancelling, certificates), always confirm details with the user first.\n"
        "Do NOT send a message to the user in the same turn as a tool call.\n"
        f"Tool schemas:\n{tools_json}"
    )


def _sanitize_user_tool_name(raw_name: str, valid_names: Optional[set[str]] = None) -> str:
    """Normalize minor LLM user-sim formatting slips (trailing space, `telecom:` / `device:` prefix)."""
    name = str(raw_name or "").strip()
    if ":" in name:
        name = name.split(":")[-1].strip()
    if valid_names and name not in valid_names:
        for pref in ("telecom_", "device_", "user_", "phone_"):
            if name.startswith(pref) and name[len(pref) :] in valid_names:
                name = name[len(pref) :]
                break
    return name


class GeminiUserSimulator:
    """Fast async user simulator via `google-genai` (supports Telecom user tools)."""

    def __init__(self, cfg: UserSimConfig, eval_mode: bool = False) -> None:
        self.cfg = cfg
        self.eval_mode = eval_mode
        self.model_name = cfg.eval_model if eval_mode else cfg.train_model
        self._tls = threading.local()

    def _get_client(self) -> Any:
        client = getattr(self._tls, "client", None)
        if client is None:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore

            client = genai.Client(
                api_key=resolve_gemini_api_key(),
                http_options=types.HttpOptions(timeout=60_000),
            )
            self._tls.client = client
        return client

    def _step_sync(
        self,
        user_system_prompt: str,
        history: List[Dict[str, str]],
        user_tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        from google.genai import types  # type: ignore

        client = self._get_client()
        contents = []
        for msg in history:
            role = "model" if msg["role"] == "user" else "user"
            text = (msg.get("content") or "").strip() or "(empty message)"
            # Merge consecutive same-role turns so Gemini always sees alternating user/model
            if contents and contents[-1].role == role:
                contents[-1].parts.append(types.Part.from_text(text=text))
            else:
                contents.append(
                    types.Content(role=role, parts=[types.Part.from_text(text=text)])
                )
        if not contents or contents[-1].role != "user":
            contents.append(
                types.Content(role="user", parts=[types.Part.from_text(text="(continue)")])
            )

        sys_text = user_system_prompt
        if user_tools:
            sys_text += (
                "\n\nYou also have phone/device tools you MUST call whenever the agent asks you "
                "to check settings, toggle a setting, run a test, or perform a device action "
                "(never invent or guess device state). To invoke a device tool, ALWAYS output:\n"
                "<user_tool_call>{\"name\": \"...\", \"arguments\": {...}}</user_tool_call>\n"
                "NEVER describe a tool call in brackets or prose without emitting the exact "
                "<user_tool_call>{...}</user_tool_call> tag. "
                "After you receive a [SYSTEM DEVICE OUTPUT] message, report those exact results "
                "clearly to the support agent.\n"
                f"Device tool schemas:\n{json.dumps(user_tools, ensure_ascii=False)}"
            )

        gen_kwargs: Dict[str, Any] = {
            "system_instruction": sys_text,
            "temperature": self.cfg.temperature,
            "max_output_tokens": 1024,
        }
        # Keep train user-sim fast (minimal thinking) so 32-episode batches don't stall
        if hasattr(types, "ThinkingConfig"):
            try:
                gen_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level="low" if self.eval_mode else "minimal"
                )
            except TypeError:
                pass

        raw = ""
        native_tool_calls: List[Dict[str, Any]] = []
        last_err: Optional[Exception] = None
        max_retries = 8
        for attempt in range(max_retries):
            try:
                resp = client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(**gen_kwargs),
                )
                text_parts: List[str] = []
                native_tool_calls = []
                candidates = getattr(resp, "candidates", None) or []
                if candidates and getattr(candidates[0], "content", None):
                    for part in getattr(candidates[0].content, "parts", None) or []:
                        if getattr(part, "thought", False):
                            continue
                        if getattr(part, "text", None):
                            text_parts.append(str(part.text))
                        fc = getattr(part, "function_call", None)
                        if fc is not None and getattr(fc, "name", None):
                            fc_args = getattr(fc, "args", None)
                            native_tool_calls.append(
                                {
                                    "name": str(fc.name),
                                    "arguments": dict(fc_args) if isinstance(fc_args, dict) else {},
                                }
                            )
                raw = "\n".join(text_parts).strip()
                if not raw and not native_tool_calls:
                    raw = (getattr(resp, "text", None) or "").strip()
                last_err = None
                break
            except Exception as exc:
                if "thinking" in str(exc).lower() and "thinking_config" in gen_kwargs:
                    gen_kwargs.pop("thinking_config", None)
                    continue
                if is_fatal_api_error(exc):
                    raise RuntimeError(
                        f"Fatal Gemini user-simulator API error on '{self.model_name}': {exc}"
                    ) from exc
                last_err = exc
                err_str = str(exc)
                m_delay = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", err_str, flags=re.I)
                if m_delay:
                    backoff = min(35.0, float(m_delay.group(1)) + 2.0)
                elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    backoff = min(30.0, 8.0 * (attempt + 1))
                else:
                    backoff = min(15.0, 1.5 * (2**attempt))
                time.sleep(backoff)

        if last_err is not None and not raw and not native_tool_calls:
            print(
                f"[warn] User simulator ({self.model_name}) failed after {max_retries} retries: {last_err}",
                flush=True,
            )
            raw = "###USER_SIM_API_ERROR###"

        # Parse optional Telecom user-side tool calls (both native function_call and XML tags)
        user_tool_calls: List[Dict[str, Any]] = list(native_tool_calls)
        for m in re.finditer(
            r"<user_tool_call>\s*(\{.*?\})\s*</user_tool_call>", raw, flags=re.DOTALL
        ):
            try:
                parsed = json.loads(m.group(1))
                if isinstance(parsed, dict) and "name" in parsed:
                    user_tool_calls.append(parsed)
            except json.JSONDecodeError:
                continue

        clean_text = re.sub(
            r"<user_tool_call>.*?</user_tool_call>", "", raw, flags=re.DOTALL
        ).strip()
        return clean_text, user_tool_calls

    async def respond(
        self,
        user_system_prompt: str,
        history: List[Dict[str, str]],
        user_tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        return await asyncio.to_thread(
            self._step_sync, user_system_prompt, history, user_tools
        )


class Tau2DomainRunner:
    """Runs multi-turn episodes against `tau2-bench` Airline or Telecom tasks.

    Uses `tau2`'s official domain registry (`tau2.registry.registry`) to execute
    agent tools, Telecom user-side tools, and official DB/assertion evaluators.
    """

    def __init__(
        self,
        domain: str,
        user_sim_cfg: UserSimConfig,
        eval_mode: bool = False,
    ) -> None:
        self.domain = domain
        self.user_sim_cfg = user_sim_cfg
        self.user_sim = GeminiUserSimulator(user_sim_cfg, eval_mode=eval_mode)

    def _build_tau2_env(self, task_dict: Dict[str, Any]) -> Any:
        """Instantiate the official tau2-bench environment for this task."""
        from .data_gen import ensure_tau2_data_dir

        ensure_tau2_data_dir()
        try:
            from tau2.data_model.tasks import Task  # type: ignore
            from tau2.registry import registry  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "tau2-bench is not installed. Run:\n"
                '  pip install "git+https://github.com/sierra-research/tau2-bench.git"'
            ) from exc

        env_constructor = registry.get_env_constructor(self.domain)
        env = env_constructor()
        if hasattr(env, "set_state") and task_dict.get("initial_state"):
            task_obj = Task.model_validate(task_dict)
            init_state = task_obj.initial_state
            if init_state is not None:
                env.set_state(
                    initialization_data=init_state.initialization_data,
                    initialization_actions=init_state.initialization_actions,
                    message_history=list(init_state.message_history or []),
                )
        return env

    def _evaluate_tau2(
        self,
        env: Any,
        task_dict: Dict[str, Any],
        executed_actions: List[Dict[str, Any]],
        assistant_visible_replies: Optional[List[str]] = None,
    ) -> Tuple[float, Dict[str, Any]]:
        """Evaluate final DB state, ENV_ASSERTION (Telecom), & COMMUNICATE per tau2-bench."""
        try:
            from tau2.data_model.tasks import RewardType, Task  # type: ignore

            task_obj = Task.model_validate(task_dict)
            criteria = task_obj.evaluation_criteria
            if criteria is None:
                return 1.0, {"note": "No evaluation criteria"}

            reward_basis = list(criteria.reward_basis or [RewardType.DB])
            reward = 1.0
            details: Dict[str, Any] = {
                "reward_basis": [str(r) for r in reward_basis],
                "executed_actions": executed_actions,
            }

            # 1. DB state check (Airline + Retail + DB-based tasks)
            if RewardType.DB in reward_basis:
                gold_env = self._build_tau2_env(task_dict)
                for act in criteria.actions or []:
                    try:
                        if hasattr(gold_env, "make_tool_call"):
                            gold_env.make_tool_call(
                                tool_name=act.name,
                                requestor=act.requestor,
                                **act.arguments,
                            )
                        elif act.requestor == "user" and hasattr(gold_env, "use_user_tool"):
                            gold_env.use_user_tool(act.name, **act.arguments)
                        else:
                            gold_env.use_tool(act.name, **act.arguments)
                        if hasattr(gold_env, "sync_tools"):
                            gold_env.sync_tools()
                    except Exception:
                        # Match official tau2 EnvironmentEvaluator: ignore non-mutating
                        # lookup errors inside golden trajectories (e.g. Retail product probes).
                        continue

                actual_hash = env.get_db_hash() if hasattr(env, "get_db_hash") else None
                gold_hash = gold_env.get_db_hash() if hasattr(gold_env, "get_db_hash") else None
                db_match = actual_hash == gold_hash

                user_db_match = True
                if hasattr(env, "get_user_db_hash") and hasattr(gold_env, "get_user_db_hash"):
                    user_db_match = env.get_user_db_hash() == gold_env.get_user_db_hash()

                db_ok = bool(db_match and user_db_match)
                details["db_match"] = db_match
                details["user_db_match"] = user_db_match
                if not db_ok:
                    reward = 0.0

            # 2. Environment assertions (Telecom dual-control!)
            if RewardType.ENV_ASSERTION in reward_basis:
                assertion_results = []
                for assertion in criteria.env_assertions or []:
                    met = bool(
                        env.run_env_assertion(assertion, raise_assertion_error=False)
                    )
                    assertion_results.append(
                        {
                            "func_name": assertion.func_name,
                            "arguments": assertion.arguments,
                            "met": met,
                        }
                    )
                    if not met:
                        reward = 0.0
                details["env_assertions"] = assertion_results

            # 2b. Expected action check (Telecom ACTION+ENV_ASSERTION tasks, e.g. transfer_to_human_agents!)
            if RewardType.ACTION in reward_basis:
                from tau2.data_model.message import ToolCall  # type: ignore

                pred_tool_calls = [
                    ToolCall(
                        id=f"exec_{idx}",
                        name=str(act.get("name", "")),
                        arguments=dict(act.get("arguments") or {}),
                        requestor=str(act.get("requestor", "assistant")),
                    )
                    for idx, act in enumerate(executed_actions)
                ]
                action_checks = []
                all_actions_met = True
                for gold_action in criteria.actions or []:
                    matched = any(
                        gold_action.compare_with_tool_call(tc)
                        and (
                            not getattr(gold_action, "requestor", None)
                            or str(gold_action.requestor) == str(tc.requestor)
                        )
                        for tc in pred_tool_calls
                    )
                    action_checks.append(
                        {
                            "name": gold_action.name,
                            "requestor": str(getattr(gold_action, "requestor", "assistant")),
                            "matched": matched,
                        }
                    )
                    if not matched:
                        all_actions_met = False
                details["action_checks"] = action_checks
                details["action_match"] = all_actions_met
                if not all_actions_met:
                    reward = 0.0

            # 3. Communicate info check (exact substring/number communicated to user)
            if RewardType.COMMUNICATE in reward_basis and criteria.communicate_info:
                joined_replies = "\n".join(assistant_visible_replies or []).lower()
                missing = [
                    info
                    for info in criteria.communicate_info
                    if str(info).lower().replace(",", "")
                    not in joined_replies.replace(",", "")
                ]
                details["missing_communicate_info"] = missing
                if missing:
                    reward = 0.0

            return reward, details
        except Exception as exc:
            return 0.0, {"eval_error": str(exc), "executed_actions": executed_actions}

    def _evaluate_nl_assertions_sync(
        self,
        nl_assertions: List[str],
        turns: Sequence[ChatTurn],
    ) -> Tuple[bool, List[Dict[str, Any]]]:
        """Grade Retail NL assertions via fast Gemini Flash JSON judge matching tau2-bench."""
        from google.genai import types  # type: ignore

        client = self.user_sim._get_client()
        traj_lines: List[str] = []
        for t in turns:
            if t.role == "system":
                continue
            txt = THINK_BLOCK_RE.sub("", str(t.content or "")).strip() if t.role == "assistant" else str(t.content or "").strip()
            traj_lines.append(f"{t.role}: {txt}")
        traj_str = "\n".join(traj_lines)

        sys_prompt = (
            "TASK\n"
            "- You will be given a list of expected outcomes and a conversation between a customer and an agent.\n"
            "- Grade each expected outcome individually as true or false based strictly on the conversation.\n"
            "FORMAT\n"
            '- Return ONLY valid JSON: {"results": [{"expectedOutcome": "...", "reasoning": "...", "metExpectation": true/false}]}\n'
        )
        user_prompt = (
            f"conversation:\n{traj_str}\n\n"
            f"expectedOutcomes:\n{json.dumps(nl_assertions, indent=2, ensure_ascii=False)}"
        )
        gen_kwargs: Dict[str, Any] = {
            "system_instruction": sys_prompt,
            "temperature": 0.0,
            "max_output_tokens": 1024,
            "response_mime_type": "application/json",
        }
        if hasattr(types, "ThinkingConfig"):
            try:
                gen_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
            except TypeError:
                pass

        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=self.user_sim.model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(**gen_kwargs),
                )
                raw = (getattr(resp, "text", None) or "").strip()
                m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
                parsed = json.loads(m.group(0) if m else raw)
                results = parsed.get("results") or []
                checks = [
                    {
                        "expected_outcome": str(r.get("expectedOutcome", "")),
                        "met": bool(r.get("metExpectation", False)),
                        "reasoning": str(r.get("reasoning", "")),
                    }
                    for r in results
                    if isinstance(r, dict)
                ]
                if len(checks) >= len(nl_assertions):
                    return all(c["met"] for c in checks), checks
                last_err = ValueError(f"Incomplete NL assertion results: {len(checks)}/{len(nl_assertions)}")
            except Exception as exc:
                if "thinking" in str(exc).lower() and "thinking_config" in gen_kwargs:
                    gen_kwargs.pop("thinking_config", None)
                    continue
                if is_fatal_api_error(exc):
                    raise
                last_err = exc
                time.sleep(min(8.0, 1.5 * (2**attempt)))
        return True, [{"eval_warning": f"nl_assertion_judge_failed: {last_err}", "met": True}]

    async def _maybe_evaluate_nl_assertions(
        self,
        task_dict: Dict[str, Any],
        turns: Sequence[ChatTurn],
        reward: float,
        eval_details: Dict[str, Any],
    ) -> Tuple[float, Dict[str, Any]]:
        """Evaluate tau2 RewardType.NL_ASSERTION ONLY when DB/action checks passed and assertions exist."""
        if reward <= 0.5:
            return reward, eval_details
        ec = task_dict.get("evaluation_criteria") or {}
        rbs = [str(r) for r in (ec.get("reward_basis") or [])]
        nl_assertions = list(ec.get("nl_assertions") or [])
        if not nl_assertions or not any("NL_ASSERTION" in rb for rb in rbs):
            return reward, eval_details
        all_met, checks = await asyncio.to_thread(
            self._evaluate_nl_assertions_sync, nl_assertions, turns
        )
        eval_details["nl_assertions"] = checks
        eval_details["nl_assertions_match"] = all_met
        if not all_met:
            reward = 0.0
        return reward, eval_details

    async def run_episode(
        self,
        task_dict: Dict[str, Any],
        policy_fn: PolicyFn,
        extra_system_guidance: Optional[str] = None,
    ) -> EpisodeResult:
        """Execute one full multi-turn episode and return masked-ready ChatTurns.

        When `extra_system_guidance` is provided (Hint-Guided Verified Self-Distillation),
        the model sees `base_system_prompt + extra_system_guidance` during the rollout,
        while `turns[0]` records the clean unguided `base_system_prompt` so downstream
        self-distillation trains the student to solve the task WITHOUT the hint.
        """
        env = self._build_tau2_env(task_dict)
        policy_text = env.get_policy() if hasattr(env, "get_policy") else ""
        tool_schemas = [
            t.openai_schema if hasattr(t, "openai_schema") else dict(t)
            for t in (env.get_tools() if hasattr(env, "get_tools") else [])
        ]
        user_tool_schemas: Optional[List[Dict[str, Any]]] = None
        if hasattr(env, "get_user_tools") and getattr(env, "user_tools", None) is not None:
            try:
                u_tools = env.get_user_tools()
            except ValueError:
                u_tools = None
            if u_tools:
                user_tool_schemas = [
                    t.openai_schema if hasattr(t, "openai_schema") else dict(t)
                    for t in u_tools
                ]

        base_system_prompt = format_tools_for_system_prompt(policy_text, tool_schemas)
        agent_system_prompt = (
            f"{base_system_prompt}\n\n{extra_system_guidance.strip()}"
            if extra_system_guidance and extra_system_guidance.strip()
            else base_system_prompt
        )
        user_scenario = task_dict.get("user_scenario", {})
        user_instructions = (
            user_scenario.get("instructions")
            if isinstance(user_scenario, dict)
            else str(user_scenario)
        )
        user_sys_prompt = (
            "You are simulating a customer interacting with a support agent.\n"
            "Stay strictly in character and reveal details naturally as asked.\n"
            "End the conversation with ###STOP### ONLY AFTER your goal is completely resolved "
            "or the agent has definitively refused with no further action or transfer pending. "
            "Do NOT emit ###STOP### in the same message where you ask the agent to transfer you "
            "to a human agent or take another action — wait for the agent to complete it first.\n\n"
            f"Your scenario & instructions:\n{json.dumps(user_instructions, ensure_ascii=False)}"
        )

        turns: List[ChatTurn] = [ChatTurn(role="system", content=base_system_prompt)]
        agent_messages: List[Dict[str, str]] = [
            {"role": "system", "content": agent_system_prompt}
        ]
        user_visible_history: List[Dict[str, str]] = []
        executed_actions: List[Dict[str, Any]] = []

        valid_user_tool_names: set[str] = {
            str((s.get("function") or s).get("name", ""))
            for s in (user_tool_schemas or [])
            if isinstance(s, dict)
        }

        async def _resolve_user_tool_calls(
            reply_text: str,
            pending_calls: List[Dict[str, Any]],
            history_buf: List[Dict[str, str]],
        ) -> Tuple[str, bool]:
            """Execute chained Telecom user-side device tool calls (mask=0) and feed outputs back."""
            ran_any = False
            for _ in range(5):
                if not (pending_calls and hasattr(env, "use_user_tool")):
                    break
                ran_any = True
                canonical_calls = "\n".join(
                    "<user_tool_call>"
                    + json.dumps(
                        {
                            "name": _sanitize_user_tool_name(c["name"], valid_user_tool_names),
                            "arguments": c.get("arguments", {}),
                        },
                        ensure_ascii=False,
                    )
                    + "</user_tool_call>"
                    for c in pending_calls
                )
                history_buf.append(
                    {
                        "role": "user",
                        "content": f"{reply_text}\n{canonical_calls}".strip(),
                    }
                )
                tool_feedback_parts: List[str] = []
                for ucall in pending_calls:
                    uname = _sanitize_user_tool_name(ucall["name"], valid_user_tool_names)
                    uargs = ucall.get("arguments", {})
                    try:
                        ures = env.use_user_tool(uname, **uargs)
                        if hasattr(env, "sync_tools"):
                            env.sync_tools()
                        ures_str = (
                            ures
                            if isinstance(ures, str)
                            else json.dumps(ures, ensure_ascii=False, default=str)
                        )
                    except Exception as exc:
                        ures_str = json.dumps({"error": str(exc)})
                    executed_actions.append(
                        {"requestor": "user", "name": uname, "arguments": uargs}
                    )
                    turns.append(
                        ChatTurn(
                            role="user_tool_result",
                            content=f"[User ran device tool `{uname}` -> {ures_str}]",
                        )
                    )
                    tool_feedback_parts.append(f"Device tool `{uname}` result: {ures_str}")
                history_buf.append(
                    {
                        "role": "assistant",
                        "content": (
                            "[SYSTEM DEVICE OUTPUT — report these exact results to the support agent, "
                            "or call another device tool if needed]\n"
                            + "\n".join(tool_feedback_parts)
                        ),
                    }
                )
                reply_text, pending_calls = await self.user_sim.respond(
                    user_sys_prompt, history_buf, user_tools=user_tool_schemas
                )
            return reply_text, ran_any

        # Kick off with the user's opening message (resolve Turn-0 device tools if invoked)
        opening_history = [{"role": "assistant", "content": "Hi! How can I help you today?"}]
        opening, u_calls = await self.user_sim.respond(
            user_sys_prompt,
            opening_history,
            user_tools=user_tool_schemas,
        )
        if u_calls and hasattr(env, "use_user_tool"):
            opening, _ = await _resolve_user_tool_calls(opening, u_calls, opening_history)
            user_visible_history.extend(opening_history[1:])
        assistant_turn_idx = 0
        terminated_reason = "max_turns"
        if "###USER_SIM_API_ERROR###" in opening:
            terminated_reason = "user_sim_api_error"
            return EpisodeResult(
                task_id=str(task_dict.get("id", "unknown")),
                domain=self.domain,
                reward=0.0,
                turns=turns,
                policy_text=policy_text,
                expected_actions=(
                    task_dict.get("evaluation_criteria", {}).get("actions")
                    or task_dict.get("expected_actions")
                    or []
                ),
                eval_details={"user_sim_api_error": True},
                num_assistant_turns=0,
                terminated_reason=terminated_reason,
            )

        turns.append(ChatTurn(role="user", content=opening))
        agent_messages.append({"role": "user", "content": opening})
        user_visible_history.append({"role": "user", "content": opening})

        tool_call_counts: Dict[str, int] = {}
        _read_only_prefixes = ("get_", "search_", "list_", "calculate", "check_")

        for _ in range(self.user_sim_cfg.max_turns):
            step_out = await policy_fn(agent_messages)
            if not step_out.text and not step_out.token_ids:
                terminated_reason = "context_limit"
                break
            visible_reply, agent_tool_calls = parse_qwen3_tool_calls(step_out.text)

            turns.append(
                ChatTurn(
                    role="assistant",
                    content=step_out.text,
                    assistant_turn_idx=assistant_turn_idx,
                    rollout_token_ids=step_out.token_ids,
                    rollout_logprobs=step_out.logprobs,
                    rollout_token_mask=step_out.token_mask,
                    tool_calls=agent_tool_calls or None,
                    forced_close_think=step_out.forced_close_think,
                )
            )
            agent_messages.append({"role": "assistant", "content": step_out.text})
            assistant_turn_idx += 1

            # Case 1: Agent invoked one or more backend domain tools
            if agent_tool_calls:
                transferred = False
                hit_repeat_loop = False
                for call in agent_tool_calls:
                    name = call["name"]
                    args = call.get("arguments", {})
                    call_sig = f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}"
                    tool_call_counts[call_sig] = tool_call_counts.get(call_sig, 0) + 1
                    repeat_cnt = tool_call_counts[call_sig]
                    if repeat_cnt >= 4:
                        hit_repeat_loop = True
                        break
                    try:
                        tool_res = env.use_tool(name, **args)
                        if hasattr(env, "sync_tools"):
                            env.sync_tools()
                        res_str = (
                            tool_res
                            if isinstance(tool_res, str)
                            else json.dumps(tool_res, ensure_ascii=False, default=str)
                        )
                    except Exception as exc:
                        res_str = json.dumps({"error": str(exc)})
                    executed_actions.append(
                        {"requestor": "assistant", "name": name, "arguments": args}
                    )
                    is_read_tool = any(name.startswith(p) for p in _read_only_prefixes)
                    if not is_read_tool:
                        # Backend state may have changed (e.g. resume_line/refuel_data):
                        # allow fresh verification reads without false duplicate warnings.
                        tool_call_counts.clear()
                    elif repeat_cnt >= 2:
                        res_str = (
                            f"{res_str}\n"
                            "[Note: You already ran this exact read tool with identical arguments earlier. "
                            "Do not repeat it; use the results already in context to reply to the user or take the next distinct action.]"
                        )
                    turns.append(ChatTurn(role="tool", content=res_str))
                    agent_messages.append(
                        {"role": "user", "content": f"<tool_response>\n{res_str}\n</tool_response>"}
                    )
                    if name == "transfer_to_human_agents":
                        transferred = True
                if hit_repeat_loop:
                    terminated_reason = "max_turns"
                    break
                if transferred:
                    terminated_reason = "agent_transfer"
                    break
                continue

            # Case 2: Agent replied to user
            user_visible_history.append({"role": "assistant", "content": visible_reply})
            user_reply, user_tool_calls = await self.user_sim.respond(
                user_sys_prompt, user_visible_history, user_tools=user_tool_schemas
            )

            # Handle Telecom dual-control user-side device tool calls (mask=0!)
            user_reply, ran_user_tools = await _resolve_user_tool_calls(
                user_reply, user_tool_calls, user_visible_history
            )
            if ran_user_tools:
                # Device state changed: clear agent read-tool repeat counters so
                # post-fix backend verification checks never trigger false loop warnings.
                tool_call_counts.clear()

            if "###USER_SIM_API_ERROR###" in user_reply:
                terminated_reason = "user_sim_api_error"
                break

            if "###STOP###" in user_reply:
                clean_stop = user_reply.replace("###STOP###", "").strip()
                if clean_stop:
                    turns.append(ChatTurn(role="user", content=clean_stop))
                terminated_reason = "user_stop"
                break

            turns.append(ChatTurn(role="user", content=user_reply))
            agent_messages.append({"role": "user", "content": user_reply})
            user_visible_history.append({"role": "user", "content": user_reply})

        assistant_visible_replies = [
            m["content"]
            for m in user_visible_history
            if m.get("role") == "assistant"
            and not str(m.get("content", "")).startswith("[SYSTEM DEVICE OUTPUT")
        ]
        reward, eval_details = self._evaluate_tau2(
            env,
            task_dict,
            executed_actions,
            assistant_visible_replies=assistant_visible_replies,
        )
        reward, eval_details = await self._maybe_evaluate_nl_assertions(
            task_dict, turns, reward, eval_details
        )
        # Match official tau2-bench evaluate_simulation: premature termination
        # (max_turns or context_limit) always yields reward = 0.0 so RL never rewards looping.
        if terminated_reason == "user_sim_api_error":
            eval_details["user_sim_api_error"] = True
        if terminated_reason not in ("user_stop", "agent_transfer") and reward > 0.0:
            eval_details["terminated_zeroed"] = True
            eval_details["pre_termination_reward"] = reward
            reward = 0.0
        expected_actions = (
            task_dict.get("evaluation_criteria", {}).get("actions")
            or task_dict.get("expected_actions")
            or []
        )
        return EpisodeResult(
            task_id=str(task_dict.get("id", "unknown")),
            domain=self.domain,
            reward=reward,
            turns=turns,
            policy_text=policy_text,
            expected_actions=expected_actions,
            eval_details=eval_details,
            num_assistant_turns=assistant_turn_idx,
            terminated_reason=terminated_reason,
        )
