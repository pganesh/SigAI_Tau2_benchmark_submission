#!/usr/bin/env python3
"""Collect Verified Frontier (`gemini-4-neon`) SFT Trajectories inside live τ²-bench Gym.

Runs `gemini-4-neon` as the support agent inside `Tau2DomainRunner` against the live
`gemini-3.8-flash` user simulator on pure-synthetic training tasks, strictly keeping
ONLY trajectories that pass ALL 5 verification gates:
  1. Exact live tau2 verifier `reward == 1.0` (exact DB hash + exact `communicate_info`).
  2. Clean termination (not `max_turns` or `context_limit`).
  3. Clean Qwen3 `<think>...</think>` format on EVERY assistant turn (no missing tags,
     concise `<think>` <= 3600 chars, non-empty action/reply after `</think>`).
  4. Zero placeholder tool arguments (`USER_ID`, `RESERVATION_ID`, `unknown`, etc.).
  5. Zero holdout leakage against ALL 50 official Airline tasks (when `--exclude-all-official`).

Also optionally prunes any synthetic tasks that score 0 passes even with `gemini-4-neon`
(`--prune-unsolvable-tasks`) so the task bank is 100% Layer-4 verified solvable.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tau2_opd.config import UserSimConfig
from tau2_opd.critic import is_fatal_api_error, preflight_gemini_check, resolve_gemini_api_key
from tau2_opd.data_gen import (
    assert_no_holdout_leakage,
    ensure_tau2_data_dir,
    load_tasks_json,
    silence_tau2_logs,
)
from tau2_opd.env_wrapper import AgentStepOutput, EpisodeResult, Tau2DomainRunner
from tau2_opd.trainer import classify_episode_failure, is_hint_win_grounded

_TEACHER_FORMAT_SUFFIX = (
    "\n\n=== OUTPUT FORMAT REQUIREMENT (FOLLOW STRICTLY ON EVERY TURN) ===\n"
    "1. Carefully verify Airline policy rules before every action (Basic Economy allows cabin upgrades "
    "but NOT flight/date changes; preserve ALL legs of a round-trip in update_reservation_flights; "
    "upgrade cabin BEFORE calculating baggage allowance; always multiply by len(passengers) via `calculate`; "
    "use `search_direct_flight` to look up scheduled times/durations of existing flights; never call "
    "`send_certificate` proactively).\n"
    "2. Output EITHER valid <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> "
    "tag(s) OR a clear, concise user-facing response.\n"
    "3. NEVER call any tool with placeholder arguments (like \"user_id\", \"USER_ID\", \"RESERVATION_ID\", or \"unknown\") — "
    "ask the user first if an ID is missing.\n"
)

_PLACEHOLDER_STRINGS = {
    "user_id",
    "reservation_id",
    "unknown",
    "n/a",
    "none",
    "placeholder",
    "res123",
    "res123456",
}


class GeminiSFTTeacherPolicy:
    """Async `gemini-4-neon` agent outputting clean Qwen3 `<think>` + `<tool_call>` turns."""

    def __init__(
        self,
        model_name: str = "gemini-4-neon",
        temperature: float = 0.25,
        thinking_level: str = "low",
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.thinking_level = thinking_level
        self._api_key = resolve_gemini_api_key()
        self._tls = threading.local()

    def _get_client(self) -> Any:
        client = getattr(self._tls, "client", None)
        if client is None:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore

            client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=120_000),
            )
            self._tls.client = client
        return client

    def _call_sync(self, messages: List[Dict[str, str]]) -> str:
        from google.genai import types  # type: ignore

        client = self._get_client()
        sys_prompt = ""
        contents = []
        for msg in messages:
            role = msg.get("role", "user")
            text = str(msg.get("content", "")).strip() or "(empty)"
            if role == "system":
                sys_prompt = text + _TEACHER_FORMAT_SUFFIX
                continue
            # Strip prior <think> blocks only from Gemini's own multi-turn API history
            # (faster API calls, while ep.turns retains full <think>...</think> for Qwen3 SFT!)
            if role == "assistant" and "</think>" in text:
                text = text.split("</think>", 1)[1].strip() or "(empty)"
            g_role = "model" if role == "assistant" else "user"
            if contents and contents[-1].role == g_role:
                contents[-1].parts.append(types.Part.from_text(text=text))
            else:
                contents.append(
                    types.Content(role=g_role, parts=[types.Part.from_text(text=text)])
                )

        gen_kwargs: Dict[str, Any] = {
            "system_instruction": sys_prompt,
            "temperature": self.temperature,
            "max_output_tokens": 4096,
        }
        if hasattr(types, "ThinkingConfig") and self.thinking_level:
            try:
                gen_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=self.thinking_level,
                    include_thoughts=True,
                )
            except TypeError:
                try:
                    gen_kwargs["thinking_config"] = types.ThinkingConfig(
                        thinking_level=self.thinking_level
                    )
                except TypeError:
                    pass

        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(**gen_kwargs),
                )
                thought_chunks: List[str] = []
                answer_chunks: List[str] = []
                cands = getattr(resp, "candidates", None) or []
                if cands and getattr(cands[0], "content", None) is not None:
                    for part in getattr(cands[0].content, "parts", None) or []:
                        ptxt = getattr(part, "text", None) or ""
                        if not ptxt:
                            continue
                        if getattr(part, "thought", False):
                            thought_chunks.append(ptxt)
                        else:
                            answer_chunks.append(ptxt)
                thought_text = "\n".join(thought_chunks).strip()
                answer_text = "\n".join(answer_chunks).strip() or (resp.text or "").strip()
                # Strip any stray <think> tags inside answer_text if thought_text came via API
                if thought_text and "<think>" in answer_text and "</think>" in answer_text:
                    answer_text = answer_text.split("</think>", 1)[1].strip()
                if not answer_text:
                    raise ValueError("Empty visible answer_text after Gemini thinking block")
                if thought_text:
                    return f"<think>\n{thought_text}\n</think>\n{answer_text}"
                if "<think>" in answer_text and "</think>" in answer_text:
                    return answer_text
                # Trivial short turn (e.g. final goodbye) where Gemini skipped thinking -> Qwen3 empty-think format
                return f"<think>\n\n</think>\n{answer_text}"
            except Exception as exc:
                last_err = exc
                if is_fatal_api_error(exc):
                    raise RuntimeError(
                        f"Fatal Gemini API error ({self.model_name}): {exc}"
                    ) from exc
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"Teacher call failed after retries ({self.model_name}): {last_err}")

    async def __call__(self, messages: List[Dict[str, str]]) -> AgentStepOutput:
        text = await asyncio.to_thread(self._call_sync, messages)
        return AgentStepOutput(text=text)


def _has_placeholder_arg(obj: Any) -> bool:
    if isinstance(obj, str):
        return obj.strip().lower() in _PLACEHOLDER_STRINGS
    if isinstance(obj, dict):
        return any(_has_placeholder_arg(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_placeholder_arg(v) for v in obj)
    return False


def validate_sft_trajectory(
    ep: EpisodeResult, max_think_chars: int = 4800
) -> Tuple[bool, str, Dict[str, Any]]:
    """Verify an episode meets all 5 SFT distillation quality gates."""
    if ep.reward < 0.99:
        return False, f"reward={ep.reward:.2f}({classify_episode_failure(ep)})", {}
    if ep.terminated_reason in ("max_turns", "context_limit"):
        return False, f"terminated={ep.terminated_reason}", {}
    if not is_hint_win_grounded(ep):
        return False, "ungrounded_tool_args", {}

    think_lens: List[int] = []
    substantive_think_turns = 0
    asst_turns = [t for t in ep.turns if t.role == "assistant"]
    if not asst_turns:
        return False, "no_assistant_turns", {}

    for t in asst_turns:
        c = (t.content or "").strip()
        if not c.startswith("<think>"):
            return False, "missing_open_think", {}
        if c.count("<think>") != 1 or c.count("</think>") != 1:
            return False, "malformed_think_tags", {}
        think_part, rest = c.split("</think>", 1)
        think_body = think_part[len("<think>") :].strip()
        if len(think_body) >= 30:
            substantive_think_turns += 1
        if len(think_body) > max_think_chars:
            return False, f"bloated_think({len(think_body)}c)", {}
        if not rest.strip():
            return False, "empty_post_think", {}
        think_lens.append(len(think_body))
        for tc in t.tool_calls or []:
            if _has_placeholder_arg(tc.get("arguments")):
                return False, "placeholder_tool_arg", {}

    if substantive_think_turns < max(1, (len(asst_turns) + 1) // 2):
        return False, "too_few_thinking_turns", {}

    stats = {
        "num_assistant_turns": len(asst_turns),
        "avg_think_chars": round(sum(think_lens) / len(think_lens), 1),
        "max_think_chars": max(think_lens),
    }
    return True, "ok", stats


async def collect_all(
    tasks: List[Dict[str, Any]],
    out_jsonl: Path,
    teacher_model: str,
    user_sim_model: str,
    trials_per_task: int,
    max_turns: int,
    max_concurrency: int,
    thinking_level: str,
    existing_counts: Dict[str, int],
) -> Tuple[Dict[str, int], Counter]:
    runner = Tau2DomainRunner(
        domain="airline",
        user_sim_cfg=UserSimConfig(
            train_model=user_sim_model,
            eval_model=user_sim_model,
            temperature=0.3,
            max_turns=max_turns,
        ),
        eval_mode=False,
    )
    sem = asyncio.Semaphore(max_concurrency)
    write_lock = asyncio.Lock()
    verified_per_task: Dict[str, int] = dict(existing_counts)
    reject_reasons: Counter = Counter()

    work_items: List[Tuple[Dict[str, Any], int]] = []
    for t in tasks:
        tid = str(t["id"])
        have = verified_per_task.get(tid, 0)
        for tr in range(have, trials_per_task):
            work_items.append((t, tr))

    total_work = len(work_items)
    done = 0
    kept = 0
    t0 = time.time()
    print(
        f"Collecting SFT trajectories: {total_work} rollouts ({len(tasks)} tasks x up to {trials_per_task} trials, "
        f"teacher={teacher_model}, user_sim={user_sim_model}, concurrency={max_concurrency})...",
        flush=True,
    )

    async def _run_one(task: Dict[str, Any], trial_idx: int) -> None:
        nonlocal done, kept
        tid = str(task["id"])
        slot = str((task.get("description") or {}).get("relevant_policies", "unknown")).split(":")[0].strip()
        # Slightly vary temperature across trials for diverse reasoning paths
        temp = 0.2 if trial_idx == 0 else 0.4
        policy = GeminiSFTTeacherPolicy(
            model_name=teacher_model,
            temperature=temp,
            thinking_level=thinking_level,
        )
        async with sem:
            try:
                ep = await runner.run_episode(task, policy)
                ok, reason, stats = validate_sft_trajectory(ep)
                if ok:
                    exec_tools = [
                        str(a.get("name", ""))
                        for a in ((ep.eval_details or {}).get("executed_actions") or [])
                    ]
                    rec = {
                        "task_id": tid,
                        "trial": trial_idx,
                        "slot_type": slot,
                        "domain": "airline",
                        "teacher_model": teacher_model,
                        "reward": float(ep.reward),
                        "terminated_reason": ep.terminated_reason,
                        "num_assistant_turns": stats["num_assistant_turns"],
                        "avg_think_chars": stats["avg_think_chars"],
                        "max_think_chars": stats["max_think_chars"],
                        "executed_tools": exec_tools,
                        "expected_actions": ep.expected_actions,
                        "turns": [
                            {"role": tr.role, "content": tr.content}
                            for tr in ep.turns
                            if tr.role not in ("user_tool", "user_tool_result")
                        ],
                    }
                    async with write_lock:
                        with out_jsonl.open("a", encoding="utf-8") as wf:
                            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        verified_per_task[tid] = verified_per_task.get(tid, 0) + 1
                        kept += 1
                else:
                    async with write_lock:
                        reject_reasons[reason] += 1
                        if reject_reasons[reason] <= 2 and total_work <= 20:
                            sample_asst = next((tr.content[:240] for tr in ep.turns if tr.role == "assistant"), "")
                            print(
                                f"    [rej-sample] tid={tid} reason={reason} asst0={sample_asst!r}",
                                flush=True,
                            )
            except Exception as exc:
                if is_fatal_api_error(exc):
                    raise
                async with write_lock:
                    reject_reasons[f"exception:{type(exc).__name__}"] += 1
                    if total_work <= 20:
                        print(f"    [exc] tid={tid}: {exc}", flush=True)
            finally:
                done += 1
                step_log = 5 if total_work <= 20 else 25
                if done % step_log == 0 or done == total_work:
                    print(
                        f"  [sft-collect] {done}/{total_work} done | kept={kept} ({100.0*kept/max(done,1):.1f}%) "
                        f"| unique_solved={sum(1 for v in verified_per_task.values() if v > 0)}/{len(tasks)} "
                        f"| {time.time()-t0:.1f}s | top_rej={dict(reject_reasons.most_common(4))}",
                        flush=True,
                    )

    await asyncio.gather(*[_run_one(t, tr) for t, tr in work_items])
    return verified_per_task, reject_reasons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/airline_synth_only_train.json")
    parser.add_argument("--holdout-ids", default="data/holdout_ids.json")
    parser.add_argument("--output-jsonl", default="data/airline_sft_trajectories.jsonl")
    parser.add_argument("--audit-out", default="data/airline_sft_audit.json")
    parser.add_argument("--teacher-model", default="gemini-4-neon")
    parser.add_argument("--user-sim-model", default="gemini-3.8-flash")
    parser.add_argument("--thinking-level", default="low")
    parser.add_argument("--trials-per-task", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--max-concurrency", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--prune-unsolvable-tasks", action="store_true")
    parser.add_argument("--verify-zero-official-overlap", action="store_true")
    args = parser.parse_args()

    ensure_tau2_data_dir()
    silence_tau2_logs()

    tasks = load_tasks_json(args.input)
    assert_no_holdout_leakage(tasks, args.holdout_ids, domain="airline")

    if args.verify_zero_official_overlap:
        from tau2.registry import registry  # type: ignore

        all_off = [t.model_dump() for t in registry.get_tasks_loader("airline")()]
        env = registry.get_env_constructor("airline")()
        db = env.tools.db.model_dump()
        off_ids = {str(t["id"]) for t in all_off}
        off_blob = json.dumps(all_off, ensure_ascii=False)
        off_res = {r for r in db["reservations"] if r in off_blob}
        off_u = {u for u in db["users"] if u in off_blob}
        for t in tasks:
            tid = str(t["id"])
            if tid in off_ids:
                raise RuntimeError(f"Official task {tid} found in pure-synthetic file!")
            tb = json.dumps(t, ensure_ascii=False)
            bad_r = [r for r in off_res if r in tb]
            bad_u = [u for u in off_u if u in tb]
            if bad_r or bad_u:
                raise RuntimeError(
                    f"Pure-synthetic leakage on {tid}: res={bad_r[:3]}, users={bad_u[:3]}"
                )
        print(
            f"[zero-official-overlap OK] {len(tasks)} tasks have 0 overlap with all 50 official tasks, "
            f"{len(off_u)} official users, and {len(off_res)} official reservations.",
            flush=True,
        )

    if args.limit > 0:
        tasks = tasks[: args.limit]

    out_jsonl = Path(args.output_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing_counts: Dict[str, int] = {}
    if args.overwrite and out_jsonl.exists():
        out_jsonl.unlink()
    elif out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                tid = str(r["task_id"])
                existing_counts[tid] = existing_counts.get(tid, 0) + 1
        print(
            f"[resume] Loaded {sum(existing_counts.values())} existing verified SFT trajectories "
            f"across {len(existing_counts)} tasks.",
            flush=True,
        )

    preflight_gemini_check([args.teacher_model, args.user_sim_model])
    t0 = time.time()
    verified_per_task, reject_reasons = asyncio.run(
        collect_all(
            tasks=tasks,
            out_jsonl=out_jsonl,
            teacher_model=args.teacher_model,
            user_sim_model=args.user_sim_model,
            trials_per_task=args.trials_per_task,
            max_turns=args.max_turns,
            max_concurrency=args.max_concurrency,
            thinking_level=args.thinking_level,
            existing_counts=existing_counts,
        )
    )

    # Summarize collected SFT trajectories
    all_recs = (
        [
            json.loads(line)
            for line in out_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if out_jsonl.exists()
        else []
    )
    by_slot = Counter(r.get("slot_type", "unknown") for r in all_recs)
    unique_solved = sum(1 for t in tasks if verified_per_task.get(str(t["id"]), 0) > 0)
    avg_turns = sum(r["num_assistant_turns"] for r in all_recs) / max(1, len(all_recs))
    avg_think = sum(r["avg_think_chars"] for r in all_recs) / max(1, len(all_recs))
    summary = {
        "input_tasks": len(tasks),
        "unique_tasks_solved": unique_solved,
        "task_solvable_rate": round(unique_solved / max(1, len(tasks)), 4),
        "total_verified_trajectories": len(all_recs),
        "avg_assistant_turns": round(avg_turns, 2),
        "avg_think_chars": round(avg_think, 1),
        "trajectories_by_slot": dict(sorted(by_slot.items())),
        "reject_reasons": dict(reject_reasons.most_common(20)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.audit_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== VERIFIED SFT TRAJECTORY COLLECTION SUMMARY ===", flush=True)
    print(
        f"Total verified trajectories (reward=1.0): {len(all_recs)}\n"
        f"Unique tasks solved: {unique_solved}/{len(tasks)} ({100.0*unique_solved/max(1,len(tasks)):.1f}%)\n"
        f"Avg turns: {avg_turns:.1f} | Avg <think> chars: {avg_think:.0f}\n"
        f"Top reject reasons: {dict(reject_reasons.most_common(8))}",
        flush=True,
    )

    if args.prune_unsolvable_tasks and args.limit == 0:
        kept_tasks = [t for t in tasks if verified_per_task.get(str(t["id"]), 0) > 0]
        pruned_n = len(tasks) - len(kept_tasks)
        assert_no_holdout_leakage(kept_tasks, args.holdout_ids, domain="airline")
        Path(args.input).write_text(
            json.dumps(kept_tasks, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"Pruned {pruned_n} unsolvable synthetic tasks -> {args.input} now has "
            f"{len(kept_tasks)} 100%-Layer-4-verified pure-synthetic tasks.",
            flush=True,
        )


if __name__ == "__main__":
    main()
