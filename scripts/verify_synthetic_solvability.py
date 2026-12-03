#!/usr/bin/env python3
"""Layer-4 End-to-End Frontier Solvability Filter for Synthetic τ²-bench Tasks.

Runs a strong Gemini agent inside our exact `Tau2DomainRunner` against the real
user simulator (`gemini-3.8-flash`) on every synthetic task in
`data/airline_train_augmented.json`:
  - Tier 1: `gemini-3.8-flash` agent on all synthetic tasks (fast & cheap).
  - Tier 2: `gemini-4-neon` agent ONLY on tasks that failed Tier 1 (distinguishes
    genuinely hard tasks from ambiguous/unsolvable synthetic prompts).

Any synthetic task that scores `reward = 1.0` in Tier 1 or Tier 2 is provably
unambiguous, policy-sound, and solvable end-to-end. Tasks failing both tiers are
pruned when `--prune-in-place` is passed, while all official train tasks are kept
100% untouched.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tau2_opd.config import UserSimConfig
from tau2_opd.critic import is_fatal_api_error, preflight_gemini_check, resolve_gemini_api_key
from tau2_opd.data_gen import assert_no_holdout_leakage, load_tasks_json
from tau2_opd.env_wrapper import AgentStepOutput, Tau2DomainRunner
from tau2_opd.trainer import classify_episode_failure


class GeminiAgentPolicy:
    """Async Gemini agent matching our exact Qwen3 `<tool_call>` rollout interface."""

    def __init__(self, model_name: str, temperature: float = 0.1) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self._api_key = resolve_gemini_api_key()
        self._tls = threading.local()

    def _get_client(self) -> Any:
        client = getattr(self._tls, "client", None)
        if client is None:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore

            client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=90_000),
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
                sys_prompt = text
                continue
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
            "max_output_tokens": 2048,
        }
        if hasattr(types, "ThinkingConfig"):
            try:
                gen_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="low")
            except TypeError:
                pass

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(**gen_kwargs),
                )
                return (resp.text or "").strip()
            except Exception as exc:
                last_err = exc
                if is_fatal_api_error(exc):
                    raise RuntimeError(
                        f"Fatal Gemini API error ({self.model_name}): {exc}"
                    ) from exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Agent call failed after retries ({self.model_name}): {last_err}")

    async def __call__(self, messages: List[Dict[str, str]]) -> AgentStepOutput:
        text = await asyncio.to_thread(self._call_sync, messages)
        return AgentStepOutput(text=text)


async def run_tier(
    tasks: List[Dict[str, Any]],
    agent_model: str,
    user_sim_model: str,
    max_turns: int,
    max_concurrency: int,
    tier_label: str,
) -> Dict[str, Dict[str, Any]]:
    runner = Tau2DomainRunner(
        domain="airline",
        user_sim_cfg=UserSimConfig(
            train_model=user_sim_model,
            eval_model=user_sim_model,
            temperature=0.2,
            max_turns=max_turns,
        ),
        eval_mode=True,
    )
    policy = GeminiAgentPolicy(model_name=agent_model, temperature=0.1)
    sem = asyncio.Semaphore(max_concurrency)
    results: Dict[str, Dict[str, Any]] = {}
    done = 0
    passed = 0
    t0 = time.time()

    async def _one(task: Dict[str, Any]) -> None:
        nonlocal done, passed
        tid = str(task["id"])
        async with sem:
            try:
                ep = await asyncio.wait_for(runner.run_episode(task, policy), timeout=180.0)
                cat = classify_episode_failure(ep)
                ok = ep.reward > 0.5
                results[tid] = {
                    "task_id": tid,
                    "tier": tier_label,
                    "agent_model": agent_model,
                    "reward": float(ep.reward),
                    "terminated_reason": ep.terminated_reason,
                    "failure_category": cat,
                    "num_assistant_turns": ep.num_assistant_turns,
                    "db_match": (ep.eval_details or {}).get("db_match"),
                    "missing_communicate_info": (ep.eval_details or {}).get("missing_communicate_info") or [],
                    "expected_tools": [str(a.get("name", "")) for a in (ep.expected_actions or [])],
                    "executed_tools": [
                        str(a.get("name", ""))
                        for a in ((ep.eval_details or {}).get("executed_actions") or [])
                    ],
                }
                if ok:
                    passed += 1
            except Exception as exc:
                results[tid] = {
                    "task_id": tid,
                    "tier": tier_label,
                    "agent_model": agent_model,
                    "reward": 0.0,
                    "terminated_reason": "error",
                    "failure_category": f"exception:{type(exc).__name__}",
                    "error": str(exc)[:300],
                }
            done += 1
            if done % 15 == 0 or done == len(tasks):
                print(
                    f"[{tier_label}:{agent_model}] {done}/{len(tasks)} done | "
                    f"passed={passed}/{done} ({100.0 * passed / done:.1f}%) | "
                    f"{time.time() - t0:.1f}s",
                    flush=True,
                )

    await asyncio.gather(*[_one(t) for t in tasks])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Layer-4 end-to-end synthetic task solvability filter")
    parser.add_argument("--input", default="data/airline_synth_only_train.json")
    parser.add_argument("--holdout-ids", default="data/holdout_ids.json")
    parser.add_argument("--audit-out", default="data/airline_synthetic_solvability_audit.json")
    parser.add_argument("--tier1-model", default="gemini-3.8-flash")
    parser.add_argument("--tier2-model", default="gemini-4-neon")
    parser.add_argument("--user-sim-model", default="gemini-3.8-flash")
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on synthetic tasks (0=all)")
    parser.add_argument(
        "--min-synth-index",
        type=int,
        default=0,
        help="Verify only synthetic tasks with numeric suffix >= this index (preserving earlier verified tasks on --prune-in-place).",
    )
    parser.add_argument("--prune-in-place", action="store_true")
    args = parser.parse_args()

    import re

    all_tasks = load_tasks_json(args.input)
    assert_no_holdout_leakage(all_tasks, args.holdout_ids, domain="airline")

    official_tasks = [t for t in all_tasks if str(t.get("id", "")).isdigit()]
    all_synth_tasks = [t for t in all_tasks if not str(t.get("id", "")).isdigit()]

    def _synth_idx(t: Dict[str, Any]) -> int:
        m = re.search(r"(\d+)$", str(t.get("id", "")))
        return int(m.group(1)) if m else 0

    preserved_synth = [
        t for t in all_synth_tasks if args.min_synth_index > 0 and _synth_idx(t) < args.min_synth_index
    ]
    synth_tasks = [
        t for t in all_synth_tasks if args.min_synth_index <= 0 or _synth_idx(t) >= args.min_synth_index
    ]
    if args.limit > 0:
        synth_tasks = synth_tasks[: args.limit]

    print(
        f"Loaded {len(all_tasks)} tasks ({len(official_tasks)} official, "
        f"{len(preserved_synth)} preserved synthetic, {len(synth_tasks)} synthetic to verify).",
        flush=True,
    )
    preflight_gemini_check([args.tier1_model, args.tier2_model, args.user_sim_model])

    t0 = time.time()
    tier1 = asyncio.run(
        run_tier(
            synth_tasks,
            agent_model=args.tier1_model,
            user_sim_model=args.user_sim_model,
            max_turns=args.max_turns,
            max_concurrency=args.max_concurrency,
            tier_label="tier1",
        )
    )
    failed_t1 = [t for t in synth_tasks if tier1[str(t["id"])]["reward"] <= 0.5]
    tier2: Dict[str, Dict[str, Any]] = {}
    if failed_t1:
        print(
            f"\nRetrying {len(failed_t1)} Tier-1 failures with Tier-2 frontier agent ({args.tier2_model})...",
            flush=True,
        )
        tier2 = asyncio.run(
            run_tier(
                failed_t1,
                agent_model=args.tier2_model,
                user_sim_model=args.user_sim_model,
                max_turns=args.max_turns,
                max_concurrency=min(12, args.max_concurrency),
                tier_label="tier2",
            )
        )

    final_records: Dict[str, Dict[str, Any]] = {}
    kept_synth: List[Dict[str, Any]] = []
    pruned_synth: List[Dict[str, Any]] = []
    fail_cats = Counter()
    kept_by_kind = Counter()
    pruned_by_kind = Counter()

    for t in synth_tasks:
        tid = str(t["id"])
        rec = tier2.get(tid, tier1[tid])
        final_records[tid] = rec
        acts = [a["name"] for a in (t.get("evaluation_criteria", {}).get("actions") or [])]
        muts = [
            a
            for a in acts
            if a
            in (
                "book_reservation",
                "update_reservation_flights",
                "cancel_reservation",
                "update_reservation_baggages",
                "update_reservation_passengers",
                "send_certificate",
            )
        ]
        kind = "+".join(muts) if muts else "refusal_or_readonly"
        if rec["reward"] > 0.5:
            kept_synth.append(t)
            kept_by_kind[kind] += 1
        else:
            pruned_synth.append(t)
            pruned_by_kind[kind] += 1
            fail_cats[rec["failure_category"]] += 1

    summary = {
        "total_synthetic_tested": len(synth_tasks),
        "tier1_passed": sum(1 for r in tier1.values() if r["reward"] > 0.5),
        "tier2_recovered": sum(1 for r in tier2.values() if r["reward"] > 0.5),
        "total_verified_solvable": len(kept_synth),
        "total_pruned": len(pruned_synth),
        "solvable_rate": len(kept_synth) / max(1, len(synth_tasks)),
        "kept_by_kind": dict(kept_by_kind),
        "pruned_by_kind": dict(pruned_by_kind),
        "pruned_failure_categories": dict(fail_cats),
        "elapsed_sec": round(time.time() - t0, 1),
        "records": final_records,
    }
    Path(args.audit_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Layer-4 Solvability Audit Summary ===", flush=True)
    print(
        f"Tier 1 ({args.tier1_model}): {summary['tier1_passed']}/{len(synth_tasks)} passed\n"
        f"Tier 2 ({args.tier2_model}): +{summary['tier2_recovered']}/{len(failed_t1)} recovered\n"
        f"TOTAL VERIFIED SOLVABLE: {len(kept_synth)}/{len(synth_tasks)} "
        f"({100.0 * summary['solvable_rate']:.1f}%) | Pruned: {len(pruned_synth)}",
        flush=True,
    )
    print("Kept by kind:  ", dict(kept_by_kind), flush=True)
    print("Pruned by kind:", dict(pruned_by_kind), flush=True)
    print("Pruned causes: ", dict(fail_cats), flush=True)

    if args.prune_in_place and args.limit == 0:
        merged = official_tasks + preserved_synth + kept_synth
        assert_no_holdout_leakage(merged, args.holdout_ids, domain="airline")
        Path(args.input).write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"Updated {args.input}: {len(merged)} tasks ({len(official_tasks)} official + "
            f"{len(preserved_synth) + len(kept_synth)} verified synthetic).",
            flush=True,
        )


if __name__ == "__main__":
    main()
