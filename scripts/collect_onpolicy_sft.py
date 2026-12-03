#!/usr/bin/env python3
"""Collect 100% On-Policy, Native-<think>, Execution-Verified Self-SFT Trajectories via vLLM.

Unlike off-policy foreign-teacher SFT (which distills another model's `<think>` tokens and can
damage Qwen's native reasoning distribution), this script runs **Qwen/Qwen3.5-9B itself** via vLLM
across the training split (`30` official train + clean `v10` synthetic tasks):

  1. Runs `unguided_trials` (default 4) unguided rollouts per task in batched async waves.
  2. Strictly filters wins to keep ONLY clean, native-`<think>`, loop-free trajectories:
       - `reward > 0.5` (exact final DB hash + communicate_info)
       - `terminated_reason in ("user_stop", "agent_transfer")`
       - `missing_</think> == 0`
       - `avg_think_chars >= min_avg_think_chars` (default 120c) & `empty_think_rate <= max_empty_think_rate` (default 0.55)
       - `num_assistant_turns <= max_assistant_turns` (default 16)
  3. On any hard task that yields `< min_wins_before_hint` (default 1) clean unguided wins,
     calls `FrontierCritic` once for a grounded policy-rule-only reminder (ZERO IDs/answers),
     runs `hint_trials` (default 6) rollouts of **Qwen/Qwen3.5-9B itself**, strips the guidance
     (already omitted from `ep.turns[0]`), verifies `is_hint_win_grounded(ep)`, and applies the
     exact same `<think>`-intact quality filter!
  4. Writes verified records incrementally to JSONL (crash-safe resume by `task_id` on Drive).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tau2_opd.config import CriticConfig, ModelConfig, RolloutConfig, UserSimConfig
from tau2_opd.critic import FrontierCritic, preflight_gemini_check
from tau2_opd.data_gen import assert_no_holdout_leakage, ensure_tau2_data_dir, load_tasks_json
from tau2_opd.env_wrapper import EpisodeResult, Tau2DomainRunner
from tau2_opd.rollout_vllm import VLLMRolloutManager
from tau2_opd.trainer import (
    episode_forced_close_think_count,
    episode_missing_close_think_count,
    episode_think_stats,
    is_hint_win_grounded,
)


def summarize_base_task_validation(
    task_id: str,
    unguided_eps: Sequence[EpisodeResult],
    hint_clean_wins: int,
) -> Dict[str, Any]:
    """Compute Layer-5 Base-Model health telemetry & quarantine decision for a single task."""
    valid_eps = [e for e in unguided_eps if e.terminated_reason != "user_sim_api_error"]
    n = max(1, len(valid_eps))
    n_pass = sum(1 for e in valid_eps if float(e.reward) > 0.5)
    n_ctx = sum(1 for e in valid_eps if e.terminated_reason == "context_limit")
    n_mt = sum(1 for e in valid_eps if e.terminated_reason == "max_turns")

    tot_turns = 0
    tot_miss = 0
    tot_forced = 0
    tot_emp = 0
    tot_chars = 0
    for e in valid_eps:
        m_c, t_c = episode_missing_close_think_count(e)
        f_c, _ = episode_forced_close_think_count(e)
        emp_c, ch_c, _ = episode_think_stats(e)
        tot_turns += t_c
        tot_miss += m_c
        tot_forced += f_c
        tot_emp += emp_c
        tot_chars += ch_c

    denom_t = max(1, tot_turns)
    base_pass_rate = n_pass / n
    ctx_rate = n_ctx / n
    mt_rate = n_mt / n
    miss_rate = tot_miss / denom_t
    forced_rate = tot_forced / denom_t
    emp_rate = tot_emp / denom_t
    avg_thk = tot_chars / denom_t

    reasons: List[str] = []
    is_synth = str(task_id).startswith("synth_")
    if is_synth and valid_eps:
        if ctx_rate >= 0.50:
            reasons.append(f"high_context_limit:{ctx_rate:.2f}")
        if mt_rate >= 0.50:
            reasons.append(f"high_max_turns:{mt_rate:.2f}")
        if miss_rate >= 0.25:
            reasons.append(f"high_missing_close_think:{miss_rate:.2f}")
        if forced_rate >= 0.35:
            reasons.append(f"high_forced_close_think:{forced_rate:.2f}")
        if base_pass_rate == 0.0 and int(hint_clean_wins) == 0:
            reasons.append("unsolvable_even_with_hint")

    return {
        "task_id": str(task_id),
        "is_synthetic": is_synth,
        "valid_trials": len(valid_eps),
        "base_pass_rate": round(base_pass_rate, 4),
        "context_limit_rate": round(ctx_rate, 4),
        "max_turns_rate": round(mt_rate, 4),
        "missing_close_think_rate": round(miss_rate, 4),
        "forced_close_think_rate": round(forced_rate, 4),
        "avg_think_chars": round(avg_thk, 1),
        "empty_think_rate": round(emp_rate, 4),
        "hint_clean_wins": int(hint_clean_wins),
        "quarantined": bool(reasons),
        "quarantine_reasons": reasons,
    }


def is_clean_onpolicy_sft_win(
    ep: EpisodeResult,
    *,
    is_hint: bool = False,
    min_avg_think_chars: float = 120.0,
    max_empty_think_rate: float = 0.55,
    max_assistant_turns: int = 16,
) -> Tuple[bool, str, float, float]:
    """Return `(ok, reason, avg_think_chars, empty_think_rate)` for a candidate on-policy SFT win."""
    if float(ep.reward) <= 0.5:
        return False, "failed_reward", 0.0, 1.0
    if ep.terminated_reason not in ("user_stop", "agent_transfer"):
        return False, f"bad_termination:{ep.terminated_reason}", 0.0, 1.0
    miss_t, _ = episode_missing_close_think_count(ep)
    if miss_t > 0:
        return False, "missing_close_think", 0.0, 1.0
    if ep.num_assistant_turns > int(max_assistant_turns):
        return False, f"too_many_turns:{ep.num_assistant_turns}", 0.0, 1.0
    emp_t, t_chars, tot_t = episode_think_stats(ep)
    avg_c = t_chars / max(1, tot_t)
    emp_r = emp_t / max(1, tot_t)
    if avg_c < float(min_avg_think_chars) or emp_r > float(max_empty_think_rate):
        return False, f"collapsed_think(avg={avg_c:.0f}c,emp={emp_r:.2f})", avg_c, emp_r
    if is_hint and not is_hint_win_grounded(ep):
        return False, "ungrounded_hint_win", avg_c, emp_r
    return True, "ok", avg_c, emp_r


def episode_to_sft_record(
    ep: EpisodeResult,
    *,
    source: str,
    avg_think_chars: float,
    empty_think_rate: float,
) -> Dict[str, Any]:
    """Serialize a clean verified EpisodeResult into the exact JSONL format read by train_sft.py."""
    return {
        "task_id": str(ep.task_id),
        "domain": ep.domain,
        "source": source,
        "reward": float(ep.reward),
        "terminated_reason": ep.terminated_reason,
        "num_assistant_turns": int(ep.num_assistant_turns),
        "avg_think_chars": round(float(avg_think_chars), 1),
        "empty_think_rate": round(float(empty_think_rate), 4),
        "turns": [{"role": t.role, "content": t.content} for t in ep.turns],
    }


def _rank_clean_wins(
    wins: Sequence[Tuple[EpisodeResult, float, float]],
) -> List[Tuple[EpisodeResult, float, float]]:
    """Prefer concise, clean-thinking trajectories (low empty_think_rate, fewest turns)."""
    return sorted(
        wins,
        key=lambda item: (
            item[2] > 0.25,  # prefer <=25% empty think turns
            item[0].num_assistant_turns,
            len(item[0].turns),
        ),
    )


async def _collect_all(args: argparse.Namespace) -> None:
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_marker = out_path.with_suffix(".complete.json")

    if done_marker.exists() and out_path.exists() and not args.overwrite:
        info = json.loads(done_marker.read_text(encoding="utf-8"))
        print(
            f"[onpolicy_sft] Found completed collection marker {done_marker} "
            f"(records={info.get('total_records')}, tasks_covered={info.get('tasks_covered')}). Skipping!",
            flush=True,
        )
        return

    ensure_tau2_data_dir()
    tasks = load_tasks_json(args.train_tasks)
    assert_no_holdout_leakage(tasks, args.holdout_ids, domain=args.domain)
    print(
        f"[onpolicy_sft] Loaded {len(tasks)} verified {args.domain} train tasks (0 holdout leakage).",
        flush=True,
    )

    preflight_gemini_check([args.user_sim_model])

    val_report_path = Path(args.validation_report_out) if args.validation_report_out else None
    val_tasks_path = Path(args.validated_tasks_out) if args.validated_tasks_out else None
    val_log_jsonl = (
        val_report_path.with_suffix(".per_task.jsonl") if val_report_path is not None else None
    )

    # Resume support: load already-processed task IDs if partial JSONL exists
    seen_task_ids: set[str] = set()
    existing_records = 0
    existing_val_by_tid: Dict[str, Dict[str, Any]] = {}
    if out_path.exists() and not args.overwrite:
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            seen_task_ids.add(str(rec.get("task_id", "")))
            existing_records += 1
        if val_log_jsonl is not None and val_log_jsonl.exists():
            for line in val_log_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                vrec = json.loads(line)
                existing_val_by_tid[str(vrec.get("task_id", ""))] = vrec
                seen_task_ids.add(str(vrec.get("task_id", "")))
        print(
            f"[onpolicy_sft] Resuming: {existing_records} records already saved across {len(seen_task_ids)} tasks.",
            flush=True,
        )
    elif args.overwrite:
        if out_path.exists():
            out_path.unlink()
        if done_marker.exists():
            done_marker.unlink()
        if val_log_jsonl is not None and val_log_jsonl.exists():
            val_log_jsonl.unlink()

    remaining_tasks = [t for t in tasks if str(t.get("id", "")) not in seen_task_ids]
    if not remaining_tasks:
        print("[onpolicy_sft] All tasks already collected!", flush=True)
        done_marker.write_text(
            json.dumps(
                {"total_records": existing_records, "tasks_covered": len(seen_task_ids)},
                indent=2,
            ),
            encoding="utf-8",
        )
        return

    model_cfg = ModelConfig(
        base_model_id=args.base_model,
        dtype="bfloat16",
        enable_thinking=True,
        max_think_tokens_per_turn=int(args.max_think_tokens),
        max_seq_len=int(args.max_seq_len),
        lora_r=32,
        lora_alpha=64,
    )
    rollout_cfg = RolloutConfig(
        temperature=float(args.temperature),
        top_p=0.95,
        max_new_tokens_per_turn=int(args.max_new_tokens),
        vllm_gpu_memory_utilization=float(args.vllm_gpu_mem),
        enable_prefix_caching=True,
        max_batch_size=64,
        batch_wait_ms=40,
    )
    user_sim_cfg = UserSimConfig(
        train_model=args.user_sim_model,
        eval_model=args.user_sim_model,
        max_turns=int(args.max_turns),
        max_concurrent_calls=32,
    )
    critic_cfg = CriticConfig(
        model=args.critic_model,
        fallback_model=args.user_sim_model,
        max_concurrent_calls=12,
    )

    vllm = VLLMRolloutManager(model_cfg=model_cfg, rollout_cfg=rollout_cfg)
    vllm.start()
    runner = Tau2DomainRunner(domain=args.domain, user_sim_cfg=user_sim_cfg, is_eval=False)
    critic = FrontierCritic(critic_cfg)

    t0 = time.time()
    total_saved = existing_records
    tasks_covered = set(seen_task_ids)
    unguided_wins_saved = 0
    hint_wins_saved = 0
    unsolved_tasks: List[str] = []

    wave_size = max(1, int(args.wave_tasks))
    for w_start in range(0, len(remaining_tasks), wave_size):
        wave = remaining_tasks[w_start : w_start + wave_size]
        wave_num = (w_start // wave_size) + 1
        n_waves = (len(remaining_tasks) + wave_size - 1) // wave_size

        # Pass 1: Unguided rollouts from Qwen/Qwen3.5-9B itself
        coros = []
        idx_map: List[int] = []
        for idx_in_wave, task in enumerate(wave):
            for _ in range(int(args.unguided_trials)):
                idx_map.append(idx_in_wave)
                coros.append(runner.run_episode(task, vllm.generate_turn))
        eps = list(await asyncio.gather(*coros))

        by_idx: Dict[int, List[EpisodeResult]] = {i: [] for i in range(len(wave))}
        for idx_in_wave, ep in zip(idx_map, eps):
            by_idx[idx_in_wave].append(ep)

        need_hint_indices: List[int] = []
        critic_payloads: List[Dict[str, Any]] = []
        wave_records: List[Dict[str, Any]] = []

        for i, task in enumerate(wave):
            tid = str(task.get("id", ""))
            group = by_idx[i]
            clean_wins: List[Tuple[EpisodeResult, float, float]] = []
            raw_wins = 0
            for ep in group:
                if ep.reward > 0.5:
                    raw_wins += 1
                ok, _, avg_c, emp_r = is_clean_onpolicy_sft_win(
                    ep,
                    is_hint=False,
                    min_avg_think_chars=args.min_avg_think_chars,
                    max_empty_think_rate=args.max_empty_think_rate,
                    max_assistant_turns=args.max_assistant_turns,
                )
                if ok:
                    clean_wins.append((ep, avg_c, emp_r))

            if clean_wins:
                ranked = _rank_clean_wins(clean_wins)
                # Keep extra clean demos on harder tasks (<=50% unguided pass rate)
                cap = int(args.max_wins_hard) if raw_wins <= len(group) // 2 else int(args.max_wins_easy)
                for ep, avg_c, emp_r in ranked[:cap]:
                    wave_records.append(
                        episode_to_sft_record(
                            ep,
                            source="qwen35_9b_unguided",
                            avg_think_chars=avg_c,
                            empty_think_rate=emp_r,
                        )
                    )
                    unguided_wins_saved += 1
                    tasks_covered.add(tid)

            # Trigger grounded hint rescue if task had <1 clean <think>-intact win (or <=1/4 raw win)
            if len(clean_wins) == 0 or (raw_wins <= 1 and len(clean_wins) < int(args.max_wins_hard)):
                fails = [
                    ep for ep in group
                    if ep.reward <= 0.5 and ep.terminated_reason != "user_sim_api_error"
                ]
                if fails:
                    rep = sorted(
                        fails,
                        key=lambda e: (e.terminated_reason == "context_limit", e.num_assistant_turns),
                    )[0]
                    full_policy = (
                        rep.turns[0].content if rep.turns and rep.turns[0].role == "system" else rep.policy_text
                    )
                    need_hint_indices.append(i)
                    critic_payloads.append(
                        {
                            "domain": rep.domain,
                            "policy_text": full_policy,
                            "messages": [{"role": t.role, "content": t.content} for t in rep.turns],
                            "expected_actions": rep.expected_actions,
                            "eval_details": rep.eval_details,
                        }
                    )

        # Pass 2: Grounded policy-rule-only hint rescue (still 100% Qwen3.5-9B's OWN native <think>!)
        if critic_payloads:
            critiques = await critic.critique_batch(critic_payloads)
            h_coros = []
            h_map: List[int] = []
            for idx_in_wave, crit in zip(need_hint_indices, critiques):
                task = wave[idx_in_wave]
                rep_ep = by_idx[idx_in_wave][0]
                guidance = crit.to_privileged_guidance(rep_ep.expected_actions)
                for _ in range(int(args.hint_trials)):
                    h_map.append(idx_in_wave)
                    h_coros.append(
                        runner.run_episode(
                            task,
                            vllm.generate_turn,
                            extra_system_guidance=guidance,
                        )
                    )
            h_eps = list(await asyncio.gather(*h_coros))
            h_by_idx: Dict[int, List[Tuple[EpisodeResult, float, float]]] = {}
            for idx_in_wave, ep in zip(h_map, h_eps):
                ok, _, avg_c, emp_r = is_clean_onpolicy_sft_win(
                    ep,
                    is_hint=True,
                    min_avg_think_chars=args.min_avg_think_chars,
                    max_empty_think_rate=args.max_empty_think_rate,
                    max_assistant_turns=args.max_assistant_turns,
                )
                if ok:
                    h_by_idx.setdefault(idx_in_wave, []).append((ep, avg_c, emp_r))

            for idx_in_wave in need_hint_indices:
                tid = str(wave[idx_in_wave].get("id", ""))
                wins = _rank_clean_wins(h_by_idx.get(idx_in_wave, []))
                if wins:
                    for ep, avg_c, emp_r in wins[: int(args.max_wins_hard)]:
                        wave_records.append(
                            episode_to_sft_record(
                                ep,
                                source="qwen35_9b_hint_stripped",
                                avg_think_chars=avg_c,
                                empty_think_rate=emp_r,
                            )
                        )
                        hint_wins_saved += 1
                        tasks_covered.add(tid)
                elif tid not in tasks_covered:
                    unsolved_tasks.append(tid)

        # Persist Layer-5 Base-Model per-task validation records incrementally
        wave_val_recs: List[Dict[str, Any]] = []
        h_win_counts_by_idx: Dict[int, int] = {
            idx_w: len(h_by_idx.get(idx_w, [])) for idx_w in need_hint_indices
        } if critic_payloads else {}
        for i, task in enumerate(wave):
            tid = str(task.get("id", ""))
            vrec = summarize_base_task_validation(
                tid, by_idx[i], hint_clean_wins=h_win_counts_by_idx.get(i, 0)
            )
            existing_val_by_tid[tid] = vrec
            wave_val_recs.append(vrec)
        if val_log_jsonl is not None and wave_val_recs:
            val_log_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with val_log_jsonl.open("a", encoding="utf-8") as vf:
                for vrec in wave_val_recs:
                    vf.write(json.dumps(vrec, ensure_ascii=False) + "\n")

        # Persist wave incrementally to Drive (crash-safe)
        if wave_records:
            with out_path.open("a", encoding="utf-8") as wf:
                for rec in wave_records:
                    wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total_saved += len(wave_records)

        elapsed = time.time() - t0
        n_q = sum(1 for v in existing_val_by_tid.values() if v.get("quarantined"))
        print(
            f"[onpolicy_sft] wave {wave_num}/{n_waves} | total_records={total_saved} "
            f"(unguided={unguided_wins_saved}, hint_rescued={hint_wins_saved}) | "
            f"tasks_covered={len(tasks_covered)}/{len(tasks)} | quarantined={n_q} | elapsed={elapsed:.0f}s",
            flush=True,
        )

    quarantined_ids = {
        tid for tid, v in existing_val_by_tid.items() if v.get("quarantined") and str(tid).startswith("synth_")
    }
    validated_tasks = [t for t in tasks if str(t.get("id", "")) not in quarantined_ids]
    n_val_synth = sum(1 for t in validated_tasks if str(t.get("id", "")).startswith("synth_"))
    if val_tasks_path is not None:
        val_tasks_path.parent.mkdir(parents=True, exist_ok=True)
        # Safety floor: never write an empty synthetic pool
        final_out_tasks = validated_tasks if n_val_synth >= 20 else tasks
        val_tasks_path.write_text(
            json.dumps(final_out_tasks, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"[layer5_validator] Wrote {len(final_out_tasks)} base-validated RL tasks "
            f"(quarantined={len(quarantined_ids)} toxic synthetic tasks) -> {val_tasks_path}",
            flush=True,
        )
    if val_report_path is not None:
        val_report_path.parent.mkdir(parents=True, exist_ok=True)
        report_payload = {
            "base_model": args.base_model,
            "total_tasks": len(tasks),
            "quarantined_count": len(quarantined_ids),
            "quarantined_tasks": [
                existing_val_by_tid[tid] for tid in sorted(quarantined_ids)
            ],
            "all_pass_synth_ids": sorted(
                tid
                for tid, v in existing_val_by_tid.items()
                if v.get("is_synthetic") and float(v.get("base_pass_rate", 0.0)) >= 1.0
            ),
            "per_task": [
                existing_val_by_tid[str(t.get("id", ""))]
                for t in tasks
                if str(t.get("id", "")) in existing_val_by_tid
            ],
        }
        val_report_path.write_text(
            json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    summary = {
        "domain": args.domain,
        "base_model": args.base_model,
        "total_tasks": len(tasks),
        "tasks_covered": len(tasks_covered),
        "total_records": total_saved,
        "unguided_wins_saved": unguided_wins_saved,
        "hint_wins_saved": hint_wins_saved,
        "quarantined_count": len(quarantined_ids),
        "unsolved_tasks": unsolved_tasks,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    done_marker.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[onpolicy_sft] DONE! Summary: {json.dumps(summary)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["airline", "telecom"], default="airline")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--train-tasks", type=str, required=True)
    parser.add_argument("--holdout-ids", type=str, required=True)
    parser.add_argument("--output-jsonl", type=str, required=True)
    parser.add_argument("--validated-tasks-out", type=str, default=None)
    parser.add_argument("--validation-report-out", type=str, default=None)
    parser.add_argument("--user-sim-model", type=str, default="gemini-3.8-flash")
    parser.add_argument("--critic-model", type=str, default="gemini-4-neon")
    parser.add_argument("--wave-tasks", type=int, default=12)
    parser.add_argument("--unguided-trials", type=int, default=4)
    parser.add_argument("--hint-trials", type=int, default=6)
    parser.add_argument("--max-wins-easy", type=int, default=1)
    parser.add_argument("--max-wins-hard", type=int, default=3)
    parser.add_argument("--min-avg-think-chars", type=float, default=120.0)
    parser.add_argument("--max-empty-think-rate", type=float, default=0.55)
    parser.add_argument("--max-assistant-turns", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-think-tokens", type=int, default=1280)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-seq-len", type=int, default=24576)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--vllm-gpu-mem", type=float, default=0.88)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    asyncio.run(_collect_all(args))


if __name__ == "__main__":
    main()
