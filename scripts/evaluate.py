#!/usr/bin/env python3
"""Evaluate Base, Stage 1 (Airline), and Stage 2 (Telecom + Replay) on official test splits."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tau2_opd.config import ModelConfig, RolloutConfig, UserSimConfig
from tau2_opd.critic import preflight_gemini_check
from tau2_opd.data_gen import ensure_tau2_data_dir
from tau2_opd.eval_continual import (
    DomainMetrics,
    evaluate_checkpoint_on_domain,
    render_continual_eval_table,
)
from tau2_opd.rollout_vllm import VLLMRolloutManager


async def run_all(args: argparse.Namespace) -> None:
    ensure_tau2_data_dir()
    preflight_gemini_check([args.eval_user_sim])
    model_cfg = ModelConfig(
        base_model_id=args.base_model,
        max_seq_len=args.max_seq_len,
        max_think_tokens_per_turn=args.max_think_tokens,
    )
    rollout_cfg = RolloutConfig(
        temperature=0.2,
        top_p=0.95,
        max_new_tokens_per_turn=max(1408, args.max_think_tokens + 768),
        vllm_gpu_memory_utilization=0.88,
        max_batch_size=64,
    )
    user_sim_cfg = UserSimConfig(
        train_model=args.eval_user_sim,
        eval_model=args.eval_user_sim,
        max_turns=args.max_turns,
    )

    vllm_mgr = VLLMRolloutManager(model_cfg, rollout_cfg)
    vllm_mgr.start()

    base_label = args.base_label or f"Base {Path(args.base_model).name}"
    checkpoints: Dict[str, Optional[str]] = {}
    if not args.skip_base:
        checkpoints[base_label] = None
    if args.stage1_adapter:
        checkpoints["Stage 1 (Airline)"] = args.stage1_adapter
    for spec in args.extra_adapter or []:
        if "=" in spec:
            lbl, path = spec.split("=", 1)
            if lbl.strip() and path.strip():
                checkpoints[lbl.strip()] = path.strip()
        elif spec.strip():
            checkpoints[Path(spec).name] = spec.strip()
    if args.stage2_adapter:
        checkpoints["Stage 2 (Telecom + Replay)"] = args.stage2_adapter

    transcripts_path: Optional[Path] = None
    if args.save_transcripts:
        transcripts_path = Path(args.save_transcripts)
    elif args.output_json:
        out_p = Path(args.output_json)
        transcripts_path = out_p.with_name(f"{out_p.stem}_transcripts.jsonl")
    if transcripts_path is not None and transcripts_path.exists():
        transcripts_path.unlink()

    domain_trials: Dict[str, int] = {}
    for spec in args.domain_trials or []:
        if "=" in spec:
            d, v = spec.split("=", 1)
            if d.strip() and v.strip():
                domain_trials[d.strip()] = int(v.strip())
    domain_max_turns: Dict[str, int] = {}
    for spec in args.domain_max_turns or []:
        if "=" in spec:
            d, v = spec.split("=", 1)
            if d.strip() and v.strip():
                domain_max_turns[d.strip()] = int(v.strip())

    domains = [d.strip() for d in args.domains if d.strip()]
    split_desc = "ALL official tasks" if args.eval_all_official else "official holdout"
    results: Dict[str, Dict[str, DomainMetrics]] = {}
    for name, adapter_path in checkpoints.items():
        results[name] = {}
        for domain in domains:
            dom_trials = domain_trials.get(domain, args.trials)
            dom_turns = domain_max_turns.get(domain, args.max_turns)
            dom_user_sim_cfg = UserSimConfig(
                train_model=args.eval_user_sim,
                eval_model=args.eval_user_sim,
                max_turns=dom_turns,
            )
            print(
                f"Evaluating [{name}] on {domain} {split_desc} "
                f"(trials={dom_trials}, max_turns={dom_turns}, user_sim={args.eval_user_sim})...",
                flush=True,
            )
            metrics = await evaluate_checkpoint_on_domain(
                vllm_mgr=vllm_mgr,
                adapter_path=adapter_path,
                domain=domain,
                holdout_ids_path=args.holdout_ids,
                user_sim_cfg=dom_user_sim_cfg,
                trials=dom_trials,
                chunk_tasks=8 if domain == "telecom" else (12 if dom_trials <= 4 else 8),
                eval_mode=False,
                label=name,
                transcripts_path=transcripts_path,
                eval_all_official=bool(args.eval_all_official),
            )
            results[name][domain] = metrics
            if args.output_json:
                serializable = {
                    ckpt: {dom: vars(m) for dom, m in dmap.items()}
                    for ckpt, dmap in results.items()
                }
                Path(args.output_json).write_text(
                    json.dumps(serializable, indent=2), encoding="utf-8"
                )

    table = render_continual_eval_table(results)
    print("\n" + table + "\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument(
        "--base-label",
        type=str,
        default=None,
        help="Optional label for the adapter-free base model (defaults to 'Base <model_name>').",
    )
    parser.add_argument(
        "--skip-base",
        action="store_true",
        help="Skip evaluating the adapter-free base model (useful when SFT-Only was already evaluated in a prior gate step).",
    )
    parser.add_argument("--stage1-adapter", type=str, default=None)
    parser.add_argument(
        "--extra-adapter",
        action="append",
        default=[],
        help="Additional checkpoint(s) as LABEL=PATH (repeatable, e.g. 'Stage 1 Final=/path/to/final_student').",
    )
    parser.add_argument("--stage2-adapter", type=str, default=None)
    parser.add_argument(
        "--holdout-ids",
        type=str,
        default="/content/drive/MyDrive/tau2_opd/data/holdout_ids.json",
    )
    parser.add_argument(
        "--eval-all-official",
        action="store_true",
        help="Evaluate ALL official tasks in each domain (e.g. all 50 Airline tasks) instead of only the 20-task holdout split.",
    )
    parser.add_argument("--eval-user-sim", type=str, default="gemini-3.8-flash")
    parser.add_argument("--domains", nargs="+", default=["airline", "telecom"])
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument(
        "--domain-trials",
        nargs="*",
        default=[],
        help="Optional per-domain trial overrides as DOMAIN=N (e.g. airline=8 telecom=4).",
    )
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument(
        "--domain-max-turns",
        nargs="*",
        default=[],
        help="Optional per-domain max_turns overrides as DOMAIN=N (e.g. airline=24 telecom=32).",
    )
    parser.add_argument("--max-seq-len", type=int, default=24576)
    parser.add_argument("--max-think-tokens", type=int, default=1280)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument(
        "--save-transcripts",
        type=str,
        default=None,
        help="Optional JSONL path for full per-episode conversations (defaults next to --output-json).",
    )
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
