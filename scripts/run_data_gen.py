#!/usr/bin/env python3
"""Lock official tau2-bench test splits and build augmented Airline + Telecom train sets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tau2_opd.data_gen import (
    ensure_tau2_data_dir,
    generate_telecom_training_tasks,
    generate_verified_airline_tasks,
    lock_holdout_splits,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/content/drive/MyDrive/tau2_opd/data",
        help="Directory to store holdout_ids.json and augmented training sets.",
    )
    parser.add_argument(
        "--airline-synthetic",
        type=int,
        default=150,
        help="Number of verified synthetic Airline tasks to generate (0 = official train only).",
    )
    parser.add_argument(
        "--telecom-extra",
        type=int,
        default=300,
        help="Number of extra disjoint Telecom tasks sampled from official 'full' split.",
    )
    parser.add_argument(
        "--generator-model",
        type=str,
        default="gemini-3.8-flash",
        help="Gemini model used to phrase user scenarios for DB-verified Airline seeds.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Parallel worker threads for Airline synthetic task generation.",
    )
    parser.add_argument(
        "--thinking-level",
        type=str,
        default="low",
        help="Gemini thinking level for Airline synthesis (minimal/low/medium/high).",
    )
    parser.add_argument(
        "--overwrite-airline-synthetic",
        action="store_true",
        help="Rebuild synthetic Airline tasks from scratch instead of resuming existing ones.",
    )
    parser.add_argument(
        "--airline-slot-types",
        type=str,
        default="",
        help="Optional comma-separated Airline slot_type list to target exclusively when appending synthetic tasks.",
    )
    parser.add_argument(
        "--pure-synthetic",
        action="store_true",
        help="Generate 100% synthetic Airline tasks excluding ALL 50 official tasks/users/reservations.",
    )
    parser.add_argument(
        "--hard-schedule",
        action="store_true",
        help="Use AIRLINE_HARD_HIGH_VARIANCE_SLOTS weighted heavily toward top failure modes & policy edge cases.",
    )
    parser.add_argument(
        "--frontier-hard-schedule",
        action="store_true",
        help="Use AIRLINE_FRONTIER_HARD_SLOTS calibrated for strong reasoning models like Qwen3.5-9B.",
    )
    parser.add_argument(
        "--output-filename",
        type=str,
        default="airline_synth_only_train.json",
        help="Output filename inside --output-dir for Airline tasks.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic Airline candidate sampling.",
    )
    parser.add_argument(
        "--skip-airline-synthetic",
        action="store_true",
        help="Lock holdouts and build Telecom split + official Airline train without Gemini API calls.",
    )
    parser.add_argument(
        "--skip-telecom",
        action="store_true",
        help="Skip rebuilding telecom_train_augmented.json.",
    )
    args = parser.parse_args()

    data_dir = ensure_tau2_data_dir()
    print(f"[0/3] Using TAU2_DATA_DIR={data_dir}")

    print(f"[1/3] Locking official tau2-bench test splits into {args.output_dir}...")
    holdout = lock_holdout_splits(args.output_dir)
    for dom, meta in holdout.items():
        extra = ""
        if "test_reservation_ids" in meta:
            extra = (
                f" locked_reservations={len(meta['test_reservation_ids'])}"
                f" locked_users={len(meta['test_user_ids'])}"
            )
        elif "test_fault_combos" in meta:
            extra = f" locked_fault_combos={len(meta['test_fault_combos'])}"
        print(
            f"  - {dom}: total={meta['total_official_tasks']} "
            f"train={len(meta['train_task_ids'])} test_holdout={len(meta['test_task_ids'])}{extra}"
        )

    num_synth = 0 if args.skip_airline_synthetic else args.airline_synthetic
    print(
        f"[2/3] Building Airline training split (+{num_synth} DB-verified official-dist synthetic "
        f"with {args.generator_model}, concurrency={args.concurrency}, "
        f"thinking={args.thinking_level}, overwrite={args.overwrite_airline_synthetic})..."
    )
    slot_filter = [
        s.strip() for s in args.airline_slot_types.split(",") if s.strip()
    ] or None
    airline_path = generate_verified_airline_tasks(
        output_dir=args.output_dir,
        num_synthetic=num_synth,
        generator_model=args.generator_model,
        seed=args.seed,
        concurrency=args.concurrency,
        thinking_level=args.thinking_level,
        overwrite=args.overwrite_airline_synthetic,
        slot_types=slot_filter,
        pure_synthetic=args.pure_synthetic,
        exclude_all_official=args.pure_synthetic,
        output_filename=args.output_filename,
        use_hard_schedule=args.hard_schedule,
        use_frontier_hard_schedule=args.frontier_hard_schedule,
    )
    print(f"  -> Wrote {airline_path}")

    if not args.skip_telecom:
        print(f"[3/3] Building Telecom training split (+{args.telecom_extra} disjoint official tasks)...")
        telecom_path = generate_telecom_training_tasks(
            output_dir=args.output_dir,
            num_extra_generated=args.telecom_extra,
        )
        print(f"  -> Wrote {telecom_path}")


if __name__ == "__main__":
    main()
