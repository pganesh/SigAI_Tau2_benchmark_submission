#!/usr/bin/env python3
"""Run Stage 1 (Airline) or Stage 2 (Telecom + Frozen-Adapter Airline Replay)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tau2_opd.config import load_config
from tau2_opd.data_gen import ensure_tau2_data_dir
from tau2_opd.trainer import SingleGPUContinualTrainer


def main() -> None:
    ensure_tau2_data_dir()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config (e.g., configs/stage1_airline.yaml).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"Starting stage '{cfg.stage_name}' (domain={cfg.domain}, replay={cfg.replay.enabled})")
    trainer = SingleGPUContinualTrainer(cfg)
    final_path = trainer.train()
    print(f"Done. Final adapter saved at: {final_path}")


if __name__ == "__main__":
    main()
