#!/usr/bin/env python3
"""Merge a trained PEFT LoRA checkpoint into a standalone BF16 HuggingFace model directory.

Useful for exporting the final continual checkpoint (e.g., `sft_merged_qwen35_9b_v10` +
`stage2_retail_qwen35_9b_v10/step_0010`) for `vllm serve` and official `tau2 run`
leaderboard evaluation/submission.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tau2_opd.losses import load_text_model_and_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="Base HF model ID or local merged Stage 1A Self-SFT directory.",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        required=True,
        help="Path to trained PEFT LoRA checkpoint directory (e.g., step_0010 or airline_frozen).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Destination directory for standalone merged BF16 HuggingFace weights.",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    args = parser.parse_args()

    import torch
    from peft import PeftModel  # type: ignore

    t0 = time.time()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dtype = getattr(torch, args.dtype)

    print(f"[export] Loading base model: {args.base_model}", flush=True)
    base, tokenizer = load_text_model_and_tokenizer(
        args.base_model,
        dtype=dtype,
        device_map="auto",
    )
    print(f"[export] Merging LoRA adapter: {args.adapter}", flush=True)
    peft_model = PeftModel.from_pretrained(base, args.adapter)
    merged = peft_model.merge_and_unload()

    print(f"[export] Saving merged standalone model -> {out}", flush=True)
    merged.save_pretrained(str(out), safe_serialization=True)
    tokenizer.save_pretrained(str(out))
    print(f"[export] Done in {time.time() - t0:.1f}s! Serve with `vllm serve {out}`.", flush=True)


if __name__ == "__main__":
    main()
