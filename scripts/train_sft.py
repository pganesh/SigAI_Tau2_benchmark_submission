#!/usr/bin/env python3
"""Step 1: Cold-Start Verified SFT (Rank-64 LoRA) + Merge into clean BF16 weights.

Trains a Rank-64 text-only LoRA on execution-verified (`reward == 1.0`) pure-synthetic
trajectories, saves the compact adapter to Google Drive, and merges LoRA into a clean
local BF16 model directory so Step 2 Dr.GRPO anchors `kl_ref` to the post-SFT policy
(never the unaligned base model).

Auto-resume safe for Colab: if `output_dir/sft_complete.json` and `output_dir/sft_lora`
already exist on Drive, skips retraining and fast-merges into `merged_output_dir` (~15s).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tau2_opd.data_gen import assert_no_holdout_leakage
from tau2_opd.losses import (
    assert_no_vision_trainable_params,
    compute_chunked_token_logprobs,
    compute_weighted_sft_nll_loss,
    load_text_model_and_tokenizer,
)
from tau2_opd.masking import ChatTurn, MaskedTrajectory, build_sft_trajectory


def load_and_split_sft_records(
    sft_data_path: str | Path,
    holdout_ids_path: str | Path,
    domain: str = "airline",
    val_size: int = 24,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load verified reward==1.0 SFT records, assert zero holdout leakage, and split by task_id."""
    records: List[Dict[str, Any]] = []
    p = Path(sft_data_path)
    if not p.exists():
        raise FileNotFoundError(f"SFT trajectory file not found: {p}")

    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if float(rec.get("reward", 0.0)) <= 0.5:
            continue
        if not rec.get("turns"):
            continue
        records.append(rec)

    if not records:
        raise ValueError(f"No verified reward==1.0 trajectories found in {p}")

    # Strict holdout leakage guard on all SFT task IDs
    assert_no_holdout_leakage(
        [{"id": str(r.get("task_id", ""))} for r in records],
        holdout_ids_path,
        domain=domain,
    )

    # Group by task_id so validation evaluates generalization to unseen synthetic tasks
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        tid = str(rec.get("task_id", ""))
        by_task.setdefault(tid, []).append(rec)

    task_ids = sorted(by_task.keys())
    rng = random.Random(seed)
    rng.shuffle(task_ids)

    val_records: List[Dict[str, Any]] = []
    train_records: List[Dict[str, Any]] = []
    target_val = max(0, int(val_size))
    if target_val > 0 and len(task_ids) > 4:
        for tid in task_ids:
            if len(val_records) < target_val:
                val_records.extend(by_task[tid])
            else:
                train_records.extend(by_task[tid])
    else:
        for tid in task_ids:
            train_records.extend(by_task[tid])

    rng.shuffle(train_records)
    return train_records, val_records


def _record_to_chat_turns(rec: Dict[str, Any]) -> List[ChatTurn]:
    turns: List[ChatTurn] = []
    for t in rec.get("turns", []):
        turns.append(ChatTurn(role=str(t["role"]), content=str(t["content"])))
    return turns


def _save_merged_model_and_assets(
    peft_model: Any,
    tokenizer: Any,
    base_model_id: str,
    merged_dir: Path,
) -> None:
    """Merge LoRA weights into BF16 base model and save all HF/vLLM processor assets."""
    import torch

    merged_dir.mkdir(parents=True, exist_ok=True)
    print(f"[sft] Merging LoRA weights into clean BF16 model at: {merged_dir}", flush=True)
    t0 = time.time()
    merged = peft_model.merge_and_unload()
    merged.eval()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    # Preserve multimodal processor/preprocessor config if present (needed by vLLM for Qwen3.5!)
    try:
        from transformers import AutoProcessor  # type: ignore

        proc = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
        proc.save_pretrained(str(merged_dir))
    except Exception as exc:
        print(f"[sft] Note: AutoProcessor save skipped ({exc})", flush=True)

    del merged
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[sft] Merged model saved cleanly in {time.time() - t0:.1f}s.", flush=True)


def _eval_val_nll(
    model: Any,
    val_trajs: Sequence[MaskedTrajectory],
    chunk_size: int,
    device: Any,
) -> Tuple[float, float]:
    """Compute weighted val NLL and action-only (weight == 1.0) val NLL."""
    import torch

    if not val_trajs:
        return 0.0, 0.0

    model.eval()
    total_weighted = 0.0
    total_action = 0.0
    n_action = 0
    with torch.no_grad():
        for traj in val_trajs:
            ids = torch.tensor([traj.input_ids], dtype=torch.long, device=device)
            w_list = traj.token_weights if traj.token_weights is not None else [float(m) for m in traj.assistant_mask]
            w = torch.tensor(w_list, dtype=torch.float32, device=device)
            lps = compute_chunked_token_logprobs(
                model, ids, chunk_size=chunk_size, requires_grad=False, active_mask=w
            )
            loss = compute_weighted_sft_nll_loss(lps, w)
            total_weighted += float(loss.item())

            act_mask = (w >= 0.999).float()
            if float(act_mask.sum().item()) > 0.0:
                act_nll = -(lps * act_mask).sum() / act_mask.sum().clamp(min=1.0)
                total_action += float(act_nll.item())
                n_action += 1
    model.train()
    return total_weighted / len(val_trajs), total_action / max(1, n_action)


def run_sft(cfg: Dict[str, Any], force_retrain: bool = False) -> Path:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore

    base_model_id = str(cfg.get("base_model_id", "Qwen/Qwen3.5-9B"))
    dtype_name = str(cfg.get("dtype", "bfloat16"))
    dtype = getattr(torch, dtype_name)
    domain = str(cfg.get("domain", "airline"))
    max_seq_len = int(cfg.get("max_seq_len", 24576))
    lora_r = int(cfg.get("lora_r", 64))
    lora_alpha = int(cfg.get("lora_alpha", 128))
    lora_dropout = float(cfg.get("lora_dropout", 0.05))
    lora_targets = list(
        cfg.get(
            "lora_target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
    )
    think_weight = float(cfg.get("think_token_weight", 0.45))
    strip_headers = bool(cfg.get("strip_think_headers", True))
    epochs = int(cfg.get("epochs", 2))
    grad_accum = max(1, int(cfg.get("grad_accum_steps", 4)))
    val_size = int(cfg.get("val_size", 24))
    lr = float(cfg.get("lr", 1.5e-5))
    min_lr_ratio = float(cfg.get("min_lr_ratio", 0.10))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.08))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    chunk_size = int(cfg.get("chunk_size", 512))
    seed = int(cfg.get("seed", 42))

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    lora_dir = output_dir / "sft_lora"
    marker_path = output_dir / "sft_complete.json"
    metrics_path = output_dir / "sft_metrics.jsonl"
    merged_dir = Path(cfg["merged_output_dir"])

    # Fast-resume path: if SFT LoRA already completed on Drive, skip retraining & just ensure merged model exists!
    if (
        not force_retrain
        and marker_path.exists()
        and (lora_dir / "adapter_config.json").exists()
    ):
        if (merged_dir / "config.json").exists():
            print(
                f"[sft] Found completed SFT LoRA ({lora_dir}) and merged model ({merged_dir}); skipping Step 1.",
                flush=True,
            )
            return merged_dir
        print(
            f"[sft] Found completed SFT LoRA on Drive ({lora_dir})! Fast-merging into {merged_dir} (~15s)...",
            flush=True,
        )
        base, tokenizer = load_text_model_and_tokenizer(
            base_model_id, dtype=dtype, attn_implementation="sdpa", device_map={"": 0}
        )
        peft_model = PeftModel.from_pretrained(base, str(lora_dir), is_trainable=False)
        _save_merged_model_and_assets(peft_model, tokenizer, base_model_id, merged_dir)
        return merged_dir

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_recs, val_recs = load_and_split_sft_records(
        sft_data_path=cfg["sft_data_path"],
        holdout_ids_path=cfg["holdout_ids_path"],
        domain=domain,
        val_size=val_size,
        seed=seed,
    )
    print(
        f"[sft] Loaded {len(train_recs)} train + {len(val_recs)} val execution-verified trajectories "
        f"(think_weight={think_weight}, strip_headers={strip_headers})",
        flush=True,
    )

    base, tokenizer = load_text_model_and_tokenizer(
        base_model_id, dtype=dtype, attn_implementation="sdpa", device_map={"": 0}
    )
    base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=lora_targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    assert_no_vision_trainable_params(model)
    model.print_trainable_parameters()

    # Pre-tokenize once so epoch loops have zero CPU bottleneck
    t_tok0 = time.time()
    train_trajs: List[MaskedTrajectory] = []
    for rec in train_recs:
        tr = build_sft_trajectory(
            _record_to_chat_turns(rec),
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            think_token_weight=think_weight,
            strip_think_headers=strip_headers,
        )
        if tr is not None:
            train_trajs.append(tr)

    val_trajs: List[MaskedTrajectory] = []
    for rec in val_recs:
        tr = build_sft_trajectory(
            _record_to_chat_turns(rec),
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            think_token_weight=think_weight,
            strip_think_headers=strip_headers,
        )
        if tr is not None:
            val_trajs.append(tr)

    avg_len = sum(len(t.input_ids) for t in train_trajs) / max(1, len(train_trajs))
    max_len_seen = max((len(t.input_ids) for t in train_trajs), default=0)
    print(
        f"[sft] Tokenized {len(train_trajs)} train + {len(val_trajs)} val trajs in {time.time() - t_tok0:.1f}s "
        f"(avg_tokens={avg_len:.0f}, max_tokens={max_len_seen})",
        flush=True,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    try:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=lr,
            weight_decay=weight_decay,
            fused=torch.cuda.is_available(),
        )
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(
            trainable_params, lr=lr, weight_decay=weight_decay
        )

    total_opt_steps = max(1, math.ceil((len(train_trajs) * epochs) / grad_accum))
    warmup_steps = max(1, int(total_opt_steps * warmup_ratio))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = (step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cos_val

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Initial val NLL before SFT updates
    val_w0, val_a0 = _eval_val_nll(model, val_trajs, chunk_size=chunk_size, device=device)
    print(
        f"[sft] epoch=0 (pre-SFT) val_nll={val_w0:.4f} val_action_nll={val_a0:.4f}",
        flush=True,
    )
    with metrics_path.open("a", encoding="utf-8") as mf:
        mf.write(
            json.dumps(
                {"epoch": 0, "opt_step": 0, "val_nll": val_w0, "val_action_nll": val_a0}
            )
            + "\n"
        )

    model.train()
    opt_step = 0
    rng = random.Random(seed)
    t_train0 = time.time()

    for ep in range(1, epochs + 1):
        order = list(range(len(train_trajs)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        accum_loss = 0.0
        accum_act_nll = 0.0
        accum_thk_nll = 0.0
        n_act_batch = 0
        n_thk_batch = 0

        for idx_pos, traj_idx in enumerate(order, start=1):
            traj = train_trajs[traj_idx]
            ids = torch.tensor([traj.input_ids], dtype=torch.long, device=device)
            w_list = traj.token_weights if traj.token_weights is not None else [float(m) for m in traj.assistant_mask]
            w = torch.tensor(w_list, dtype=torch.float32, device=device)

            lps = compute_chunked_token_logprobs(
                model, ids, chunk_size=chunk_size, requires_grad=True, active_mask=w
            )
            loss = compute_weighted_sft_nll_loss(lps, w)

            # Determine exact micro-batch divisor for tail batches
            remaining_in_epoch = len(order) - idx_pos
            cur_group_size = (
                grad_accum
                if (accum_count + 1 + remaining_in_epoch) >= grad_accum
                else (accum_count + 1 + remaining_in_epoch)
            )
            (loss / max(1, cur_group_size)).backward()

            accum_loss += float(loss.detach().item())
            with torch.no_grad():
                act_m = (w >= 0.999).float()
                if float(act_m.sum().item()) > 0.0:
                    accum_act_nll += float((-(lps * act_m).sum() / act_m.sum()).item())
                    n_act_batch += 1
                thk_m = ((w > 0.0) & (w < 0.999)).float()
                if float(thk_m.sum().item()) > 0.0:
                    accum_thk_nll += float((-(lps * thk_m).sum() / thk_m.sum()).item())
                    n_thk_batch += 1

            accum_count += 1
            is_step_boundary = accum_count >= grad_accum or idx_pos == len(order)
            if is_step_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                step_loss = accum_loss / max(1, accum_count)
                step_act = accum_act_nll / max(1, n_act_batch)
                step_thk = accum_thk_nll / max(1, n_thk_batch)
                cur_lr = float(scheduler.get_last_lr()[0])

                if opt_step % 10 == 0 or opt_step == 1 or idx_pos == len(order):
                    elapsed = time.time() - t_train0
                    print(
                        f"[sft] ep={ep}/{epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={step_loss:.4f} action_nll={step_act:.4f} think_nll={step_thk:.4f} "
                        f"lr={cur_lr:.2e} ({elapsed:.0f}s)",
                        flush=True,
                    )
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(
                            json.dumps(
                                {
                                    "epoch": ep,
                                    "opt_step": opt_step,
                                    "train_loss": step_loss,
                                    "train_action_nll": step_act,
                                    "train_think_nll": step_thk,
                                    "lr": cur_lr,
                                }
                            )
                            + "\n"
                        )
                accum_count = 0
                accum_loss = 0.0
                accum_act_nll = 0.0
                accum_thk_nll = 0.0
                n_act_batch = 0
                n_thk_batch = 0

        val_w, val_a = _eval_val_nll(model, val_trajs, chunk_size=chunk_size, device=device)
        print(
            f"[sft] === End Epoch {ep}/{epochs}: val_nll={val_w:.4f} val_action_nll={val_a:.4f} ===",
            flush=True,
        )
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(
                json.dumps(
                    {
                        "epoch": ep,
                        "opt_step": opt_step,
                        "val_nll": val_w,
                        "val_action_nll": val_a,
                    }
                )
                + "\n"
            )

    # Save compact SFT LoRA to Drive first (crash-safe!)
    lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(lora_dir))
    marker_path.write_text(
        json.dumps(
            {
                "base_model_id": base_model_id,
                "epochs": epochs,
                "opt_steps": opt_step,
                "num_train_trajectories": len(train_trajs),
                "num_val_trajectories": len(val_trajs),
                "final_val_nll": val_w,
                "final_val_action_nll": val_a,
                "lora_dir": str(lora_dir),
                "merged_output_dir": str(merged_dir),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[sft] Saved SFT LoRA adapter to: {lora_dir}", flush=True)

    # Merge LoRA into clean BF16 weights so Step 2 GRPO anchors kl_ref to the post-SFT policy!
    _save_merged_model_and_assets(model, tokenizer, base_model_id, merged_dir)
    return merged_dir


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True, help="Path to SFT YAML config.")
    parser.add_argument("--force-retrain", action="store_true", help="Ignore completed Drive SFT marker.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_sft(cfg, force_retrain=args.force_retrain)


if __name__ == "__main__":
    main()
