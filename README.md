# tau2-opd-continual

Continual learning for **τ²-bench Airline → Telecom** using **Frontier-Guided On-Policy Self-Distillation (OPSD) + GRPO** and **Frozen-Adapter Replay OPD**, engineered to run on a single **Google Colab Ultra 80GB GPU (A100/H100)**.

## Architecture Overview

- **Base & Student:** `Qwen/Qwen3-14B` (`bf16` + LoRA `r=32`, `alpha=64`), Thinking Mode ON with a per-turn `<think>` budget cap (`768` tokens).
- **Frontier Critic:** `gemini-4-neon` (via `google-genai`, fallback `gemini-4-hydrogen`) — called **only on failed rollouts** to diagnose the first error turn, violated policy rule, and corrective action.
- **Privileged Self-Teacher:** The exact same `Qwen3-14B` weights in memory (`0` extra VRAM), conditioned on `<privileged_guidance>` containing the frontier critique and expected actions, producing exact token-level reverse-KL advantages.
- **Training User Simulator:** `gemini-4-hydrogen` (async parallel API, `0` Colab VRAM, reliable Telecom user-side device tool calling). Official test evaluation uses `gemini-4-neon`.
- **Stage 1 → Stage 2 Continual Learning (No Forgetting):**
  1. **Stage 1 (Airline):** Train `student` LoRA with Hybrid OPSD + Dr.GRPO (`G=4`) on verified synthetic + train Airline tasks. Save & freeze as `airline_frozen`.
  2. **Stage 2 (Telecom + Replay):** Initialize `student` from `airline_frozen`, keep `airline_frozen` loaded on the same base weights (~150MB), and train each batch with **80% Telecom Hybrid OPSD+GRPO** + **20% Airline on-policy rollouts** anchored via unbiased Schulman `k3` reverse-KL to `airline_frozen` (`0` Airline API calls in Stage 2).

## Repository Layout

```text
tau2-opd-continual/
├── configs/
│   ├── stage1_airline.yaml
│   └── stage2_telecom_replay.yaml
├── notebooks/
│   └── colab_ultra_continual_opd.ipynb
├── scripts/
│   ├── run_data_gen.py
│   ├── train.py
│   └── evaluate.py
├── src/tau2_opd/
│   ├── config.py          # Typed YAML config dataclasses
│   ├── masking.py         # Strict assistant-only masking & privileged prompt alignment
│   ├── critic.py          # Async google-genai frontier critic (gemini-4-neon / hydrogen)
│   ├── losses.py          # Chunked logprobs, Hybrid OPSD+Dr.GRPO, Schulman k3 replay KL
│   ├── env_wrapper.py     # Async tau2-bench wrapper (Airline + dual-control Telecom)
│   ├── rollout_vllm.py    # Single-GPU vLLM sleep-mode + LoRA hot-swap + <think> capper
│   ├── trainer.py         # 4-phase single-GPU continual trainer + Drive auto-resume
│   ├── data_gen.py        # Holdout lock, Airline synthetic gen, Telecom compositional gen
│   └── eval_continual.py  # pass@1, pass^4, and Backward Transfer (BWT) evaluator
└── tests/
    └── test_core.py       # CPU-runnable unit tests (zero GPU required)
```

## Quick Start

### 1. Run Local CPU Verification (Before Using Colab GPUs)
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 2. Run on Google Colab Ultra (1× A100/H100 80GB)
Open `notebooks/colab_ultra_continual_opd.ipynb` in Colab:
1. Add `GEMINI_API_KEY` (and `HF_TOKEN` if needed) to Colab **Secrets**.
2. Mount Google Drive for automatic checkpoint persistence across 24h runs.
3. Run data generation (locks official `tau2-bench` test splits before generating any training task):
   ```bash
   python scripts/run_data_gen.py --output-dir /content/drive/MyDrive/tau2_opd/data
   ```
4. Run Stage 1 (Airline):
   ```bash
   python scripts/train.py --config configs/stage1_airline.yaml
   ```
5. Run Stage 2 (Telecom + Airline Frozen-Adapter OPD Replay):
   ```bash
   python scripts/train.py --config configs/stage2_telecom_replay.yaml
   ```
6. Run Official Continual Learning Evaluation (`pass@1`, `pass^4`, and Backward Transfer `BWT`):
   ```bash
   python scripts/evaluate.py \
     --base-model Qwen/Qwen3-14B \
     --stage1-adapter /content/drive/MyDrive/tau2_opd/checkpoints/stage1_airline/airline_frozen \
     --stage2-adapter /content/drive/MyDrive/tau2_opd/checkpoints/stage2_telecom/final_student \
     --trials 4
   ```
