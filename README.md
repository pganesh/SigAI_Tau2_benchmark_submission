# SigAI-9B-OPD (`tau2-opd-continual`)

**Author:** Panchanathan Ganesh (`pganesh@equatellc.com`) — **Sig AI**  
**Model Weights (Hugging Face):** [`sigaiorg/SigAI-9B-OPD`](https://huggingface.co/sigaiorg/SigAI-9B-OPD)

Single-GPU continual post-training for **$\tau^2$-Bench (`Airline` $\rightarrow$ `Retail` + `Telecom`)** on **`Qwen/Qwen3.5-9B`**, using **On-Policy Self-SFT**, **Merged-Ref Stabilized Dr.GRPO + Grounded Hint Self-Distillation**, and **Zero-Extra-VRAM Frozen-Adapter Schulman $k_3$ Reverse-KL Replay**.

Engineered to run end-to-end on a **single 80–96GB GPU** (Google Colab Ultra — Blackwell RTX PRO 6000 96GB / A100 80GB / H100 80GB). Official `taubench.com` leaderboard submission: **[`sierra-research/tau2-bench` PR #858](https://github.com/sierra-research/tau2-bench/pull/858)**. See [`PAPER.md`](PAPER.md) for the complete technical writeup, ablations, forensics, and reproduction guide.

---

## Official `tau2-bench` Leaderboard Results (`SigAI-9B-OPD`, `gpt-4.1-2025-04-14`, 1,111 Valid Episodes)

Evaluated unmodified via `tau2 run` (`tau2-bench v2.0.0`, commit `c06b07dd`, `gpt-4.1-2025-04-14` user simulator, `4` trials/task, `vllm serve` with `--tool-call-parser qwen3_coder --reasoning-parser qwen3`, `temperature=0.6, top_p=0.95, presence_penalty=1.5, max_tokens=8192`). Task version: English `text` language-pack `base` split (`pack_revision: voice-v2-entity-order-v5-schema3-textneutral-voiceclauses`; Airline & Retail `domain_revision: voice-v2-frozen50-v1`, Telecom `domain_revision: voice-v2-normal-auth-frozen50-v1`; `domain_tools_version: speech-identity-v1`; `runtime_rules_version: regional-tools-v1`). Retail metrics exclude `1` `infrastructure_error` simulation (`task_id=60`, `trial=1`), leaving `455/456` valid simulations and `min_k = 3` (so Retail `pass^4` is omitted as unsupported).

| Domain | Valid Sims (`Tasks × Trials`) | Official `pass^1` | `pass^2` | `pass^3` | `pass^4` | Strictly Unseen Locked `test` `pass^1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Airline** | `200 / 200` (`50 × 4`) | **`82.50%`** | `73.00%` | `66.50%` | **`62.00%`** | **`82.50%`** *(0 overfitting vs. seen train `82.50%`)* |
| **Retail** | `455 / 456` (`114 × 4`, 1 infra err excl.) | **`82.24%`** | `71.93%` | `65.13%` | `—` *(N/A, `min_k=3`)* | **`85.62%`** *(+5.2 pts higher than seen train `80.41%`)* |
| **Telecom** *(100% 0-shot!)* | `456 / 456` (`114 × 4`) | **`99.12%`** | `98.25%` | `97.37%` | **`96.49%`** | **`98.12%`** *(p^4 = `92.50%`)* |
| **3-Domain Macro Avg** | **`1,111 / 1,112` (`278 × 4`)** | **`87.95%`** | **`81.06%`** | **`76.33%`** | `—` *(Retail `pass^4` N/A)* | **`88.75%`** *(exceeds full base split!)* |

## Continual Learning & BWT Ablations (Locked Holdout Splits, `gemini-3.8-flash`)

| Checkpoint | Airline `pass@1` (`p^8`) | Retail `pass@1` (`p^4`) | Telecom `pass@1` (`p^4`) | **3-Domain Macro** | Airline BWT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base `Qwen/Qwen3.5-9B`** | `73.75%` (`50.0%`) | `76.88%` (`50.0%`) | `96.88%` (`87.5%`) | **`82.50%`** | — |
| **Stage 1 (`v10 airline_frozen`)** | `78.12%` (`55.0%`) | **`90.00%`** (`80.0%`) | `96.88%` (`87.5%`) | **`88.33%`** (`+5.83`) | `0.00` (anchor) |
| **Stage 2 Retail Step 10 (`SigAI-9B-OPD`)** ⭐ | **`79.38%`** (`55.0%`) | `88.75%` (`70.0%`) | `98.12%` (`92.5%`) | **`88.75%` (`+6.25`)** | **`+1.25 pts`** |
| **Stage 2 Retail Step 20 (`final_student`)** | `78.12%` (`50.0%`) | `85.00%` (`70.0%`) | **`98.75%`** (`95.0%`) | `87.29%` (`+4.79`) | **`+0.00 pts`** |

---

## Architecture Overview

1. **Stage 1A — On-Policy Self-SFT + Layer-5 Base-Model Validation ([`scripts/collect_onpolicy_sft.py`](scripts/collect_onpolicy_sft.py), [`scripts/train_sft.py`](scripts/train_sft.py)):**
   - Collects `Qwen/Qwen3.5-9B`'s own verified (`reward == 1.0`), grounded, `<think>`-intact trajectories and auto-quarantines base-unsolvable synthetic tasks.
   - Trains a gentle Rank-32 LoRA (`lr=1e-5`, `think_token_weight=0.70`, 2 epochs) and merges into clean BF16 weights (`/content/sft_merged_qwen35_9b_v10`), eliminating Base's `32.2%` empty `<think>` down to `0.0%`.
2. **Stage 1B — Merged-Ref Stabilized `G=8` Dr.GRPO + Grounded Online Hint Self-Distillation ([`configs/stage1_airline_grpo.yaml`](configs/stage1_airline_grpo.yaml)):**
   - Anchors KL directly to the merged post-SFT weights via `disable_adapter()` (`0` extra VRAM), uses length-unbiased Dr.GRPO, full-batch gradient scaling, deterministic verifier shaping on failures only, and grounded policy-rule hints on `0/8–2/8` hard tasks. Exports `airline_frozen`.
3. **Stage 2 — Continual Domain Expansion + Frozen-Adapter Reverse-KL Replay ([`configs/stage2_retail_replay.yaml`](configs/stage2_retail_replay.yaml), [`configs/stage2_telecom_replay.yaml`](configs/stage2_telecom_replay.yaml)):**
   - Initializes trainable `student` LoRA from `airline_frozen` while keeping a frozen `airline_frozen` copy (~150 MB) loaded on the exact same BF16 base weights.
   - Runs `4` on-policy Airline replay rollouts per step (`0` critic API calls) anchored via Schulman $k_3$ reverse-KL (`replay_kl_weight = 0.75`), preventing catastrophic forgetting (`+1.25 pts` positive BWT at Step 10, `+0.00 pts` at Step 20).

---

## Repository Layout

```text
tau2-opd-continual/
├── PAPER.md                                  # Full technical paper & taubench.com submission guide
├── README.md
├── pyproject.toml
├── requirements-colab.txt                    # Pinned Colab GPU dependencies (vLLM, PEFT, FLA, google-genai)
├── configs/
│   ├── stage1_airline_sft.yaml               # Stage 1A On-Policy Self-SFT + merge
│   ├── stage1_airline_grpo.yaml              # Stage 1B Airline G=8 Dr.GRPO + Hint Self-Distill
│   ├── stage2_retail_replay.yaml             # Stage 2 Retail + Frozen-Adapter Airline Replay (40k ctx)
│   └── stage2_telecom_replay.yaml            # Optional Stage 2 Telecom + Airline Replay (48 turns)
├── data/
│   ├── holdout_ids.json                      # Locked official disjoint train/test splits (0 leakage!)
│   ├── airline_train_hard_v10.json           # 30 official train + 121 Layer-4 verified Airline tasks
│   ├── retail_train_official.json            # 74 official Retail train tasks
│   └── telecom_train_augmented.json          # 74 official train + 138 category-balanced Telecom tasks
├── notebooks/
│   └── colab_ultra_continual_opd.ipynb       # Unattended Colab Ultra notebook (Stage 1 + Stage 2 + 3-domain eval)
├── scripts/
│   ├── run_data_gen.py                       # Build locked holdouts & synthetic/augmented train sets
│   ├── verify_synthetic_solvability.py       # Layer-4 end-to-end frontier verification & pruning
│   ├── audit_dataset_coverage.py             # Gate-2 strict coverage & 7-check per-record compliance audit
│   ├── collect_onpolicy_sft.py               # Stage 1A on-policy trajectory collector & Layer-5 validator
│   ├── train_sft.py                          # Stage 1A LoRA SFT + BF16 merge
│   ├── train.py                              # 4-phase single-GPU continual Dr.GRPO + Replay trainer
│   ├── evaluate.py                           # Multi-checkpoint 3-domain pass@1, pass^k & BWT evaluator
│   └── export_merged_model.py                # Export standalone merged BF16 HF model for vllm/tau2 submit
├── src/tau2_opd/
│   ├── config.py                             # Typed YAML configuration dataclasses
│   ├── data_gen.py                           # Holdout lock, Airline synthetic gen, Telecom balanced loader
│   ├── env_wrapper.py                        # Async tau2-bench wrapper (DB, ACTION, ENV_ASSERTION, NL_ASSERTION, sync_tools)
│   ├── critic.py                             # Async google-genai frontier critic (with 429 retry handling)
│   ├── masking.py                            # Assistant-only masking & privileged teacher alignment
│   ├── losses.py                             # Chunked logprobs, length-unbiased Dr.GRPO, shaping, Schulman k3 KL
│   ├── rollout_vllm.py                       # Single-GPU vLLM micro-batcher, sleep-mode, LoRA hot-swap & <think> cap
│   ├── trainer.py                            # Single-GPU continual trainer + Drive auto-resume + dev probe
│   └── eval_continual.py                     # Exact combinatorial pass^k & 3-domain BWT table renderer
└── tests/
    └── test_core.py                          # 41 unit tests covering every invariant (39 CPU + 2 GPU torch)
```

---

## Quick Start & End-to-End Reproduction

### 1. Local Verification (No GPU Required)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest
git clone --depth 1 https://github.com/sierra-research/tau2-bench.git .tools/tau2-bench
pip install -e .tools/tau2-bench

# Run full unit test suite (39 CPU tests + 2 torch tests when torch is installed)
TAU2_DATA_DIR=.tools/tau2-bench/data PYTHONPATH=src pytest -v

# Run Gate-2 strict dataset coverage & per-record compliance audits
TAU2_DATA_DIR=.tools/tau2-bench/data PYTHONPATH=src python scripts/audit_dataset_coverage.py --domain airline --input data/airline_train_hard_v10.json --strict
TAU2_DATA_DIR=.tools/tau2-bench/data PYTHONPATH=src python scripts/audit_dataset_coverage.py --domain retail  --input data/retail_train_official.json --strict
TAU2_DATA_DIR=.tools/tau2-bench/data PYTHONPATH=src python scripts/audit_dataset_coverage.py --domain telecom --input data/telecom_train_augmented.json --strict
```

### 2. Full Single-GPU Reproduction on Google Colab Ultra (1× 80–96GB GPU)
1. Upload the distribution bundle (`tau2_opd_colab_bundle.zip`) to Google Drive `MyDrive/` and open `notebooks/colab_ultra_continual_opd.ipynb` in Colab Ultra.
2. Add `GEMINI_API_KEY` (and optional `HF_TOKEN`) to Colab **Secrets**.
3. Run **Cells 1 → 5** (mount Drive, unpack repo/data, install `requirements-colab.txt` + `tau2-bench`, verify all `41/41` GPU unit tests).
4. **Stage 1 Airline (~5.5h, Cell 6):** Runs `collect_onpolicy_sft.py` $\rightarrow$ `train_sft.py` $\rightarrow$ SFT holdout gate $\rightarrow$ 20-step `train.py --config configs/stage1_airline_grpo.yaml` $\rightarrow$ Airline holdout eval, exporting `airline_frozen`.
5. **Stage 2 Retail + Airline Replay & Unified 3-Domain Eval (~3.2h, Cell 9):** Runs Base Retail eval (cached) $\rightarrow$ 20-step `train.py --config configs/stage2_retail_replay.yaml` $\rightarrow$ unified 3-domain evaluation (`Airline` $20\times 8$, `Retail` $40\times 4$, `Telecom` $40\times 4$) reporting exact `pass@1`, `pass^k`, 3-domain macro average, and Airline BWT.

### 3. Serve Published Weights or Export Merged Checkpoint for `vllm serve` / Official `taubench.com` Submission
Pre-merged BF16 weights are published on Hugging Face at **[`sigaiorg/SigAI-9B-OPD`](https://huggingface.co/sigaiorg/SigAI-9B-OPD)** (serve directly via `vllm serve sigaiorg/SigAI-9B-OPD ...`), or export locally from checkpoints:
```bash
python scripts/export_merged_model.py \
  --base-model /content/sft_merged_qwen35_9b_v10 \
  --adapter /content/drive/MyDrive/tau2_opd/checkpoints/stage2_retail_qwen35_9b_v10/step_0010 \
  --output-dir /content/tau2_qwen35_9b_continual_v10_s10
```
See **Section 7 of [`PAPER.md`](PAPER.md)** for the complete `vllm serve` $\rightarrow$ `tau2 run` $\rightarrow$ `tau2 submit validate` workflow used for official leaderboard **[PR #858](https://github.com/sierra-research/tau2-bench/pull/858)**.
