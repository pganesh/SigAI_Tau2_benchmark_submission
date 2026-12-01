# Project Evolution & Experiment History — `tau2-opd-continual`

This document traces the end-to-end engineering and experimental progression of `tau2-opd-continual` — from our initial `Qwen3-14B` white-box OPSD prototype (`v1`) through five Stage 1 Airline RL iterations (`v1`–`v5`), transcript forensics, and our current **`v6` `Qwen/Qwen3.5-9B` Pure-Synthetic Cold-Start SFT → Merged-Ref Shaped `G=8` Dr.GRPO** architecture (`tag: v6-qwen35-9b-sft-grpo`).

---

## 1. Executive Summary & Benchmark Progression

All Airline evaluations below use the **exact same 20 official τ²-bench Airline holdout tasks** (`data/holdout_ids.json`) with `gemini-3.8-flash` as the evaluation user simulator (`v1`–`v3` ran `4` trials/task = `80` episodes; `v4`–`v6` upgraded to `8` trials/task = `160` episodes for lower variance).

| Version / Git Tag | Model & Training Regime | Think Cap | Holdout `pass@1` | Holdout `pass^k` | `kl_ref` | Outcome / Key Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Base `Qwen3-14B` (v2 eval)** | Untrained baseline (`4` trials) | `512` | `32.50%` (`26/80`) | `10.0%` (`pass^4`) | `0.000` | Heavily choked by `512`-token `<think>` cap |
| **Stage 1 `v2`** | `Qwen3-14B` Hint-Distill + Dr.GRPO (`G=4`) | `512` | `37.50%` (`30/80`) | `5.0%` (`pass^4`) | `~0.015` | `+5.0 pts` noisy gain; `pass^4` regressed from think truncations & unstratified dev |
| **Base `Qwen3-14B` (v3 eval)** | Untrained baseline (`4` trials) | `1280` | `42.50%` (`34/80`) | `15.0%` (`pass^4`) | `0.000` | Unchoking think budget alone added `+10.0 pts` |
| **Stage 1 `v3` (`v3-airline-baseline`)** | `Qwen3-14B` Hint-Distill + Dr.GRPO (`25` steps, `kl_w=0.04`) | `1280` | `46.25%`–`48.75%` (`74/160` combined) | `15.0%`–`20.0%` (`pass^4`) | `0.021` | Harness spotless (all 3 gates passed), but `kl_ref_weight=0.04` pinned weights near Base |
| **Base `Qwen3-14B` (pooled v4+v5)** | Untrained baseline (`320` eps across v4 `39.38%` + v5 `43.75%`) | `1280` | **`41.56%`** (`133/320`) | **`10.0%`** (`pass^8`) | `0.000` | Tightest estimate of true `Qwen3-14B` Base (`±2.2 pt` eval noise) |
| **Stage 1 `v4` `best/` (`v4-airline-warmstart`)** | Warm-start from `v3`, Step 5 (`30` cum. steps, `kl_w=0.01`, `ppo_epochs=3`) | `1280` | **`51.88%`** (`83/160`) | **`15.0%`** (`pass^8`) | **`0.050`** | **Best `Qwen3-14B` checkpoint** (`+12.5 pts` vs v4 Base / `+10.3 pts` vs pooled Base); identified `kl_ref ≈ 0.05` sweet spot |
| **Stage 1 `v4` `final_student`** | Same run at Step 50 (`75` cum. steps) | `1280` | `43.75%` (`70/160`) | `0.0%` (`pass^8`) | `0.201` | Over-drifted past `kl_ref > 0.08` from unclipped SFT × 3 PPO epochs |
| **Stage 1 `v5` `best/` (`v5-airline-60plus`)** | Warm-start from `v4`, Step 20 (epoch-0 SFT, adaptive KL, refusal floor) | `1280` | `46.25%` (`74/160`) | `0.0%` (`pass^8`) | `0.039` | Training completely stabilized, **but stalled below `v4`** due to Base-anchored KL tether & on-policy exploration ceiling |
| **Stage 1 `v5` `final_student`** | Same run at Step 35 | `1280` | `48.13%` (`77/160`) | `5.0%` (`pass^8`) | `0.048` | Better than v5 `best/`, still below `v4 best/` |
| **Base `Qwen/Qwen3.5-9B` (Untrained)** | **Zero-shot baseline** (`8` trials = `160` eps, ~18 GB BF16) | `1280` | **`73.75%`** (`118/160`) | **`50.0%`** (`pass^8`, `10/20`) | `0.000` | **`+32.2 pts` `pass@1` & `5× pass^8` over Base `Qwen3-14B`** (and `+21.9 pts` over best trained 14B) while 36% smaller |
| **Stage 1 `v6` (`v6-qwen35-9b-sft-grpo`)** | `Qwen3.5-9B` **Step 1 Cold-Start SFT (`542` verified Neon trajs) + Merge → Step 2 Shaped `G=8` Dr.GRPO (`280` pure-synth tasks)** | `1280` | *Ready to run* | *Ready to run* | Anchored to **post-SFT** | Eliminates Base KL pull, exploration ceiling, and official-task overlap (`0/50` official overlap) |

---

## 2. Where We Started (`v1`): Architecture & Original Thesis

We set out to build a single-GPU (Google Colab Ultra — 1× A100 80GB / H100 80GB / G4 96GB) continual-learning post-training system for **τ²-bench (Stage 1 Airline → Stage 2 Telecom with zero catastrophic forgetting)**:

1. **Single-GPU 4-Phase Harness (`vLLM` + `PyTorch`):**
   - **Phase A:** `vLLM` awake with dynamic async micro-batching (`max_batch_size=32`), prefix caching, and two-stage `<think>` capping (`vllm.sleep(level=1)` frees VRAM between phases).
   - **Phase B:** Async `gemini-4-neon` frontier critic called *only* on failed rollouts.
   - **Phase C/D:** `PyTorch` BF16 + `PEFT` LoRA with 512-token chunked `lm_head` logprobs (avoiding ~7.5 GB `[T, V]` fp32 logit materialization) and strict assistant-only loss masking (`src/tau2_opd/masking.py`, excluding system, user, tool, header, and Telecom dual-control `user_tool_result` tokens).
2. **Stage 2 Anti-Forgetting Design (Preserved for Stage 2):**
   - After Stage 1 (Airline), export and freeze `airline_frozen` LoRA (~150 MB). During Stage 2 (Telecom), load `airline_frozen` onto the exact same base weights and anchor 20% Airline replay rollouts via unbiased Schulman `k3` reverse-KL (`compute_replay_reverse_kl_loss`).
3. **Strict Zero-Leakage Locking (`data/holdout_ids.json`):**
   - Locked the official τ²-bench test splits before any data generation: **20** Airline test tasks (`25` locked reservations, `17` locked users) and **40** Telecom test tasks (`40` fault combinations). Every run asserts `assert_no_holdout_leakage()`.

### Early Lesson (`v1` → `v2`): Moving Off White-Box OPSD & Single-Turn `correction_sft`
Our initial `v1` thesis used **White-Box On-Policy Self-Distillation (OPSD)** (injecting the frontier critique into `<privileged_guidance>` inside the same `Qwen3-14B` base weights to compute token-level reverse-KL) plus an experiment with single-turn frontier `correction_sft`. In practice:
- Privileged self-teacher logprobs on corrupted multi-turn states added high variance when `Qwen3-14B` didn't already know how to follow the policy rule.
- Single-turn off-policy frontier `correction_sft` risked distribution mismatch with Qwen3's native `<think>` formatting.
- We pivoted cleanly to **On-Policy Hint-Guided Verified Self-Distillation + Dr.GRPO** (`opsd_weight: 0.0`, `correction_sft_weight: 0.0`): on `0/G` all-fail tasks only, `gemini-4-neon` provides **policy-rule-only** guidance (never leaking IDs or answers), the student re-rolls on-policy under that hint, and any verified `reward == 1.0`, grounded (`is_hint_win_grounded`) trajectory is distilled with the hint stripped.

---

## 3. Version-by-Version Iteration History (`v2` → `v5`)

### Stage 1 `v2`: First End-to-End On-Policy Run — Harness & Dev Split Diagnosis
- **Setup:** `Qwen/Qwen3-14B`, `max_think_tokens_per_turn: 512`, `G=4` rollouts/task, `gemini-3.5-flash-lite` training user sim, `lr=4.5e-5`, `kl_ref_weight=0.03`.
- **Results:** Dev jumped `+20.3 pts` by Step 5 (`35.9% → 56.2%`), locking `best/` at Step 10 (`53.1%`). However, on the 20 locked Airline holdout tasks (`4` trials = `80` eps):
  - **Base:** `32.5% pass@1` (`26/80`), `10.0% pass^4`
  - **v2 `best/`:** `37.5% pass@1` (`30/80`, `+5.0 pts`), **`5.0% pass^4`** (regressed)
- **Root Causes Uncovered by Post-Run Audit:**
  1. **`512`-token `<think>` cap choked multi-step flight/math reasoning:** caused random 1-in-4 trial truncations that immediately zeroed out `pass^4`.
  2. **Unstratified dev split (75% refusals, `6/8`):** `best/` selection rewarded refusal discipline while ignoring multi-step mutation accuracy and `pass^4` consistency.
  3. **5 broken `origin == destination` loop tasks** in synthetic data (including 2 dev tasks) where `_split_roundtrip_legs` hadn't filtered loop reservations.
  4. **Train/eval user-sim gap** (`gemini-3.5-flash-lite` in train vs `gemini-3.8-flash` in eval).

### Stage 1 `v3` (`tag: v3-airline-baseline`): Spotless Harness & 3-Gate Audit, Under-Trained RL
- **Key Fixes:**
  - Unchoked **`max_think_tokens_per_turn: 512 → 1280`**, `max_seq_len: 24576`, `max_new_tokens_per_turn: 2048`.
  - Switched training user sim to **`gemini-3.8-flash`** (eliminating train/eval gap).
  - Introduced the **Mandatory 3-Gate Pre-Deploy Audit** (`AGENTS.md`): Gate 1 Harness Health, Gate 2 Live `tau2` Environment Coverage (`scripts/audit_dataset_coverage.py --strict`), Gate 3 Layer-4 End-to-End Frontier Solvability Verification (`scripts/verify_synthetic_solvability.py --prune-in-place`).
  - Added **50/50 stratified official dev** (`4` mutating + `4` non-mutating + `8` synthetic) and composite `0.75 * pass@1 + 0.25 * pass^4` `best/` selection.
  - Added major GPU speedups: assistant-mask-filtered `lm_head`, skipping zero-advantage `0/4` rollouts in Phase C/D, and streaming per-task critic+hint overlap.
  - Filtered `origin == destination` loops and added targeted mutation slots (`cancel_insurance` doubled, multi-option cheapest search, alt profile payment).
- **Results (20 Holdout Tasks × 4 trials = 80 eps):**
  - **Base `Qwen3-14B` (`1280` think):** jumped from `32.5% / 10%` → **`42.50% pass@1` (`34/80`) / `15.0% pass^4` (`3/20`)**.
  - **v3 `best/` (Step 25):** **`48.75% pass@1` (`39/80`) / `20.0% pass^4` (`4/20`)**; duplicate eval of the exact same Step 25 weights as `final_student` scored **`43.75% / 10.0%`** (combined 160-ep estimate: **`46.25% pass@1 / 15.0% pass^4`**), revealing a `±2.5–4 pt` 80-ep eval noise floor.
  - **Harness health:** `0% max_turns`, `0% context_limit`, `0.0%–1.4% missing_</think>`.
- **Diagnosis:** With `kl_ref_weight=0.04` and cosine LR decaying quickly over 25 steps, **`kl_ref` froze at `0.021`** (`clip_fraction = 0.5%`). The KL penalty literally prevented the student from moving off Base.

### Stage 1 `v4` (`tag: v4-airline-warmstart`): Breakthrough Peak (`51.88%`) & Mapping the KL Sweet Spot
- **Key Changes:**
  - Warm-started from `v3/airline_frozen` (`50` additional steps), lowered `kl_ref_weight: 0.04 → 0.01`, set `ppo_epochs: 3`, `official_task_ratio: 0.30` (2 official + 6 synthetic/step), and doubled holdout evaluation to **`8` trials/task (`160` episodes)** for tighter statistical confidence.
- **Results (20 Holdout Tasks × 8 trials = 160 eps):**
  - **Base `Qwen3-14B`:** `39.38% pass@1` (`63/160`), `5.0% pass^8` (`1/20`)
  - **v4 `best/` (`stage1_airline_v4/airline_frozen`, Step 5 = 30 cumulative steps, `kl_ref = 0.050`):** **`51.88% pass@1` (`83/160`, `+12.50 pts` vs v4 Base, `p ≈ 0.025`)**, **`15.0% pass^8` (`3/20`)** (`dev_pass@1 = 64.1%`, `dev_pass^4 = 37.5%`).
  - **v4 `final_student` (Step 50 = 75 cumulative steps, `kl_ref = 0.201`):** regressed to `43.75% pass@1` (`70/160`), `0.0% pass^8`.
- **Diagnosis:** v4 cleanly mapped `Qwen3-14B`'s exact RL sweet spot (`kl_ref ∈ [0.04, 0.07]`). After Step 5, two bugs drove uncontrolled drift (`kl_ref: 0.050 → 0.201`):
  1. Unclipped `hint_sft` and `positive_sft` NLL terms ran inside **all 3 PPO epochs**, compounding 3× per step.
  2. Fixed `kl_ref_weight=0.01` had no upper brake once `kl_ref` crossed `0.08`, eroding refusal discipline on mutation-heavy batches.

### Stage 1 `v5` (`tag: v5-airline-60plus`): Stable Optimization Hits the Exploration Ceiling
- **Key Changes:**
  - Restricted `positive_sft` and `hint_sft` to **epoch 0 only** (`sft_first_epoch_only: true`, `ppo_epochs: 2`).
  - Added a proportional-band **adaptive KL controller** (`update_adaptive_kl_weight`, `kl_target: 0.065`, `kl_min_weight: 0.01`, `kl_max_weight: 0.10`).
  - Added **`min_nonmut_per_batch: 2`** refusal floor + `[mut=... nonmut=...]` dev probe breakdown.
  - Generated **+60 Layer-4-verified hard Airline synthetic tasks** targeting v4's top dev errors (`254` Airline train tasks total).
- **Results (20 Holdout Tasks × 8 trials = 160 eps):**
  - **Base `Qwen3-14B` (v5 eval):** `43.75% pass@1` (`70/160`), `15.0% pass^8` (`3/20`) *(Pooled Base across v4+v5 `320` eps = **`41.56% pass@1` / `10.0% pass^8`**)*.
  - **v5 `best/` (Step 20, `kl_ref = 0.039`):** `46.25% pass@1` (`74/160`), `0.0% pass^8` (`0/20`).
  - **v5 `final_student` (Step 35, `kl_ref = 0.048`):** `48.13% pass@1` (`77/160`), `5.0% pass^8` (`1/20`).
- **What Worked vs. Why v5 Stalled:**
  - Every stability fix worked as intended: training climbed smoothly across all 35 steps (`train_unguided`: `56.3% → 78.1%`) with `kl_ref` rock-steady at `0.039–0.048` and zero collapse.
  - **Yet holdout did not beat `v4 best/` (`51.88% / 15.0%`).** This forced a deeper forensic audit.

---

## 4. The Turning Point: Transcript Forensics & Three Root Causes

Inspecting the full `v5` evaluation transcripts (`480` episodes in `eval_results_airline_v5_transcripts.jsonl`) alongside `v5` training diagnostics exposed **three fundamental bottlenecks** that incremental RL tweaks could never fix:

1. **Base-Anchored KL Tug-of-War:**
   In `trainer.py`, `with self.model.disable_adapter():` anchored `kl_ref` to **untrained Base `Qwen3-14B`** (`41.56%`). When `v5` warm-started from `v4` (`kl_ref = 0.050`), the KL penalty actively pulled the model *backward* toward Base (`kl_ref: 0.052 → 0.039`), fighting the RL signal.
2. **Pure On-Policy Exploration Ceiling on Multi-Step Policy Rules:**
   `Qwen3-14B` had `0/8` pass rates on complex multi-step policy workflows (meaning zero GRPO variance, and `hint_kept_wins` only succeeded **7 times across 35 steps**). Full transcript forensics revealed **6 concrete, recurring policy failure clusters**:
   - **Basic Economy cabin upgrade vs. flight modification:** failing to distinguish that Basic Economy *can* upgrade cabin (same flights) and *can* then modify flights after upgrading, while direct flight modification on Basic Economy is forbidden.
   - **Partial refusals & multi-reservation discipline:** issuing unrequested extra `cancel_reservation` calls or prematurely calling `transfer_to_human_agents` when only part of a multi-reservation request is ineligible.
   - **Workarounds & indirect tool lookups:** missing the `cancel_reservation` + `book_reservation` workaround for destination changes (when insured or within 24h) and missing `search_direct_flight` to look up flight durations when filtering by shortest flight.
   - **Multi-reservation refund math:** skipping `calculate` × `len(passengers)` when summing refund/price differences across reservations.
   - **Hallucinated fake refusals:** refusing to book a flight for a friend/saved passenger when the user provides all required details.
   - **Compound 3-tool execution slippage:** dropping one action or miscomputing baggage/payment splits when combining `update_reservation_passengers` + `update_reservation_flights` + `update_reservation_baggages`.
3. **Synthetic Difficulty Dilution:**
   Early synthetic tasks had high `4/4` all-pass waste (`>35%`) and mixed official train tasks with synthetic tasks, reducing gradient signal per GPU step.

---

## 5. The Breakthroughs Behind `v6`

### A. Base Model Upgrade: `Qwen/Qwen3.5-9B` Zero-Shot Baseline (`73.75%` / `50.0% pass^8`)
Before training a single step of `v6`, we ran a direct baseline evaluation of **`Qwen/Qwen3.5-9B`** on the exact same 20 official Airline holdout tasks × 8 trials (`160` episodes, `eval_results_qwen35_9b_base.json`):

| Model (20 Official Airline Holdout × 8 trials = 160 eps) | BF16 Footprint | `pass@1` | `pass^8` |
| :--- | :---: | :---: | :---: |
| Base `Qwen/Qwen3-14B` *(pooled 320 eps)* | ~28 GB | `41.56%` (`133/320`) | `10.0%` |
| Best RL-trained `Qwen/Qwen3-14B` (`v4 airline_frozen`) | ~28 GB | `51.88%` (`83/160`) | `15.0%` (`3/20`) |
| **Base `Qwen/Qwen3.5-9B` (Untrained)** | **~18 GB** | **`73.75%`** (`118/160`) | **`50.0%`** (`10/20`) |

Switching to `Qwen/Qwen3.5-9B` delivered **`+32.2 pts` higher `pass@1` and `5×` higher `pass^8`** out of the box while shrinking model VRAM by 36%.

### B. 100% Pure-Synthetic, Zero-Official-Overlap High-Variance Datasets
We extended [src/tau2_opd/data_gen.py](file:///Users/pgane/.gemini/antigravity/scratch/tau2-opd-continual/src/tau2_opd/data_gen.py) with **9 new high-variance policy edge-case slots** (covering all 6 forensic failure clusters across `34` slot types total) and generated datasets with **zero overlap against all 50 official Airline tasks** (`34` official users and `56` official reservations strictly excluded):

1. **RL Task Bank — `data/airline_synth_only_train.json`:**
   - Generated `300` pure-synthetic tasks → auto-pruned `20` unsolvable tasks via Layer-4 live `gemini-4-neon` execution → **`280` 100%-Layer-4-verified pure-synthetic tasks**.
   - Strict live-environment audit (`scripts/audit_dataset_coverage.py --strict`): **`RESULT: PASSED`** (`multi_mut_action = 40.7%`, `roundtrip_or_multileg = 61.8%`, `hidden_res_id = 41.1%`, `communicate_info = 11.8%`, `refusals = 8.6%`, `pivot_or_partial_refusal = 7.9%`, all 6 mutating tools covered).
2. **Cold-Start SFT Trajectory Bank — `data/airline_sft_trajectories.jsonl` (`scripts/collect_sft_trajectories.py`):**
   - **`542` execution-verified (`reward == 1.0`) trajectories** (`541` `gemini-4-neon` + `1` `gemini-3.8-flash`) spanning all **`280` unique tasks** and all **`34/34` slot types**.
   - Passed 5 strict quality gates: `0` trajectories with `reward < 1.0`, `0` placeholder tool args, `0` malformed `<think>` tags, avg `6.74` assistant turns, avg `<think>` `1,051` chars (`p95 = 2,494`, `max = 3,296` chars ≈ 825 tokens — comfortably under our `1,280`-token cap).

---

## 6. Where We Are Now (`v6-qwen35-9b-sft-grpo`)

We cleaned out all obsolete `v1`–`v5` configs/dead code and implemented a clean **2-Stage Post-Training Architecture** for `Qwen/Qwen3.5-9B`:

1. **Native Multimodal-Safe Text Loading (`src/tau2_opd/losses.py`):**
   - `load_text_model_and_tokenizer()` falls back automatically to `AutoModelForImageTextToText` (`Qwen3_5ForConditionalGeneration`), freezes all vision tower parameters (`freeze_vision_modules()` + `assert_no_vision_trainable_params()`), and unwraps `.model.language_model` cleanly for chunked logprobs.
2. **Step 1 — Cold-Start Verified SFT + Merge (`scripts/train_sft.py`, `configs/stage1_airline_sft.yaml`):**
   - Trains Rank-64 text-only LoRA (`r=64, alpha=128, lr=1.5e-5, 2 epochs, grad_accum=4`) on the `542` verified pure-synthetic trajectories (`val_size=24` task-grouped).
   - Strips decorative Neon `**Bold Title**` headers inside `<think>` only (`strip_decorative_think_headers()`), weights `<think>` tokens at `0.45` and `<tool_call>`/reply tokens at `1.0` (`build_sft_trajectory()`), and masks prompt/user/tool tokens to `0.0`.
   - Saves compact `sft_lora` to Drive (crash-safe fast-resume in ~15s) and runs `merge_and_unload()` to `/content/sft_merged_qwen35_9b`.
3. **Step 2 — High-Signal Shaped `G=8` Dr.GRPO (`scripts/train.py`, `configs/stage1_airline_grpo.yaml`):**
   - Loads `/content/sft_merged_qwen35_9b` as `base_model_id` so **`kl_ref` via `disable_adapter()` anchors directly to the post-SFT checkpoint** (permanently fixing v5's Base KL tug-of-war).
   - Runs `20` steps × `4` tasks × **`G=8` rollouts** (`32` rollouts/step) on the `280` pure-synthetic tasks with `skip_all_pass_groups: true` (spending 100% of RL updates on `1/8–7/8` failure boundaries), adaptive KL (`kl_target: 0.05`), stratified `16`-task pure-synthetic dev probes (`10` mutating + `6` non-mutating), and **4 deterministic verifier shaping penalties** (`compute_shaped_episode_reward()`):
     - `-0.50` dropped round-trip legs in `update_reservation_flights`
     - `-0.50` spurious `send_certificate` or mutation on a refusal task
     - `-0.30` `forced_</think>` or `missing_</think>`
     - `-0.20` placeholder tool arguments
4. **Evaluation & Stage 2 Roadmap (`scripts/evaluate.py`, `notebooks/colab_ultra_continual_opd.ipynb`):**
   - **Default evaluation (Cell 6):** Evaluates `SFT-Only`, `GRPO best/` (`airline_frozen`), and `GRPO final_student` on the exact **20-task official holdout** (`8` trials = `160` eps) for apples-to-apples comparison against `Base Qwen3.5-9B` (`73.75% / 50.0%`).
   - **Optional 50-task benchmark (Cell 7):** Dedicated `--eval-all-official` option to benchmark all **50 official Airline tasks** separately (valid with zero leakage because `v6` trains on `0/50` official tasks).
   - **Stage 2 Telecom Continual Replay (Cells 8–9):** Once Stage 1 `Qwen3.5-9B` clears our Airline target, freeze `airline_frozen` and run `configs/stage2_telecom_replay.yaml` on Telecom (`374` train tasks; `40` Telecom holdout tasks remain 100% untouched & blind) with frozen-adapter Airline reverse-KL replay to measure Backward Transfer (BWT).

---

## 7. Key Lessons Learned

- **Check the base model & harness before blaming RL:** Unchoking the `<think>` cap (`512 → 1280`) gave `+10 pts` on `Qwen3-14B`; benchmarking `Qwen/Qwen3.5-9B` unlocked `+32.2 pts` (`41.56% → 73.75%`) and `5× pass^8` before any training.
- **Pure RL cannot reliably discover rare multi-step tool chains from `0/8`:** Cold-start SFT on execution-verified (`reward == 1.0`) trajectories bootstraps policy coverage into the `1/8–7/8` Goldilocks band where `G=8` Dr.GRPO shines.
- **Anchor KL to the post-SFT policy, never the unaligned base model:** Merging SFT LoRA before RL makes `disable_adapter()` anchor `kl_ref` to the SFT checkpoint with zero extra VRAM.
- **Always audit transcripts & enforce pre-deploy gates:** Every major jump (`v2 → v3`, `v3 → v4`, and `v5 → v6`) came directly from inspecting concrete failure transcripts, turning them into deterministic tests/gates, and closing the failure-to-data loop.
