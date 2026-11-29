# Design Specification — `tau2-opd-continual`

This document records the architectural decisions, mathematical formulation, memory/throughput design, and guardrails for training a continual-learning **τ²-bench Airline → Telecom** agent on a single Google Colab Ultra GPU (**G4 96GB / A100 80GB / H100 80GB**).

---

## 1. Locked-In Design Decisions

| # | Dimension | Decision & Rationale |
| :-: | :--- | :--- |
| 1 | **Compute Target** | **Google Colab Ultra — 1× G4 (RTX PRO 6000 Blackwell 96GB) / A100 80GB / H100 80GB** with 24h background execution, Google Drive checkpointing every `5` steps, auto-resume, and automatic `runtime.unassign()` shutdown on completion/error. |
| 2 | **Student Model & Mode** | **`Qwen/Qwen3-14B`** (`bf16` base + LoRA `r=32`, `alpha=64` on all 7 linear projections) with **Thinking Mode ON**, `max_seq_len=16384`, hard-capped at **`512` think tokens/turn** and **`20` max turns** (two-stage batched vLLM auto-injects `</think>\n` if hit, and isolates single runaway episodes via per-prompt token guards). |
| 3 | **Teacher & OPD Mechanism** | **Frontier-Guided White-Box OPSD**: on failed rollouts only ($r_i = 0$), **`gemini-4-neon`** (`thinking_level="low"`, fallback `gemini-4-hydrogen`) outputs a structured JSON diagnosis (`first_error_turn`, `violated_rules`, `error_summary`, `recommended_action`). That guidance + expected actions are injected into `<privileged_guidance>` inside the system prompt of the **same `Qwen3-14B` base weights** (`0` extra VRAM) to compute exact token-level reverse-KL. |
| 4 | **Loss Objective** | **Hybrid OPSD + Dr.GRPO Outcome Bonus** (`G=4` rollouts/task): failed rollouts get dense turn-gated token-level OPSD (`opsd_weight=1.0`) + negative Dr.GRPO group advantage (`grpo_weight=0.5`); passing rollouts get positive Dr.GRPO reinforcement and **skip both the frontier critic API and privileged self-teacher pass**. All-fail (`0/4`) groups are *never* skipped; all-pass (`4/4`) groups are skipped. |
| 5 | **Continual Learning Protocol** | **Small-Replay Frozen-Adapter OPD**: after Stage 1 (Airline, `60` steps), export and freeze `airline_frozen` LoRA. In Stage 2 (Telecom, `80` steps), initialize `student` from `airline_frozen` and keep `airline_frozen` loaded as a second frozen PEFT adapter on the **exact same base weights** (~150MB extra VRAM). Each Stage-2 batch mixes **~80% Telecom Hybrid OPSD+GRPO** (`6 tasks × 4 rollouts`) + **~20% Airline on-policy rollouts** (`2 tasks × 2 rollouts`) anchored via unbiased Schulman `k3` reverse-KL (`replay_kl_weight=0.75`) to `airline_frozen` (`0` Airline critic calls in Stage 2). |
| 6 | **Data & Zero-Leakage** | Official `tau2-bench` v2.0.0 test splits are frozen first into `holdout_ids.json` (**20** Airline test tasks + `25` locked reservations + `17` locked users; **40** Telecom test tasks + `40` persona-stripped fault combos). **Airline train (`251` tasks):** `30` official train + `221` DB-verified synthetic tasks (`gemini-4-neon`, 65% mutating / 35% refusal). **Telecom train (`374` tasks):** `74` official train + `300` stratified extras sampled from `tau2-bench`'s official `full` bank (`2,171` strictly test-disjoint tasks). |
| 7 | **User Simulator** | **`gemini-4-hydrogen`** (`thinking_level="minimal"`, thread-local client, 60s timeout + 3 retries) async-parallel API for training rollouts (`0` Colab VRAM); **`gemini-4-neon`** (`thinking_level="low"`) for official test evaluation. Supports Telecom dual-control `<user_tool_call>` device tools. |
| 8 | **Training Harness** | **Custom single-GPU Python harness**: `vLLM` with **dynamic async micro-batching** (`max_batch_size=32`, `batch_wait_ms=60`), **`enable_prefix_caching=True`**, `enable_sleep_mode=True` + LoRA hot-swap; `PyTorch`/`PEFT` + `bitsandbytes` 8-bit AdamW + **512-token chunked `lm_head` logprobs**. |

---

## 2. Model Assignment Across the Pipeline

| Role | Model | Thinking Level |
| :--- | :--- | :---: |
| Student & Privileged Self-Teacher (local GPU) | `Qwen/Qwen3-14B` (`bf16` LoRA `r=32`) | ON (`512` tok/turn cap) |
| Airline Synthetic Task Generator | `gemini-4-neon` | `medium` |
| Telecom Extra Task Generator | Official `tau2-bench` `full` split (strictly disjoint) | — |
| OPSD Frontier Critic (failed rollouts only) | `gemini-4-neon` (fallback: `gemini-4-hydrogen`) | `low` |
| Training User Simulator | `gemini-3.5-flash-lite` | `minimal` |
| Official Test Eval User Simulator | `gemini-4-neon` | `low` |

---

## 3. Single-GPU 4-Phase Step Cycle

1. **Phase A — Batched Rollouts (`vLLM` awake, PyTorch on CPU):** Hot-load latest `student` LoRA, coalesce `28–32` parallel episodes into batched `LLM.generate(...)` waves with prefix caching against `tau2-bench` (`DB`, `ENV_ASSERTION`, and `COMMUNICATE` grading) + `gemini-3.5-flash-lite` user sim, record exact token IDs & rollout logprobs, then call `vllm.sleep(level=1)` (backs up base weights to Colab High-RAM and frees GPU VRAM cleanly).
2. **Phase B — Async Frontier Critique (CPU/Network):** Call `gemini-4-neon` (`max_concurrency=8`, fresh per-loop `asyncio.Semaphore`, 60s HTTP timeout) *only* on failed active-domain rollouts (`reward == 0`) from non-skipped groups.
3. **Phase C — Teacher & Reference Logprobs (`PyTorch` `no_grad`, `Qwen3-14B` ~28GB):**
   - Failed domain rollouts: disable student adapter and score privileged prompt (`<privileged_guidance>` in system prompt) using 512-token chunked logprobs.
   - Reference KL: disable student adapter on unprivileged student sequence.
   - Stage-2 Airline replay rollouts: `model.set_adapter("airline_frozen")` and score student Airline rollouts.
4. **Phase D — Chunked Policy Update (`student` LoRA trainable + gradient checkpointing):**
   - Accumulate gradients over micro-batch = 1 trajectory (`lm_head` chunked by 512 tokens to avoid materializing `[16384, 151936]` fp32 logits).
   - Step 8-bit AdamW (`lr=1e-5` Stage 1 / `5e-6` Stage 2, cosine decay), clip grads to `1.0`, export hot-swap LoRA, wake `vLLM`, and save Drive checkpoint every `5` steps.

---

## 4. Core Invariants & Guardrails

1. **Strict Assistant-Only Masking (`src/tau2_opd/masking.py`):** Mask `m_t = 1` strictly on assistant body/footer tokens (`<think>`, `<tool_call>`, assistant reply, `<|im_end|>`). Mask `m_t = 0` on system prompt, `<|im_start|>assistant\n` headers, user turns, backend tool outputs, and **Telecom dual-control `user_tool` / `user_tool_result` turns**.
2. **Exact 1-to-1 Student↔Teacher Token Alignment (`build_privileged_teacher_pair`):** Privileged guidance is appended *only* inside the system message, and `teacher_input_ids = priv_sys_ids + student.suffix_token_ids` is asserted token-for-token identical on all masked positions (with symmetric tail trimming if over `max_seq_len`).
3. **Turn-Index OPSD Gating (`src/tau2_opd/losses.py`):** When the frontier critic identifies `first_error_turn >= 0`, dense OPSD advantages are zeroed on earlier turns (`turn < first_error_turn`) to avoid perturbing valid early reasoning.
4. **Unbiased Replay Anchoring (`compute_replay_reverse_kl_loss`):** Stage-2 Airline replay minimizes the non-negative Schulman `k3` estimator $\exp(\Delta) - \Delta - 1$ where $\Delta = \log \pi_{\text{airline\_frozen}} - \log \pi_{\text{student}}$.
5. **Per-Prompt Context Guard (`src/tau2_opd/rollout_vllm.py`):** Checks exact prompt token count before both Stage 1 and Stage 2 vLLM calls, clamping `max_tokens` and terminating only an individual runaway episode (`context_limit`) rather than crashing the batch.
6. **Holdout Disjointness (`assert_no_holdout_leakage`):** Trainer fails loudly on startup if any training or replay task overlaps `holdout_ids.json` (task IDs, Airline test reservations/users, or Telecom test fault combos).

---

## 5. Evaluation Protocol & Target Metrics

Evaluate **Base `Qwen3-14B`**, **Stage 1 (`airline_frozen`)**, and **Stage 2 (`final_student`)** on untouched official test splits (`20` Airline + `40` Telecom tasks) with `trials=4` and `gemini-4-neon` as user simulator:
- **`pass@1`** and unbiased combinatorial **`pass^4`** on both Airline and Telecom.
- **Airline Backward Transfer:** `BWT = Airline_Stage2 - Airline_Stage1` (target: `BWT >= -2.0 pts` while achieving strong Telecom `pass@1` and `pass^4` gains).

---

## 6. Current Status

- [x] Full codebase implemented & verified locally (`14/14` CPU tests passing + live `tau2==2.0.0` env/eval verification).
- [x] Data generated & zero-leakage audited (`251` Airline train, `374` Telecom train, `20` Airline + `40` Telecom official test locked).
- [x] Stage 1 Airline (`60` steps) completed on Colab G4 and `airline_frozen` saved to Google Drive.
- [ ] **In progress:** Stage 2 Telecom + 20% Airline Frozen-Adapter Replay (`80` steps) → Official Eval (`eval_results.json`) → Failure-mode audit.
