# SigAI-9B-OPD: Single-GPU Continual Post-Training of a 9B Reasoning Agent on τ²-Bench via On-Policy Self-SFT, Verified Dr.GRPO, and Frozen-Adapter Reverse-KL Replay

**Author:** Panchanathan Ganesh (`pganesh@equatellc.com`) — **Sig AI**  
**Model Name / Organization:** `SigAI-9B-OPD` (`Sig AI`) — built on `Qwen/Qwen3.5-9B` (BF16 + Rank-32 LoRA, Thinking Mode ON)  
**Target Benchmark:** $\tau^2$-Bench (`Airline`, `Retail`, `Telecom`) — Official Leaderboard Submission ([`sierra-research/tau2-bench` PR #858](https://github.com/sierra-research/tau2-bench/pull/858))  
**Compute Budget:** Single GPU (`1× 80–96GB` Google Colab Ultra — Blackwell RTX PRO 6000 / A100 / H100)  
**Repository:** [`https://github.com/pganesh/SigAI_Tau2_benchmark_submission`](https://github.com/pganesh/SigAI_Tau2_benchmark_submission)  
**Model Weights (Hugging Face):** [`https://huggingface.co/sigaiorg/SigAI-9B-OPD`](https://huggingface.co/sigaiorg/SigAI-9B-OPD)

---

## Abstract

Post-training open-weight reasoning agents for multi-turn, policy-constrained tool-use benchmarks such as $\tau^2$-Bench typically requires multi-node RL clusters, large proprietary distillation datasets, or joint multi-task retraining across all domains simultaneously. We demonstrate that a single **9B parameter model (`Qwen/Qwen3.5-9B`)** can be continually post-trained across $\tau^2$-Bench domains on **a single 80–96GB GPU** while achieving strong cross-domain generalization and **zero catastrophic forgetting**.

Our pipeline combines three core mechanisms:
1. **On-Policy Self-SFT + Layer-5 Base-Model Validation (Stage 1A):** Rather than distilling from a cross-family frontier model (which induces distribution shock and degrades base performance), we harvest `Qwen/Qwen3.5-9B`'s own verified, `<think>`-intact winning rollouts and gently SFT-merge them into clean BF16 weights. This eliminates the base model's `32.2%` empty-`<think>` shortcutting down to `0.0%` without regressing holdout accuracy.
2. **Merged-Ref Stabilized Dr.GRPO + Grounded Online Hint Self-Distillation (Stage 1B):** Anchoring KL regularization directly to the merged post-SFT weights (via PEFT `disable_adapter()`), we train `G=8` length-unbiased Dr.GRPO with deterministic verifier shaping, full-batch gradient normalization, and policy-rule-only critic hints on hard `0/8–2/8` groups. On Airline alone, this lifts locked holdout `pass@1` from **`73.75% → 78.12%` (`+4.37 pts`)** and induces an unexpected **`+13.12 pt` zero-shot forward transfer on Retail (`76.88% → 90.00%`, `pass^4: 50.0% → 80.0%`)**.
3. **Zero-Extra-VRAM Frozen-Adapter Reverse-KL Replay (Stage 2):** Continuing sequentially onto Retail, we load the frozen Stage 1 LoRA (`airline_frozen`, ~150 MB) onto the exact same BF16 backbone alongside the trainable `student` LoRA and apply token-level Schulman $k_3$ reverse-KL anchoring (`weight = 0.75`) on four on-policy Airline rollouts per step. At Step 10 (`SigAI-9B-OPD`), our continual checkpoint reaches **`79.38%` Airline (`+5.63 pts` vs. Base, `+1.25 pts` positive Backward Transfer)**, **`88.75%` Retail (`+11.87 pts`)**, and **`98.12%` Telecom (`pass^4 = 92.5%`)**, lifting the **3-domain macro average from `82.50%` to `88.75%` (`+6.25 pts`)** on our controlled holdout harness — and holds exact **`+0.00 pts` BWT (`78.12%`)** through Step 20.

Evaluated unmodified on the **official `tau2-bench` CLI (`tau2-bench v2.0.0` @ `c06b07dd`, English `text` language-pack `base` split `voice-v2-entity-order-v5-schema3-textneutral-voiceclauses`, `gpt-4.1-2025-04-14` user simulator, `4` trials × `278` tasks = `1,111` valid simulations excluding `1` Retail infrastructure error; submitted in [PR #858](https://github.com/sierra-research/tau2-bench/pull/858))**, **`SigAI-9B-OPD`** achieves an **`87.95%` 3-domain macro `pass^1`** (`81.06%` `pass^2`, `76.33%` `pass^3`): **`82.50%` Airline** (`pass^4 = 62.00%`), **`82.24%` Retail** (`pass^3 = 65.13%`; `pass^4` omitted because `1` infra error on `task_id=60` leaves `min_k = 3`), and **`99.12%` zero-shot Telecom** (`452/456`, `pass^4 = 96.49%`). Crucially, on our strictly locked unseen holdout test splits (`20` Airline, `40` Retail, `40` Telecom tasks never seen during training or data generation), this exact official `gpt-4.1-2025-04-14` run achieves **`88.75%` macro `pass^1`** (`82.50%` Airline, `85.62%` Retail, `98.12%` Telecom) — exceeding the full base-split average with zero overfitting.

We also report a forensic analysis of six subtle data/RL failure modes encountered during Airline iteration (`v7 → v10`), four critical harness bugs uncovered in dual-control Telecom and multi-product Retail evaluation, and the `vllm serve` thinking-spiral decoding fix (`presence_penalty = 1.5`) — providing a reproducible blueprint and full open-source release for single-GPU continual agent post-training.

---

## 1. Introduction

Real-world enterprise tool-use agents must satisfy strict, multi-clause domain policies across multi-turn conversations while coordinating backend database mutations and (in dual-control domains like Telecom) user-side device actions. $\tau^2$-Bench evaluates these capabilities across three enterprise domains: **Airline** (`50` official tasks), **Retail** (`114` official tasks), and **Telecom** (`114` official tasks).

Two practical challenges dominate post-training small open-weight reasoning models (`7B–9B`) on $\tau^2$-Bench:
1. **Reasoning Collapse & Data Scarcity in Single-Domain RL:** Base `Qwen/Qwen3.5-9B` exhibits high turn-level reasoning variance (`32–45%` empty `<think>\n\n</think>` blocks) and can reward-hack standard length-normalized GRPO into shorter, collapsed reasoning chains or silent tool-spam loops. Meanwhile, Airline provides only `30` official training tasks after locking a `20`-task holdout split.
2. **Catastrophic Forgetting Under Sequential Domain Expansion:** Naive sequential fine-tuning on a second domain (e.g., `Airline → Retail`) degrades prior-domain policy adherence unless expensive multi-domain joint retraining or a second full-model reference copy is kept in memory.

We solve both challenges within a **single 80–96GB GPU memory envelope** using vLLM sleep-mode VRAM sharing (`sleep(level=1)` during PyTorch updates, hot-swapped LoRA during rollouts) and **dual-adapter weight sharing** (holding both the trainable `student` adapter and the frozen Stage 1 `airline_frozen` adapter on the exact same BF16 backbone).

---

## 2. Method

```text
Base Qwen/Qwen3.5-9B (BF16)
   │
   ├── Stage 1A: On-Policy Self-SFT (Qwen3.5-9B native <think> wins, Rank-32 LoRA, lr=1e-5)
   │             + Layer-5 Base-Model Validator & Auto-Quarantine
   │             ──► Merge LoRA into clean BF16 base (`sft_merged_qwen35_9b_v10`)
   │
   ├── Stage 1B: Airline Stabilized G=8 Dr.GRPO + Grounded Online Hint Self-Distillation
   │             (kl_ref anchored via disable_adapter() to sft_merged; 20 steps)
   │             ──► Export & freeze Stage 1 LoRA (`airline_frozen`)
   │
   └── Stage 2 : Retail Continual G=8 Dr.GRPO + Online Hint Self-Distillation
                 + Frozen-Adapter Airline Reverse-KL Replay (Schulman k3, weight=0.75)
                 (student LoRA initialized from `airline_frozen`; `airline_frozen` kept
                  loaded on the exact same BF16 base weights for ~0 extra VRAM!)
                 ──► Export continual checkpoint (`step_0010` / `final_student`)
```

### 2.1 Stage 1A: On-Policy Self-SFT & Layer-5 Base-Model Validation

Early experiments (`v5–v6`) using cross-family SFT trajectories distilled from a frontier model (`gemini-4-neon`) caused distribution shock on `Qwen/Qwen3.5-9B` and depressed holdout accuracy. Instead, `scripts/collect_onpolicy_sft.py` runs `Qwen/Qwen3.5-9B` itself on the Airline training pool (`4` unguided trials per task, plus `6` policy-hinted trials on hard `0/4` tasks) and retains only **strictly execution-verified (`reward == 1.0`), grounded, `<think>`-intact trajectories** (`avg_think_chars >= 120`, `empty_think_rate <= 0.55`, `0` missing `</think>`).

Simultaneously, the collector acts as a **Layer-5 Base-Model Validator**: any synthetic task that exhibits `>= 50%` `context_limit` or `max_turns` aborts, or remains `0/4` unguided and `0/6` even with a frontier policy hint, is automatically quarantined (official tasks are never quarantined). On `v10`, `136/151 (90.1%)` tasks were covered (`158` native-`<think>` trajectories: `107` unguided + `41` hint-rescued) and only `3/121 (2.5%)` synthetic tasks were quarantined (`airline_v10_base_validated.json`, `148` tasks).

We train a gentle Rank-32 LoRA (`lr = 1e-5`, `2` epochs, assistant-only masking with `think_token_weight = 0.70`, zero decorative header stripping) and merge it into clean BF16 weights (`/content/sft_merged_qwen35_9b_v10`). Validation NLL drops cleanly (`0.1265 → 0.1011`; action NLL `0.0846 → 0.0747`), holdout `pass@1` holds steady at `73.75%`, and empty `<think>` collapses from **`32.2% → 0.0%` (`1,485c` avg)**.

### 2.2 Stage 1B: Merged-Ref Stabilized Dr.GRPO & Grounded Hint Self-Distillation

Initializing a fresh Rank-32 LoRA (`r=32, alpha=64`) on top of `/content/sft_merged_qwen35_9b_v10` lets `self.model.disable_adapter()` compute exact reference log-probabilities against the merged post-SFT policy with **zero extra VRAM**. Every RL step runs `tasks_per_step = 6` tasks × `G = 8` rollouts (`48` concurrent episodes) with:

- **Length-Unbiased Dr.GRPO (`dr_grpo_length_unbiased: true`):** Mean-centered group advantages $A_i = r_i^{\text{shaped}} - \bar{r}$ normalized by the batch-mean active token count rather than per-trajectory token length, removing the length bias that pushes short empty-`<think>` rollouts to carry up to 8× stronger per-token gradients.
- **Full-Batch Gradient Denominator (`n_domain_denom = max(n_domain_active, total_batch_rollouts)`):** Prevents gradient explosion when `skip_all_pass_groups: true` drops 4–5 mastered groups in a 6-task batch.
- **Deterministic Verifier Shaping (Failed Rollouts Only):** Penalties apply strictly when `base_reward <= 0.5` so passing trajectories are never penalized for thorough reasoning: dropped round-trip legs (`-0.50`), spurious or illegal refusal mutation (`-0.25`), missed required mutation (`-0.25`), premature `transfer_to_human_agents` (`-0.25`), `max_turns` loop (`-0.25`), unclosed `<think>` (`-0.15`), and placeholder tool arguments (`-0.20`).
- **Grounded Online Hint-Guided Self-Distillation (`hint_max_pass_rate: 0.25`, `hint_sft_weight: 0.20`):** On hard tasks with `<= 2/8` passes, a frontier critic (`gemini-4-neon`, fallback `gemini-3.8-flash`) diagnoses the first error turn and returns **general policy rules only** (never task-specific IDs, flight numbers, or computed totals). The student runs `4` hinted rollouts; winning trajectories are filtered by `is_hint_win_grounded()` (verifying every mutated reservation/order/customer/line/payment ID was genuinely retrieved via prior lookup tools), ranked to prefer `<think>`-intact wins, stripped of the hint prompt, and added to epoch-0 NLL with KL anchoring (`kl_ref_weight = 0.030`, adaptive controller targeting `kl_target = 0.004–0.005`, `lr = 1.2e-5`, `positive_sft_weight = 0.0`).

### 2.3 Stage 2: Zero-Extra-VRAM Frozen-Adapter Reverse-KL Replay

To continually expand onto Retail (`62` official train tasks + `12` disjoint official dev tasks, locked `40`-task blind holdout) without forgetting Airline:
1. We initialize trainable LoRA `student` directly from `stage1_qwen35_9b_grpo_v10/airline_frozen` on `/content/sft_merged_qwen35_9b_v10`.
2. We load a frozen copy of `airline_frozen` (`is_trainable=False`, ~150 MB) onto the **exact same base weights**.
3. On every step, alongside `6 × 8 = 48` Retail rollouts, the live student executes **`2 × 2 = 4` on-policy Airline rollouts** sampled from `airline_v10_base_validated.json` (`0` frontier critic calls on replay).
4. In Phase C, PEFT switches to `airline_frozen` to compute reference log-probabilities $\log \pi_{\text{frozen}}(y_t \mid x, y_{<t})$ on the 4 Airline rollouts; in Phase D, PEFT switches back to `student` and minimizes the non-negative **Schulman $k_3$ reverse-KL estimator** over assistant tokens:
   $$\mathcal{L}_{\text{replay}} = \lambda_{\text{rep}} \cdot \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x_{\text{air}})} \left[ \frac{1}{|M|} \sum_{t \in M} \left( e^{\Delta_t} - \Delta_t - 1 \right) \right], \quad \Delta_t = \log \pi_{\text{frozen}}(y_t) - \log \pi_\theta(y_t)$$
   with $\lambda_{\text{rep}} = 0.75$ (clamping $\Delta_t \in [-20, 20]$ for numerical stability).

### 2.4 Five-Layer Verified Synthetic Data & Permanent Compliance Audit (Airline)

Because official Airline contains only `30` train tasks, we built a deterministic DB-grounded synthetic generator (`src/tau2_opd/data_gen.py`) covering all 6 Airline mutating tools, multi-leg/round-trip updates, multi-reservation users, cancelled/delayed/partially-flown itineraries, `communicate_info`, and adversarial refusals. Every synthetic task must pass:
1. **Layer 1–3:** Zero holdout leakage (`assert_no_holdout_leakage()` blocking test task IDs, test users, and test reservations) + exact gold DB execution + **7 permanent per-record compliance invariants** (`scripts/audit_dataset_coverage.py --strict`: zero clue/Turn-1 workaround leaks, unambiguous multi-gift-card/certificate/credit-card tie-breaking, zero past-dated `"upcoming"` flights, context-bloat cap `<= 5` user reservations / `<= 3` mutations, zero rubric meta-language, zero brittle Turn-1 instant-quit on mutating tasks, concise official-style `reason_for_call`).
2. **Layer 4:** End-to-end frontier solvability verification (`scripts/verify_synthetic_solvability.py --prune-in-place`) to exact final DB hash (`reward = 1.0`; `94.5%` pass rate → `121` verified synthetic tasks).
3. **Layer 5:** Base-model validation & quarantine during Stage 1A (`118/121` retained).

---

## 3. Experimental Setup & Transparent Benchmark Disclosures

To ensure complete reproducibility and clarity for $\tau^2$-Bench leaderboard reviewers, Table 1 lists every detail of our evaluation protocol.

| Parameter | Value / Configuration |
| :--- | :--- |
| **Base Model** | `Qwen/Qwen3.5-9B` (`bfloat16`, vision parameters frozen) |
| **Adapter Architecture** | Merged Stage 1A Self-SFT LoRA (`r=32, alpha=64`) + Stage 1B/2 RL LoRA (`r=32, alpha=64`) on `q/k/v/o/gate/up/down_proj` |
| **Locked Evaluation Splits** | Official `tau2-bench` disjoint test splits (`data/holdout_ids.json`, `0` overlap with train/dev): **Airline** `20` tasks (`8` trials = `160` eps), **Retail** `40` tasks (`4` trials = `160` eps), **Telecom** `40` tasks (`4` trials = `160` eps) |
| **Agent Decoding (Eval)** | `temperature = 0.2`, `top_p = 0.95`, `max_think_tokens_per_turn = 1280`, `max_seq_len = 40960` |
| **Turn Budgets (`max_turns`)** | Airline `24`, Retail `24`, Telecom `48` assistant turns (strictly within official `tau2` `DEFAULT_MAX_STEPS = 200`) |
| **User Simulator** | `gemini-3.8-flash` (`temperature = 0.3`, `thinking_level = minimal`; canonical `<user_tool_call>` device tools on Telecom) |
| **Evaluators** | Official `tau2-bench` DB hash (`RewardType.DB`), `RewardType.COMMUNICATE`, `RewardType.ENV_ASSERTION` (with `env.sync_tools()`), `RewardType.ACTION` (`Action.compare_with_tool_call`), and async `RewardType.NL_ASSERTION` (`gemini-3.8-flash` JSON judge matching `NLAssertionsEvaluator`) |
| **Hardware** | Single GPU: 1× Colab Ultra Blackwell RTX PRO 6000 96GB / A100 80GB (~5.5h Stage 1 + ~3.0h Stage 2) |
| **Unit & Audit Suite** | `41` unit tests (`tests/test_core.py`, `41/41` passing on GPU) + strict 3-gate pre-deploy coverage & compliance audits |

> **Dual Evaluation Protocol:** We report **both** (1) controlled continual-learning & BWT ablations (Base → Stage 1A → Stage 1B → Stage 2 Step 10/20) on our locked disjoint holdout splits via our async vLLM + `gemini-3.8-flash` harness (Table 2), and (2) the **official unmodified `tau2 run` leaderboard evaluation** of our winning checkpoint (`SigAI-9B-OPD` = Stage 2 Retail Step 10 merged into BF16) using `gpt-4.1-2025-04-14` across all `278` official `base`-split tasks × `4` trials = `1,112` simulations (Table 3, submitted in [`sierra-research/tau2-bench` PR #858](https://github.com/sierra-research/tau2-bench/pull/858)), verified by `tau2 submit validate` and `tau2.scripts.leaderboard.review_submission`.

---

## 4. Main Results: 3-Domain Continual Learning & Backward Transfer

Table 2 reports our complete 1,440-episode holdout evaluation (`480` episodes per post-trained checkpoint + Base baselines) across all three $\tau^2$-Bench domains.

| Checkpoint | Airline `pass@1` (`pass^8`) | Retail `pass@1` (`pass^4`) | Telecom `pass@1` (`pass^4`) | **3-Domain Macro** | Airline BWT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base `Qwen/Qwen3.5-9B`** | `73.75%` (`50.0%`) | `76.88%` (`50.0%`) | `96.88%` (`87.5%`) | **`82.50%`** | — |
| **Stage 1A (`v10` On-Policy Self-SFT)** | `73.75%` (`50.0%`) | — | — | — | — |
| **Stage 1B (`v10 airline_frozen`)** | `78.12%` (`55.0%`) | **`90.00%`** (`80.0%`) | `96.88%` (`87.5%`) | **`88.33%`** (`+5.83`) | `0.00` (anchor) |
| **Stage 2 Retail Step 10** ⭐ | **`79.38%`** (`55.0%`) | `88.75%` (`70.0%`) | `98.12%` (`92.5%`) | **`88.75%` (`+6.25`)** | **`+1.25 pts`** |
| **Stage 2 Retail Step 20 (`final_student`)** | `78.12%` (`50.0%`) | `85.00%` (`70.0%`) | **`98.75%`** (`95.0%`) | `87.29%` (`+4.79`) | **`+0.00 pts`** |

### 4.1 Official Unmodified `tau2-bench` Leaderboard Evaluation (`SigAI-9B-OPD`, `gpt-4.1-2025-04-14`)

We exported our winning continual checkpoint (`Stage 2 Retail Step 10`) into standalone BF16 weights (`SigAI-9B-OPD`), served it via standard `vllm serve` (`--tool-call-parser qwen3_coder --reasoning-parser qwen3`, `temperature=0.6`, `top_p=0.95`, `presence_penalty=1.5`, `max_tokens=8192`), and executed the **unmodified official `tau2 run` CLI** (`tau2-bench v2.0.0`, commit `c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4`, `gpt-4.1-2025-04-14` user simulator, `4` trials/task across all `278` official `base`-split tasks = `1,111` valid simulations + `1` Retail `infrastructure_error` excluded). **Task Version Provenance:** English `text` language-pack binding (`language="en"`, `mode="text"`, `scenario_mode="pack"`, `task_split_name="base"`, `pack_revision="voice-v2-entity-order-v5-schema3-textneutral-voiceclauses"`, `pack_sha256="6453ef2c..."`, `domain_tools_version="speech-identity-v1"`, `runtime_rules_version="regional-tools-v1"`, `prompt_version="language-runtime-v8"`, `guideline_template_version="language-guidelines-v4"`, semantic communicate scorer `gpt-5.5` / `communicate-semantic-v1`): Airline `domain_revision="voice-v2-frozen50-v1"` (`tasks_sha256="914362b6..."`), Retail `domain_revision="voice-v2-frozen50-v1"` (`tasks_sha256="2ba1277c..."`), Telecom `domain_revision="voice-v2-normal-auth-frozen50-v1"` (`tasks_sha256="8c3b56e2..."`). Table 3 reports both the official full `base`-split metrics (submitted in [PR #858](https://github.com/sierra-research/tau2-bench/pull/858)) and the strictly unseen locked `test`-split breakdown.

| Domain | Tasks × Trials | Infra Errors (Excl.) | Official `pass^1` | `pass^2` | `pass^3` | `pass^4` | Strictly Unseen `test` `pass^1` (`pass^3` / `pass^4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Airline** | `50 × 4` (`200`) | `0` | **`82.50%`** | `73.00%` | `66.50%` | **`62.00%`** | **`82.50%`** (`65.00%` / `60.00%`) *(seen train: `82.50%`)* |
| **Retail** | `114 × 4` (`455` valid) | `1` *(task 60, trial 1)* | **`82.24%`** | `71.93%` | `65.13%` | `—` *(N/A, `min_k=3`)* | **`85.62%`** (`71.25%` / `—`) *(seen train: `80.41%`)* |
| **Telecom** *(100% 0-shot!)* | `114 × 4` (`456`) | `0` | **`99.12%`** | `98.25%` | `97.37%` | **`96.49%`** | **`98.12%`** (`94.38%` / `92.50%`) *(0-shot: `99.66%`)* |
| **3-Domain Macro Avg** | **`278 × 4` (`1,111` valid)** | **`1 / 1,112`** | **`87.95%`** | **`81.06%`** | **`76.33%`** | `—` *(Retail `pass^4` N/A)* | **`88.75%`** (`76.88%` `pass^3`) |

**Key Takeaways from Official `gpt-4.1-2025-04-14` Evaluation:**
- **Zero Overfitting to Training Splits:** On both domains that saw official training tasks, `SigAI-9B-OPD` matched or outperformed on the strictly unseen locked holdout test split (`82.50%` unseen vs. `82.50%` seen on Airline; `85.62%` unseen vs. `80.41%` seen on Retail), yielding an **`88.75%` unseen-test macro average** (`+0.80 pts` *above* the full `base`-split average `87.95%`).
- **Near-Perfect Zero-Shot Dual-Control Transfer:** Despite receiving **zero** Telecom training tasks in Stage 1 or Stage 2, `SigAI-9B-OPD` solved **`452 / 456` (`99.12%` `pass^1`, `96.49%` `pass^4`)** official `gpt-4.1-2025-04-14` Telecom simulations with `0` infrastructure errors.
- **Infrastructure Error Handling (`Retail task_id=60, trial=1`):** Excluding the single `infrastructure_error` simulation leaves `455` valid Retail simulations across all `114` tasks (with `task_id=60` passing `3/3` valid trials). Because `min_k = 3 < 4`, Retail `pass^4` is unsupported and set to `null` in `submission.json`.
- **Critical `vllm serve` Decoding Lesson (`presence_penalty = 1.5`):** Under greedy decoding (`temperature = 0.0, max_tokens = 4096`) without our internal `think_budget_capper`, Qwen3.5 entered occasional `<think>` repetition spirals that exhausted `max_tokens` inside `reasoning_content` and returned empty `content = None, tool_calls = None` (`62 / 1,112` `INFRASTRUCTURE_ERROR` crashes in an initial v1 run, dragging Airline down to `70.50%`). Switching to Qwen3.5's official recommended thinking-mode sampling (`temperature = 0.6, top_p = 0.95, presence_penalty = 1.5, max_tokens = 8192`) eliminated `<think>` truncation crashes (`0` infra errors on Airline and Telecom, `1` on Retail) and lifted official Airline from `70.50% → 82.50%` (`+12.0 pts`).

### Key Findings (Continual Learning & BWT)

1. **Zero Catastrophic Forgetting — Positive Backward Transfer (`+1.25 pts`):**
   Frozen-Adapter Schulman $k_3$ Reverse-KL Replay (`replay_kl_weight = 0.75`) held `rep_kl` tightly inside `0.0001 – 0.0006` across all 20 Stage 2 steps. At Step 10, Airline **improved** from `78.12% → 79.38%` (`+5.63 pts` over Base, `+1.25 pts` positive BWT, `0/160` `max_turns`, `0.0%` empty `<think>`), and at Step 20 retained exact `78.12%` (`+0.00 pts` BWT).
2. **Strong Cross-Domain Positive Forward Transfer (`+13.12 pts` Zero-Shot Retail):**
   Training Stage 1 exclusively on Airline (curing empty `<think>` from `32–45% → 0.0–1.9%` and reinforcing policy-verified tool lookup & confirmation discipline) raised **zero-shot Retail** from **`76.88% → 90.00%` (`+13.12 pts`)** and `pass^4` from **`50.0% → 80.0%` (`+30.0 pts`)**, while Stage 2 simultaneously pushed **zero-shot Telecom** from **`96.88% → 98.12%` (Step 10) → `98.75%` (Step 20, `pass^4 = 95.0%`, `158/160` passing)**.
3. **Competitive Single-GPU 9B Performance:**
   On the official unmodified `tau2-bench` (`gpt-4.1-2025-04-14`) benchmark, our 9B `SigAI-9B-OPD` reaches **`82.50%` Airline**, **`82.24%` Retail**, and **`99.12%` zero-shot Telecom** (**`87.95%` 3-domain macro `pass^1`**, **`76.33%` `pass^3`**) on a single Colab GPU — demonstrating that small open-weight reasoning models can approach frontier multi-domain agent reliability via verified continual RL and reverse-KL replay.
4. **Harness & Reasoning Health Across All 1,440 Holdout Episodes:**
   `0 / 1,440` `context_limit` crashes; `0.0% – 3.7%` empty `<think>` across all 3 domains (`1,518–1,562c` Airline, `790–810c` Retail, `616–629c` Telecom); `0/160` `max_turns` on both Airline and Telecom at Stage 2 Step 10.

---

## 5. Ablations, Failure Forensics & Engineering Lessons

### 5.1 Stage 1 Airline Evolution (`v7 → v8 → v9 → v10`)

| Version | Key Intervention | Airline `pass@1` | `pass^8` | `max_turns` | Empty `<think>` | Root Lesson |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Base** | Unmodified `Qwen/Qwen3.5-9B` | `73.75%` | `50.0%` | `1/160` | `32.2%` | High reasoning variance; frequent shortcutting |
| **v8 (Step 15)** | Direct Dr.GRPO (`dr_grpo_length_unbiased`, `positive_sft_weight=0`) | `77.50%` | `60.0%` | `1/160` | `~30%` | Proved RL works, but couldn't cure base empty `<think>` |
| **v9 (Step 10/15)** | Expanded synthetic data without full compliance & loop guards | `65.0–71.25%` | `45.0%` | `11–18/160` | `>50%` | Exposed **6 interacting bugs** (3 data + 3 RL/harness) |
| **v10 Self-SFT** | On-Policy `Qwen3.5-9B` Self-SFT + Layer-5 Validator (Stage 1A) | `73.75%` | `50.0%` | `0/160` | **`0.0%`** | Cured empty `<think>` cleanly with zero regression |
| **v10 GRPO (`best`)** | All 6 `v9` fixes + Merged-Ref Dr.GRPO (Stage 1B) | **`78.12%`** | `55.0%` | **`0/160`** | **`0.0%`** | New Stage 1 peak; `33.3%` synth = `33.3%` official all-pass |

Forensic analysis of `v9`'s regression to `71.25%` (`11–18/160` silent `A→B→A→B` tool-spam loops) isolated six distinct root causes — all fixed permanently in `v10`:
1. **16 ambiguous multi-credit-card synthetic prompts** lacking `last_four`/brand disambiguation;
2. **10 past-dated (`< 2024-05-15`) cancelled flights** misdescribed as `"upcoming"`;
3. **20 context-bloated `6–10`-reservation synthetic tasks** hitting `context_limit` and penalizing long `<think>`;
4. **No duplicate-read loop guard** (fixed via repeat detection + post-mutation reset in `env_wrapper.py` and `penalty_max_turns_loop = 0.25`);
5. **`skip_all_pass_groups` gradient amplification** (dividing by `n_domain_active` amplified 1-active-task batches by `6×`; fixed by `max(n_domain_active, total_batch_rollouts)`);
6. **Empty-`<think>` hint wins** outranking `<think>`-intact wins on turn count (fixed by `_rank_hint_win()`).

### 5.2 Telecom Dual-Control Forensics (`30.6% → 59.2% → 96.9%`)

Benchmarking Base `Qwen/Qwen3.5-9B` against published Telecom expectations (`83–95%`) exposed **four major harness bugs** that would otherwise have silently ruined Stage 2 evaluation:
1. **Missing `RewardType.ACTION` grading:** 20 SIM-lock transfer tasks begin with `assert_service_status("no_service") == True` and grade strictly on `transfer_to_human_agents`; without `Action.compare_with_tool_call()`, zero-action rollouts falsely scored `1.0`.
2. **Missing `env.sync_tools()` after tool execution:** Official `TelecomEnvironment` synchronizes backend mutations (`refuel_data`, `enable_roaming`, `resume_line`, `send_payment_request`) into `user_tools.db.surroundings` *only* via `sync_tools()`. Without it, only **`73/212 (34.4%)`** of official Telecom tasks could pass even under perfect oracle gold actions; adding `sync_tools()` raised oracle replay to **`212/212 (100.0%)`** and jumped Base Telecom from **`30.6% → 59.2%`**.
3. **User-simulator history poisoning (`42/51 = 82.4%` of remaining failures!):** Recording rewritten prose (`[Called device tools: run_speed_test({})]`) in `user_sim`'s model history caused `gemini-3.8-flash` to imitate that literal bracket prose instead of emitting `<user_tool_call>{...}</user_tool_call>`, silently skipping phone tool calls. Storing canonical `<user_tool_call>` tags in history eliminated the bug completely.
4. **Premature `###STOP###` on transfer requests (`7/51` failures):** Clarifying `user_sys_prompt` not to emit `###STOP###` while requesting a transfer raised Base Telecom to **`96.88%`** (`5×` faster runtime, `0` user-tool errors).

### 5.3 Retail Context Window & Small-Pool Overfitting Analysis

- **40k Context Window:** Under `24,576` tokens, multi-order / multi-product Retail tasks (`5–8` `get_order_details` + `3–5` multi-variant `get_product_details`) crashed on `context_limit`. Raising `max_seq_len` to `40,960` (well within `Qwen3.5-9B`'s native `262k` context) eliminated `context_limit` completely (`0/1,440`) and brought Base Retail to **`76.88%`** (matching published `71.5–77.9%`).
- **Gold-Replay Error Handling:** Official `tau2` Retail golden trajectories contain read-only probes (`get_product_details`) that raise `ValueError("Product not found")`; matching `EnvironmentEvaluator`'s per-action `try/except` raised live oracle gold replay to **`74/74 (100.0%)`**.
- **Why Retail Dipped Slightly From Step 0 (`90.0%`) → Step 10 (`88.75%`) → Step 20 (`85.0%`):** Because `Stage 1` already transferred to `90.0%` Retail (`97.9%` dev) and official Retail training had only `62` tasks (with zero synthetic expansion), adaptive curriculum downweighted `42.5%` all-pass groups and repeatedly drilled the same ~10–15 hardest official tasks in Steps 10–20 (`wrong_db` on the 40-task holdout crept from `13 → 14 → 19` while the 12-task dev probe saturated at `100.0%`). **Step 10** emerged as the clean continual sweet spot (`88.75%` 3-domain macro, `+1.25 pts` Airline BWT).

---

## 6. Limitations & Future Work

1. **Training-Split Transparency:** Stage 1 trained on `30/50` official Airline `train` tasks (+`121` verified synthetic tasks) and Stage 2 trained on `74/114` official Retail `train` tasks, while Telecom received `0/114` training tasks (`100%` zero-shot). While our official `gpt-4.1-2025-04-14` evaluation confirms zero overfitting (`88.75%` macro on the strictly unseen locked holdout test split vs. `87.95%` on the full `base` split), future iterations can evaluate pure-synthetic Stage 1 + Stage 2 training with `0` official tasks across all three domains.
2. **Scaling Retail Beyond `85%–90%`:** Applying our Layer-4 + Layer-5 verified synthetic generator to Retail (specifically targeting multi-item exchanges/returns and `modify_pending_order_payment`, which has `0` official train tasks) is the clear next lever to prevent small-pool overfitting past Step 10.
3. **Continual Stage 3 Expansion:** Extending Frozen-Adapter Reverse-KL Replay to a third sequential stage (e.g., `Airline → Retail → Banking/Knowledge`) using multi-adapter replay anchors is a natural next step.

---

## 7. Reproducing the Official `taubench.com` Leaderboard Submission (PR #858)

Our official submission (`sigai-9b-opd_sigai_2026-12-13`) is live at [`sierra-research/tau2-bench` PR #858](https://github.com/sierra-research/tau2-bench/pull/858) with all `1,112` verified trajectories hosted as a GitHub Release asset (`sigai-9b-opd_trajectories_v3.zip`). To reproduce the official `gpt-4.1-2025-04-14` evaluation:

1. **Export a standalone merged BF16 HuggingFace checkpoint** combining `/content/sft_merged_qwen35_9b_v10` + `stage2_retail_qwen35_9b_v10/step_0010`:
   ```bash
   python scripts/export_merged_model.py \
     --base-model /content/sft_merged_qwen35_9b_v10 \
     --adapter /content/drive/MyDrive/tau2_opd/checkpoints/stage2_retail_qwen35_9b_v10/step_0010 \
     --output-dir /content/tau2_qwen35_9b_continual_v10_s10
   ```
2. **Serve the merged model via OpenAI-compatible vLLM endpoint** (either from your local export or directly from Hugging Face [`sigaiorg/SigAI-9B-OPD`](https://huggingface.co/sigaiorg/SigAI-9B-OPD)):
   ```bash
   vllm serve sigaiorg/SigAI-9B-OPD \
     --served-model-name SigAI-9B-OPD \
     --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.88 \
     --enable-prefix-caching --enable-auto-tool-choice \
     --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
     --trust-remote-code --port 8000
   ```
   *(On Blackwell `sm120` hosts with older NVIDIA drivers, add `--attention-config.backend TRITON_ATTN`.)*
3. **Run the official `tau2` CLI across all 3 domains (`4` trials each) and verify:**
   ```bash
   AGENT_ARGS='{"api_base":"http://localhost:8000/v1","api_key":"EMPTY","temperature":0.6,"top_p":0.95,"presence_penalty":1.5,"max_tokens":8192}'
   for dom in airline retail telecom; do
     conc=$([ "$dom" = "telecom" ] && echo 4 || echo 6)
     tau2 run --domain "$dom" --num-trials 4 \
       --agent-llm openai/SigAI-9B-OPD --agent-llm-args "$AGENT_ARGS" \
       --user-llm gpt-4.1-2025-04-14 --user-llm-args '{"num_retries":10}' \
       --max-concurrency "$conc" --save-to "sigai_9b_opd_${dom}" --auto-resume
   done
   tau2 submit verify-trajs data/simulations/sigai_9b_opd_*/results.json
   tau2 submit validate dist/sigai-9b-opd_sigai_2026-12-13
   ```
