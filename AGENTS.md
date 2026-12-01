# tau2-opd-continual Workspace Rules

## Mandatory 3-Gate Pre-Deploy Audit
Before generating a Colab deployment bundle or starting a new training stage (Airline or Telecom), ALL three gates must pass:

1. **Gate 1 — Harness Health:** Confirm zero preventable `max_turns`, `context_limit`, `missing_</think>`, and ungrounded/telepathic hint wins (`is_hint_win_grounded`).
2. **Gate 2 — Domain Policy, Tool & DB Coverage:** Never treat harness fixes or frontier solvability alone as proof that training data is complete. Run `scripts/audit_dataset_coverage.py --domain <domain> --input <train_json> --strict` against the live `tau2` `Environment` (`env.policy`, `env.get_tools()`, `env.tools.db`, and official train split only — never test). Every official mutating tool and major DB structural slice (multi-leg/round-trip, multi-reservation users, flight statuses, partially-flown itineraries, `communicate_info`, refusals, pivot/partial-refusal; or Telecom fault depths & issue categories) must be explicitly accounted for.
3. **Gate 3 — Solvability & Failure-to-Data Closure:**
   - All newly generated synthetic tasks must pass Layer-4 end-to-end frontier verification (`scripts/verify_synthetic_solvability.py --prune-in-place`) to exact final DB hash (`reward = 1.0`).
   - After every Colab training run, run `scripts/audit_dataset_coverage.py --diagnostics <task_diagnostics.jsonl>` before planning the next version. Flag and fix any `>35%` synthetic all-pass waste or top uncovered dev/train failure category.

## Scientific & Packaging Invariants
- **Zero holdout leakage:** Never inspect, sample, or copy locked official test task IDs, test users, or test reservations during data generation or auditing. For Airline pure-synthetic training (`data/airline_synth_only_train.json` + `data/airline_sft_trajectories.jsonl`), maintain strict zero overlap with all 50 official Airline tasks/users/reservations. Always verify with `assert_no_holdout_leakage()`.
- **2-Stage Post-Training Architecture (`Qwen/Qwen3.5-9B`):**
  1. **Step 1 — Cold-Start Verified SFT + Merge (`scripts/train_sft.py`):** Train a Rank-64 LoRA on execution-verified (`reward == 1.0`) pure-synthetic trajectories (`data/airline_sft_trajectories.jsonl`) with assistant-only masking and soft `<think>` weighting, then merge LoRA into clean BF16 weights before RL.
  2. **Step 2 — High-Signal Shaped Dr.GRPO (`scripts/train.py`):** Anchor `kl_ref` to the **merged post-SFT checkpoint** (never the unaligned base model), run `G=8` rollouts/task on pure-synthetic tasks with `skip_all_pass_groups: true`, deterministic verifier shaping penalties, and grounded policy-rule-only critic hints on `0/8` failures (never leaking reservation IDs, flight numbers, user IDs, or exact answers).
- **Colab bundle hygiene:** `dist/tau2_opd_colab_bundle.zip` must use the `tau2_opd/data/` + `tau2_opd/repo/` layout and strictly exclude `.env`, `.venv/`, `.tools/`, `__pycache__/`, and `*audit*.json`.
- **Multi-checkpoint evaluation:** Always evaluate `SFT-Only`, `GRPO best/` (`airline_frozen`), and `GRPO final_student` on the locked 20-task official holdout split (apples-to-apples vs. `Base Qwen3.5-9B`), with optional `--eval-all-official` for full 50-task Airline benchmarking. Remind the user to archive old Drive checkpoints before a fresh run.
