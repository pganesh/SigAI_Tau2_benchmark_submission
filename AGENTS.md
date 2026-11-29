# tau2-opd-continual Workspace Rules

## Mandatory 3-Gate Pre-Deploy Audit
Before generating a Colab deployment bundle or starting a new training stage (Airline or Telecom), ALL three gates must pass:

1. **Gate 1 — Harness Health:** Confirm zero preventable `max_turns`, `context_limit`, `missing_</think>`, and ungrounded/telepathic hint wins (`is_hint_win_grounded`).
2. **Gate 2 — Domain Policy, Tool & DB Coverage:** Never treat harness fixes or frontier solvability alone as proof that training data is complete. Run `scripts/audit_dataset_coverage.py --domain <domain> --input <train_json> --strict` against the live `tau2` `Environment` (`env.policy`, `env.get_tools()`, `env.tools.db`, and official train split only — never test). Every official mutating tool and major DB structural slice (multi-leg/round-trip, multi-reservation users, flight statuses, partially-flown itineraries, `communicate_info`, refusals, pivot/partial-refusal; or Telecom fault depths & issue categories) must be explicitly accounted for.
3. **Gate 3 — Solvability & Failure-to-Data Closure:**
   - All newly generated synthetic tasks must pass Layer-4 end-to-end frontier verification (`scripts/verify_synthetic_solvability.py --prune-in-place`) to exact final DB hash (`reward = 1.0`).
   - After every Colab training run, run `scripts/audit_dataset_coverage.py --diagnostics <task_diagnostics.jsonl>` before planning the next version. Flag and fix any `>35%` synthetic `4/4` all-pass waste or top uncovered dev/train failure category.

## Scientific & Packaging Invariants
- **Zero holdout leakage:** Never inspect, sample, or copy locked official test task IDs, test users, or test reservations during data generation or auditing. Always verify with `assert_no_holdout_leakage()`.
- **On-policy black-box learning:** Keep training on-policy (Hint-Guided Verified Self-Distillation + Dr.GRPO; `correction_sft_weight: 0.0`, `opsd_weight: 0.0`). Critic guidance must state policy rules only — never leak task-specific reservation IDs, flight numbers, user IDs, or exact answers.
- **Colab bundle hygiene:** `dist/tau2_opd_colab_bundle.zip` must use the `tau2_opd/data/` + `tau2_opd/repo/` layout and strictly exclude `.env`, `.venv/`, `.tools/`, `__pycache__/`, and audit JSONs.
- **Dual-checkpoint evaluation:** Always save and evaluate both `best/` (`airline_frozen`) and `final_student` on the locked holdout split, and remind the user to archive old Drive checkpoints before a fresh run.
