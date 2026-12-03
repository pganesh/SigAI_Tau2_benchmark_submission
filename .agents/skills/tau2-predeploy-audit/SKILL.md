---
name: tau2-predeploy-audit
description: >-
  Run the end-to-end pre-deploy audit, Layer-4 synthetic solvability verification,
  post-run task_diagnostics failure-to-data audit, unit tests, and Colab bundle
  packaging for tau2-opd-continual (Airline and Telecom stages). Use before
  building a Colab zip bundle, after modifying data_gen.py/trainer.py/configs,
  or after receiving logs from a Colab training run.
---

# tau2-opd-continual Pre-Deploy & Post-Run Audit Runbook

## 1. Post-Run Failure-to-Data Audit (Run First After Any Colab Run)
Inspect `task_diagnostics.jsonl` alongside the current training dataset:

```bash
TAU2_DATA_DIR=.tools/tau2_data .venv/bin/python scripts/audit_dataset_coverage.py \
  --domain airline \
  --input data/airline_synth_only_train.json \
  --diagnostics /path/to/task_diagnostics.jsonl
```

Check for:
- **Synthetic all-pass rate `> 35%`** (dataset too easy → add harder slots / curriculum).
- **Harness regressions `> 2%`** (`max_turns_loop`, `context_limit`, `missing_close_think`).
- **Top dev/train failure categories** (`premature_transfer`, `wrong_db_mutation`, `wrong_db_args`, `communicate_info_only`) missing targeted synthetic slots.

## 2. Generate & Layer-4 Verify Pure-Synthetic Data (When Updating `data_gen.py`)
1. Dry-run Python DB verification across all scenario slots before spending Gemini tokens.
2. Generate pure-synthetic tasks (excluding ALL 50 official Airline tasks/users/reservations):
   ```bash
   TAU2_DATA_DIR=.tools/tau2_data .venv/bin/python scripts/run_data_gen.py \
     --output-dir data --airline-synthetic 300 --pure-synthetic --exclude-all-official \
     --hard-schedule --output-filename airline_synth_only_train.json \
     --generator-model gemini-3.8-flash --concurrency 16 --thinking-level low \
     --overwrite-airline-synthetic --skip-telecom
   ```
3. Run Layer-4 end-to-end frontier solvability filter and prune any unsolvable/ambiguous tasks:
   ```bash
   TAU2_DATA_DIR=.tools/tau2_data .venv/bin/python scripts/verify_synthetic_solvability.py \
     --input data/airline_synth_only_train.json \
     --holdout-ids data/holdout_ids.json \
     --audit-out data/airline_synthetic_solvability_audit.json \
     --max-concurrency 16 --prune-in-place
   ```

## 3. Strict Pre-Deploy Coverage, Per-Record Compliance Audit & Unit Tests
```bash
TAU2_DATA_DIR=.tools/tau2_data .venv/bin/python scripts/audit_dataset_coverage.py \
  --domain airline --input data/airline_train_hard_v9.json --strict
PYTHONPATH=src .venv/bin/pytest -v
```
Verify **every** synthetic record passes the automated per-record compliance audit built into `audit_dataset_coverage.py` (and spot-check generated Goal-Only & multi-payment records directly):
- Zero raw `payment_id`s, target `HAT###` flight numbers, `communicate_info` answers, or Turn-1 implicit workaround leaks (`upgrade`/`cabin`/`economy`/`cancel`/`rebook`/`insurance`/`bags` in `reason_for_call`).
- Zero ambiguous multi-gift-card / multi-certificate payment splits or single-method gift-card updates (explicit `"largest balance first"` / `"all of your gift cards"` tie-breaking whenever `>=2` gift cards exist).
- Zero RL/rubric meta-language (`"proactively suggests"`, `"merely says"`, `"without offering a solution"`).
- Zero brittle Turn-1 instant-quit on mutating tasks (must allow a 1-turn nudge or official conditional fallback).
- Concise, natural official-style `reason_for_call` + persona diversity.

For Stage 2 Telecom, also run `--domain telecom --input data/telecom_train_augmented.json` and check fault-depth (`>=6` actions) and issue-category balance.

## 4. Rebuild & Verify Colab Bundle
Package `tau2_opd/data/` (`holdout_ids.json`, `airline_synth_only_train.json`, `airline_sft_trajectories.jsonl`, `telecom_train_augmented.json`) and `tau2_opd/repo/` (excluding `.env`, `.venv/`, `.tools/`, `__pycache__/`, and `*audit*.json`) into `dist/tau2_opd_colab_bundle.zip`. Verify zero secrets and `assert_no_holdout_leakage()` on both domains before notifying the user.
