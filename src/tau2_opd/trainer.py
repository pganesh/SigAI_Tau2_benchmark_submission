"""4-phase single-GPU continual OPD+GRPO trainer with Google Drive auto-resume.

One training step on 1x 80GB Colab (A100/H100):
  Phase A (vLLM awake):
    - Roll out B_domain x G trajectories in the active domain (Airline or Telecom).
    - In Stage 2, also roll out B_replay x G_replay trajectories on Airline replay tasks.
    - Put vLLM into sleep(level=2) to release VRAM cleanly.
  Phase B (Async CPU/Network):
    - Call `gemini-4-neon` critic ONLY on failed active-domain rollouts (reward == 0).
    - Zero critic API calls on passing rollouts and zero calls on Stage-2 Airline replay!
  Phase C (PyTorch no_grad, single Qwen3-14B bf16 in VRAM):
    - Failed active-domain rollouts: disable student adapter (base/EMA self-teacher) and
      compute chunked logprobs on the privileged critique-augmented sequence.
    - Reference KL logprobs: base model (or Stage-1 init) on student sequence.
    - Stage-2 Airline replay rollouts: activate `airline_frozen` LoRA (~150MB) on the
      exact same base weights and compute chunked logprobs on Airline replay rollouts.
  Phase D (PyTorch student LoRA backward, gradient accumulation):
    - Activate `student` LoRA.
    - Backprop Hybrid OPSD + Dr.GRPO loss on active-domain rollouts.
    - Backprop Schulman k3 reverse-KL loss on Stage-2 Airline replay rollouts.
    - Step 8-bit AdamW, save hot-swap LoRA, wake vLLM, checkpoint to Drive every N steps.
"""

from __future__ import annotations

import asyncio
import gc
import json
import math
import random
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import TrainConfig
from .critic import CritiqueResult, FrontierCritic, preflight_gemini_check
from .data_gen import assert_no_holdout_leakage, load_tasks_json
from .env_wrapper import EpisodeResult, Tau2DomainRunner
from .losses import (
    assert_no_vision_trainable_params,
    compute_chunked_token_logprobs,
    compute_dapo_clipped_loss,
    compute_dr_grpo_group_advantages,
    compute_hybrid_token_advantages,
    compute_replay_reverse_kl_loss,
    compute_shaped_episode_reward,
    load_text_model_and_tokenizer,
    should_skip_group_for_all_pass,
)
from .masking import (
    build_masked_trajectory,
    build_privileged_teacher_pair,
)
from .rollout_vllm import VLLMRolloutManager


_MUTATING_TOOLS = {
    "book_reservation",
    "cancel_reservation",
    "update_reservation_flights",
    "update_reservation_passengers",
    "update_reservation_baggages",
    "send_certificate",
    "refuel_data",
    "resume_line",
    "suspend_line",
    "enable_roaming",
    "disable_roaming",
    "send_payment_request",
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
}


def episode_missing_close_think_count(ep: EpisodeResult) -> Tuple[int, int]:
    """Return (missing_close_think_turns, total_assistant_turns) for an episode."""
    missing = 0
    total = 0
    for t in ep.turns:
        if t.role == "assistant":
            total += 1
            if "<think>" in t.content and "</think>" not in t.content:
                missing += 1
    return missing, total


def episode_forced_close_think_count(ep: EpisodeResult) -> Tuple[int, int]:
    """Return (forced_close_think_turns, total_assistant_turns) for an episode."""
    forced = 0
    total = 0
    for t in ep.turns:
        if t.role == "assistant":
            total += 1
            if bool(getattr(t, "forced_close_think", False)):
                forced += 1
    return forced, total


_THINK_CONTENT_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL)


def episode_think_stats(ep: EpisodeResult) -> Tuple[int, int, int]:
    """Return (empty_think_turns, total_think_chars, total_assistant_turns) for `<think>` monitoring."""
    empty = 0
    total_chars = 0
    total = 0
    for t in ep.turns:
        if t.role != "assistant":
            continue
        total += 1
        m = _THINK_CONTENT_RE.search(str(t.content or ""))
        if m:
            inner = m.group(1).strip()
            total_chars += len(inner)
            if not inner:
                empty += 1
    return empty, total_chars, total


def task_has_mutating_action(task: Dict[str, Any]) -> bool:
    """Return True if task's ground-truth evaluation_criteria includes any mutating tool."""
    ec = task.get("evaluation_criteria") or {}
    actions = ec.get("actions") or task.get("expected_actions") or []
    return any(str(a.get("name", "")) in _MUTATING_TOOLS for a in actions)


def _task_bracket_category(task: Dict[str, Any]) -> Optional[str]:
    m = re.match(r"^\[([^\]]+)\]", str(task.get("id", "")))
    return m.group(1) if m else None


def select_stratified_dev(
    tasks_all: Sequence[Dict[str, Any]],
    n_dev: int,
    seed: int = 12345,
    target_nonmut_ratio: float = 0.50,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically select a mutation/non-mutation (+ Telecom category) stratified dev split."""
    if n_dev <= 0 or len(tasks_all) <= 8:
        return [], list(tasks_all)
    n_dev = min(n_dev, len(tasks_all) - 8)
    dev_rng = random.Random(seed)
    mut_idx = [i for i, t in enumerate(tasks_all) if task_has_mutating_action(t)]
    non_idx = [i for i, t in enumerate(tasks_all) if not task_has_mutating_action(t)]

    # Keep at least 4 tasks of each bucket in train whenever available
    max_mut_dev = max(0, len(mut_idx) - 4) if len(mut_idx) > 4 else len(mut_idx) // 2
    max_non_dev = max(0, len(non_idx) - 4) if len(non_idx) > 4 else len(non_idx) // 2
    want_non = round(n_dev * max(0.0, min(1.0, float(target_nonmut_ratio))))
    target_non = min(want_non, max_non_dev)
    target_mut = min(n_dev - target_non, max_mut_dev)
    if target_mut + target_non < n_dev:
        rem = n_dev - (target_mut + target_non)
        extra_mut = min(rem, max(0, max_mut_dev - target_mut))
        target_mut += extra_mut
        rem -= extra_mut
        target_non += min(rem, max(0, max_non_dev - target_non))

    # If tasks have bracketed domain categories (e.g. Telecom [service_issue]/[mms_issue]/[mobile_data_issue]),
    # sample proportionally across categories within each mut/nonmut bucket so rare categories (service_issue)
    # are always represented in the dev probe. Airline tasks (no bracket prefixes) keep exact legacy sampling.
    cats_present = {c for t in tasks_all if (c := _task_bracket_category(t)) is not None}
    if len(cats_present) >= 2:
        def _sample_cat_balanced(pool_indices: List[int], k: int) -> set[int]:
            if k <= 0 or not pool_indices:
                return set()
            by_cat: Dict[str, List[int]] = {}
            for idx in pool_indices:
                cat = _task_bracket_category(tasks_all[idx]) or "other"
                by_cat.setdefault(cat, []).append(idx)
            for lst in by_cat.values():
                dev_rng.shuffle(lst)
            picked: set[int] = set()
            # 1. Guarantee >=1 task from every category present in this bucket (rarest first)
            for cat in sorted(by_cat.keys(), key=lambda c: (len(by_cat[c]), c)):
                if len(picked) < k and by_cat[cat]:
                    picked.add(by_cat[cat].pop())
            # 2. Fill remaining proportionally to category sizes
            rem_cats = sorted(by_cat.keys(), key=lambda c: (-len(by_cat[c]), c))
            while len(picked) < k and any(by_cat.values()):
                for cat in rem_cats:
                    if len(picked) < k and by_cat[cat]:
                        picked.add(by_cat[cat].pop())
            return picked

        chosen_mut = _sample_cat_balanced(mut_idx, target_mut)
        chosen_non = _sample_cat_balanced(non_idx, target_non)
    else:
        chosen_mut = set(dev_rng.sample(mut_idx, k=target_mut)) if target_mut > 0 else set()
        chosen_non = set(dev_rng.sample(non_idx, k=target_non)) if target_non > 0 else set()

    dev_indices = chosen_mut | chosen_non
    if len(dev_indices) < n_dev:
        leftover = [i for i in range(len(tasks_all)) if i not in dev_indices]
        dev_indices |= set(dev_rng.sample(leftover, k=min(n_dev - len(dev_indices), len(leftover))))

    dev_tasks = [tasks_all[i] for i in sorted(dev_indices)]
    train_tasks = [tasks_all[i] for i in range(len(tasks_all)) if i not in dev_indices]
    return dev_tasks, train_tasks


def select_stratified_official_dev(
    official_all: Sequence[Dict[str, Any]],
    n_dev: int,
    seed: int = 12345,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically select a 50/50 mutation/non-mutation stratified official dev split."""
    return select_stratified_dev(
        official_all, n_dev=n_dev, seed=seed, target_nonmut_ratio=0.50
    )


def is_hint_win_grounded(ep: EpisodeResult) -> bool:
    """Verify a hint-guided winning episode didn't use leaked IDs without looking them up.

    Prevents self-distilling "telepathic" trajectories where the model skips lookup tools
    (e.g., cancelling a reservation ID named in a critic hint without calling
    `get_reservation_details`, or booking a flight number never returned by a search tool).
    """
    observed_chunks: List[str] = []
    inspected_reservations: set[str] = set()
    inspected_orders: set[str] = set()
    for turn in ep.turns:
        if turn.role in ("user", "tool", "user_tool_result"):
            observed_chunks.append(str(turn.content))
            continue
        if turn.role != "assistant" or not turn.tool_calls:
            continue
        observed_text = "\n".join(observed_chunks)
        for call in turn.tool_calls:
            name = str(call.get("name", ""))
            args = call.get("arguments") or {}
            if not isinstance(args, dict):
                continue
            if name == "get_reservation_details":
                rid = str(args.get("reservation_id", "")).strip()
                if rid:
                    inspected_reservations.add(rid)
                continue
            if name == "get_order_details":
                oid = str(args.get("order_id", "")).strip()
                if oid:
                    inspected_orders.add(oid)
                continue
            if name not in _MUTATING_TOOLS:
                continue
            # Mutating an existing reservation requires inspecting it first
            if name in (
                "cancel_reservation",
                "update_reservation_flights",
                "update_reservation_baggages",
                "update_reservation_passengers",
            ):
                rid = str(args.get("reservation_id", "")).strip()
                if rid and rid not in inspected_reservations:
                    return False
            # Mutating an existing Retail order requires inspecting it first
            if name in (
                "cancel_pending_order",
                "exchange_delivered_order_items",
                "modify_pending_order_address",
                "modify_pending_order_items",
                "modify_pending_order_payment",
                "return_delivered_order_items",
            ):
                oid = str(args.get("order_id", "")).strip()
                if oid and oid not in inspected_orders:
                    return False
            # Any IDs/flight numbers passed to mutating tools must be grounded in prior context
            for id_key in (
                "reservation_id",
                "user_id",
                "payment_id",
                "payment_method_id",
                "order_id",
                "customer_id",
                "line_id",
                "bill_id",
            ):
                val = str(args.get(id_key, "")).strip()
                if val and val not in observed_text:
                    return False
            for list_key in ("item_ids", "new_item_ids"):
                for iid in args.get(list_key) or []:
                    s_iid = str(iid).strip()
                    if s_iid and s_iid not in observed_text:
                        return False
            for pay in args.get("payment_methods") or []:
                if isinstance(pay, dict):
                    pid = str(pay.get("payment_id", "")).strip()
                    if pid and pid not in observed_text:
                        return False
            for fl in args.get("flights") or []:
                if isinstance(fl, dict):
                    fnum = str(fl.get("flight_number", "")).strip()
                    if fnum and fnum not in observed_text:
                        return False
    return True


def classify_episode_failure(ep: EpisodeResult) -> str:
    """Deterministic root-cause category for any episode (zero API calls)."""
    if ep.reward > 0.5:
        return "pass"
    if ep.terminated_reason == "user_sim_api_error":
        return "user_sim_api_error"
    if ep.terminated_reason == "context_limit":
        return "context_limit"
    if ep.terminated_reason == "max_turns":
        return "max_turns_loop"
    miss_think, _ = episode_missing_close_think_count(ep)
    if miss_think > 0:
        return "missing_close_think"

    expected_names = [str(a.get("name", "")) for a in (ep.expected_actions or [])]
    details = ep.eval_details or {}
    exec_names = [
        str(a.get("name", "")) for a in (details.get("executed_actions") or [])
    ]
    if (
        ep.terminated_reason == "agent_transfer"
        and "transfer_to_human_agents" not in expected_names
    ):
        return "premature_transfer"

    db_match = details.get("db_match")
    missing_comm = details.get("missing_communicate_info") or []
    if db_match is True and missing_comm:
        return "communicate_info_only"
    if db_match is True and details.get("nl_assertions_match") is False:
        return "nl_assertion_only"
    if db_match is False:
        exec_mut = [n for n in exec_names if n in _MUTATING_TOOLS]
        exp_mut = [n for n in expected_names if n in _MUTATING_TOOLS]
        if exec_mut and (not exp_mut or set(exec_mut) != set(exp_mut)):
            return "wrong_db_mutation"
        if exp_mut and not exec_mut:
            return "missed_db_action"
        return "wrong_db_args"
    if details.get("action_match") is False:
        return "action_mismatch"
    env_asserts = details.get("env_assertions")
    if isinstance(env_asserts, list) and env_asserts:
        n_met = sum(1 for a in env_asserts if isinstance(a, dict) and a.get("met"))
        if n_met == 0:
            return "env_assertion_none"
        if n_met < len(env_asserts):
            return "env_assertion_partial"
    return "other_failure"


def _rank_hint_win(ep: EpisodeResult) -> Tuple[int, int, int]:
    """Prefer `<think>`-intact hint wins over empty-`<think>` shortcuts, then shorter turns."""
    emp_t, t_chars, tot_t = episode_think_stats(ep)
    avg_c = t_chars / max(1, tot_t)
    emp_r = emp_t / max(1, tot_t)
    poor_think = 1 if (avg_c < 80.0 or emp_r > 0.60) else 0
    return (poor_think, ep.num_assistant_turns, len(ep.turns))


def update_adaptive_kl_weight(
    current_weight: float,
    kl_ref: float,
    kl_target: float,
    min_weight: float = 0.005,
    max_weight: float = 0.12,
) -> float:
    """Proportional-band adaptive KL controller (keeps kl_ref inside the RL sweet spot).

    Disabled (no-op) when `kl_target <= 0` or `kl_ref <= 0`.
    """
    if kl_target <= 0.0 or kl_ref <= 0.0:
        return float(current_weight)
    lo_w = max(0.0, float(min_weight))
    hi_w = max(lo_w, float(max_weight))
    w = float(current_weight)
    if kl_ref > 1.25 * kl_target:
        w = min(hi_w, w * 1.35)
    elif kl_ref < 0.70 * kl_target:
        w = max(lo_w, w * 0.85)
    return round(w, 6)


class SingleGPUContinualTrainer:
    """Continual Hint-Guided Verified Self-Distillation + Dr.GRPO trainer for 1x 80GB Colab."""

    def __init__(self, cfg: TrainConfig) -> None:
        cfg.validate()
        self.cfg = cfg
        self.output_dir = Path(cfg.checkpoint.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.hotswap_dir = self.output_dir / "_hotswap_student"
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.dev_metrics_path = self.output_dir / "dev_probe_metrics.jsonl"
        self.dev_transcripts_path = self.output_dir / "dev_probe_transcripts.jsonl"
        self.diagnostics_path = self.output_dir / "task_diagnostics.jsonl"
        self.transcripts_path = self.output_dir / "sample_transcripts.jsonl"
        self.state_path = self.output_dir / "trainer_state.json"

        self.rng = random.Random(cfg.checkpoint.seed)
        self.step = 0
        self.current_kl_weight: float = float(cfg.loss.kl_ref_weight)

        # Load and strictly audit datasets against holdout_ids.json
        all_train_tasks = load_tasks_json(cfg.data.train_tasks_path)
        assert_no_holdout_leakage(
            all_train_tasks, cfg.data.holdout_ids_path, domain=cfg.domain
        )
        official_all = sorted(
            [t for t in all_train_tasks if not str(t.get("id", "")).startswith("synth_")],
            key=lambda t: str(t.get("id", "")),
        )
        synthetic_all = [
            t for t in all_train_tasks if str(t.get("id", "")).startswith("synth_")
        ]

        # Deterministically carve out a stratified internal dev split (50/50 mutation/refusal
        # official + optional hard synthetic, strictly disjoint from train AND locked holdout test!)
        n_dev_req = max(0, int(cfg.data.dev_probe_num_tasks))
        self.dev_tasks, self.official_tasks = select_stratified_official_dev(
            official_all, n_dev=n_dev_req, seed=12345
        )

        synthetic_sorted = sorted(synthetic_all, key=lambda t: str(t.get("id", "")))
        n_dev_synth_req = max(0, int(cfg.data.dev_probe_synth_tasks))
        synth_dev, self.synthetic_tasks = select_stratified_dev(
            synthetic_sorted,
            n_dev=n_dev_synth_req,
            seed=12345,
            target_nonmut_ratio=0.375,
        )
        self.dev_tasks.extend(synth_dev)

        dev_id_set = {str(t.get("id", "")) for t in self.dev_tasks}
        self.train_tasks = [
            t for t in all_train_tasks if str(t.get("id", "")) not in dev_id_set
        ]
        # Rolling per-task pass statistics: task_id -> (passes, attempts) for adaptive curriculum
        self.task_stats: Dict[str, Tuple[int, int]] = {}

        self.replay_tasks: List[Dict[str, Any]] = []
        if cfg.replay.enabled and cfg.replay.replay_tasks_path:
            self.replay_tasks = load_tasks_json(cfg.replay.replay_tasks_path)
            assert_no_holdout_leakage(
                self.replay_tasks, cfg.data.holdout_ids_path, domain=cfg.replay.domain
            )

        self.critic = FrontierCritic(cfg.critic)
        self.domain_runner = Tau2DomainRunner(
            domain=cfg.domain, user_sim_cfg=cfg.user_sim, eval_mode=False
        )
        dev_sim_model = cfg.data.dev_probe_user_sim_model or cfg.user_sim.eval_model
        self.dev_runner: Optional[Tau2DomainRunner] = (
            Tau2DomainRunner(
                domain=cfg.domain,
                user_sim_cfg=replace(
                    cfg.user_sim,
                    train_model=dev_sim_model,
                    eval_model=dev_sim_model,
                ),
                eval_mode=False,
            )
            if self.dev_tasks
            else None
        )
        self.replay_runner: Optional[Tau2DomainRunner] = (
            Tau2DomainRunner(
                domain=cfg.replay.domain, user_sim_cfg=cfg.user_sim, eval_mode=False
            )
            if cfg.replay.enabled
            else None
        )

        self.best_dev_score: Tuple[float, float, float] = (-1.0, -1.0, -1.0)
        self.best_dev_step: int = -1
        self.best_ckpt_dir: Optional[Path] = None

        self.vllm = VLLMRolloutManager(cfg.model, cfg.rollout)
        self.tokenizer: Any = None
        self.model: Any = None
        self.optimizer: Any = None
        self.scheduler: Any = None

    def _setup_model_and_optimizer(self) -> None:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore

        dtype = getattr(torch, self.cfg.model.dtype)
        base, self.tokenizer = load_text_model_and_tokenizer(
            self.cfg.model.base_model_id,
            dtype=dtype,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()

        # Check for Drive auto-resume checkpoint first, then init_adapter_path (warm-start / Stage 2)
        resume_adapter = self._find_latest_resume_adapter()
        init_path = resume_adapter or self.cfg.checkpoint.init_adapter_path

        if resume_adapter is None and self.cfg.checkpoint.init_adapter_path:
            if not Path(self.cfg.checkpoint.init_adapter_path).exists():
                raise FileNotFoundError(
                    f"Configured checkpoint.init_adapter_path does not exist: "
                    f"{self.cfg.checkpoint.init_adapter_path}. "
                    f"Archive/verify the source checkpoint on Drive before warm-starting!"
                )

        if init_path and Path(init_path).exists():
            mode_lbl = "Resuming" if resume_adapter is not None else "Warm-starting"
            print(f"[init] {mode_lbl} student LoRA from: {init_path}", flush=True)
            self.model = PeftModel.from_pretrained(
                base, str(init_path), adapter_name="student", is_trainable=True
            )
        else:
            lora_cfg = LoraConfig(
                r=self.cfg.model.lora_r,
                lora_alpha=self.cfg.model.lora_alpha,
                lora_dropout=self.cfg.model.lora_dropout,
                target_modules=self.cfg.model.lora_target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.model = get_peft_model(base, lora_cfg, adapter_name="student")

        # Load frozen Stage-1 Airline LoRA onto the EXACT same base weights (~0 extra VRAM!)
        if self.cfg.replay.enabled and self.cfg.replay.airline_frozen_adapter_path:
            self.model.load_adapter(
                self.cfg.replay.airline_frozen_adapter_path,
                adapter_name="airline_frozen",
                is_trainable=False,
            )

        self.model.set_adapter("student")
        assert_no_vision_trainable_params(self.model)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        if self.cfg.optim.use_8bit_adam:
            import bitsandbytes as bnb  # type: ignore

            self.optimizer = bnb.optim.AdamW8bit(
                trainable_params,
                lr=self.cfg.optim.lr,
                weight_decay=self.cfg.optim.weight_decay,
            )
        else:
            try:
                self.optimizer = torch.optim.AdamW(
                    trainable_params,
                    lr=self.cfg.optim.lr,
                    weight_decay=self.cfg.optim.weight_decay,
                    fused=torch.cuda.is_available(),
                )
            except (TypeError, RuntimeError):
                self.optimizer = torch.optim.AdamW(
                    trainable_params,
                    lr=self.cfg.optim.lr,
                    weight_decay=self.cfg.optim.weight_decay,
                )

        min_ratio = max(0.0, min(1.0, float(self.cfg.optim.min_lr_ratio)))

        def lr_lambda(current_step: int) -> float:
            if current_step < self.cfg.optim.warmup_steps:
                return float(current_step + 1) / float(max(1, self.cfg.optim.warmup_steps))
            progress = (current_step - self.cfg.optim.warmup_steps) / float(
                max(1, self.cfg.optim.total_steps - self.cfg.optim.warmup_steps)
            )
            cos_val = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return min_ratio + (1.0 - min_ratio) * cos_val

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

        # Restore optimizer + step + best dev state if resuming after a Colab disconnect
        if resume_adapter is not None and self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.step = int(state.get("step", 0))
            if "best_dev_score" in state and len(state["best_dev_score"]) == 3:
                self.best_dev_score = tuple(float(x) for x in state["best_dev_score"])  # type: ignore[assignment]
                self.best_dev_step = int(state.get("best_dev_step", -1))
                bdir = state.get("best_ckpt_dir")
                if bdir and Path(bdir).exists():
                    self.best_ckpt_dir = Path(bdir)
            if isinstance(state.get("task_stats"), dict):
                self.task_stats = {
                    str(k): (int(v[0]), int(v[1]))
                    for k, v in state["task_stats"].items()
                    if isinstance(v, (list, tuple)) and len(v) == 2
                }
            if "current_kl_weight" in state:
                self.current_kl_weight = float(state["current_kl_weight"])
            opt_path = Path(resume_adapter) / "optimizer.pt"
            if opt_path.exists():
                ckpt = torch.load(opt_path, map_location="cpu")
                self.optimizer.load_state_dict(ckpt["optimizer"])
                self.scheduler.load_state_dict(ckpt["scheduler"])
                # Re-sync LR & cosine schedule to current config when extending total_steps / lr
                new_base_lr = float(self.cfg.optim.lr)
                eff_lr = new_base_lr * lr_lambda(self.step)
                for pg in self.optimizer.param_groups:
                    pg["initial_lr"] = new_base_lr
                    pg["lr"] = eff_lr
                self.scheduler.base_lrs = [new_base_lr for _ in self.optimizer.param_groups]
                self.scheduler.last_epoch = self.step
                self.scheduler._last_lr = [eff_lr for _ in self.optimizer.param_groups]
                print(
                    f"[init] Resumed optimizer at step={self.step}/{self.cfg.optim.total_steps} "
                    f"-> effective lr={eff_lr:.2e} (base={new_base_lr:.2e}, kl_w={self.current_kl_weight:.4f})",
                    flush=True,
                )

        # Export initial student adapter for vLLM hot-swap
        self._save_adapter_for_hotswap()

    def _find_latest_resume_adapter(self) -> Optional[Path]:
        if not self.state_path.exists():
            return None
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        step = int(state.get("step", 0))
        if step > 0:
            exact_step_dir = self.output_dir / f"step_{step:04d}"
            if exact_step_dir.exists():
                return exact_step_dir
        latest = state.get("latest_checkpoint_dir")
        if latest and Path(latest).exists():
            return Path(latest)
        return None

    def _save_adapter_for_hotswap(self) -> None:
        self.hotswap_dir.mkdir(parents=True, exist_ok=True)
        self.model.set_adapter("student")
        self.model.save_pretrained(str(self.hotswap_dir), selected_adapters=["student"])
        # PEFT saves multi-adapter into `<dir>/student/`; point vLLM directly at it
        nested = self.hotswap_dir / "student"
        self.vllm.set_lora_adapter(nested if nested.exists() else self.hotswap_dir)

    def _offload_torch_model(self) -> None:
        import torch

        if self.model is not None:
            self.model.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

    def _load_torch_model_to_gpu(self) -> None:
        import torch

        if self.model is not None:
            self.model.to("cuda:0")
            torch.cuda.empty_cache()

    def _save_checkpoint(
        self, final: bool = False, custom_name: Optional[str] = None, save_optimizer: bool = True
    ) -> Path:
        import torch

        name = (
            custom_name
            if custom_name
            else (
                self.cfg.checkpoint.export_frozen_name
                if final
                else f"step_{self.step:04d}"
            )
        )
        ckpt_dir = self.output_dir / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.model.set_adapter("student")
        self.model.save_pretrained(str(ckpt_dir), selected_adapters=["student"])
        # Flatten adapter files into ckpt_dir for clean `PeftModel.from_pretrained(ckpt_dir)`
        nested = ckpt_dir / "student"
        if nested.exists():
            for child in nested.iterdir():
                target = ckpt_dir / child.name
                if target.exists():
                    target.unlink()
                child.rename(target)
            nested.rmdir()

        if save_optimizer:
            torch.save(
                {
                    "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(),
                },
                ckpt_dir / "optimizer.pt",
            )
        if custom_name is None and not final:
            self.state_path.write_text(
                json.dumps(
                    {
                        "step": self.step,
                        "latest_checkpoint_dir": str(ckpt_dir),
                        "best_dev_step": self.best_dev_step,
                        "best_dev_score": list(self.best_dev_score),
                        "best_ckpt_dir": str(self.best_ckpt_dir) if self.best_ckpt_dir else None,
                        "current_kl_weight": float(self.current_kl_weight),
                        "task_stats": {k: [v[0], v[1]] for k, v in self.task_stats.items()},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return ckpt_dir

    async def _phase_ab_rollouts_and_hint_distill(
        self,
        batch_tasks: Sequence[Dict[str, Any]],
        replay_batch_tasks: Sequence[Dict[str, Any]],
    ) -> Tuple[
        List[List[EpisodeResult]],
        List[EpisodeResult],
        Dict[Tuple[int, int], CritiqueResult],
        List[EpisodeResult],
        Dict[str, float],
    ]:
        """Single vLLM wake cycle: Phase A1 unguided rollouts -> Phase B frontier critiques -> Phase A2 hint-guided self-distillation."""
        self._offload_torch_model()
        self.vllm.set_temperature_override(None)
        self.vllm.wake_up()

        # Phase A1 + streaming Phase B + Phase A2 when in pure Hint-Distill mode (overlaps
        # critic + hint rollouts with remaining A1 tasks to eliminate idle-GPU & double-tail barriers!)
        need_all_failures = self.cfg.loss.opsd_weight > 0.0
        hint_enabled = bool(
            self.cfg.loss.hint_distill_enabled
            and self.cfg.loss.hint_sft_weight > 0.0
            and self.cfg.loss.hint_rollouts_per_task > 0
        )
        g = self.cfg.rollout.group_size
        use_streaming_hints = bool(hint_enabled and not need_all_failures)

        replay_coros = []
        if self.replay_runner is not None:
            for rtask in replay_batch_tasks:
                for _ in range(self.cfg.replay.replay_group_size):
                    replay_coros.append(
                        self.replay_runner.run_episode(rtask, self.vllm.generate_turn)
                    )

        critiques: Dict[Tuple[int, int], CritiqueResult] = {}
        hint_wins: List[EpisodeResult] = []
        n_zero_fail_tasks = 0
        n_hint_solved_tasks = 0
        n_hint_total_eps = 0
        n_hint_total_wins = 0
        n_hint_ungrounded = 0

        if use_streaming_hints:
            async def _run_task_group_streaming(
                g_idx: int, task: Dict[str, Any]
            ) -> Tuple[int, List[EpisodeResult], Optional[int], Optional[CritiqueResult], List[EpisodeResult]]:
                group = list(
                    await asyncio.gather(
                        *(
                            self.domain_runner.run_episode(task, self.vllm.generate_turn)
                            for _ in range(g)
                        )
                    )
                )
                valid_indices = [
                    i for i, ep in enumerate(group) if ep.terminated_reason != "user_sim_api_error"
                ]
                if not valid_indices:
                    return g_idx, group, None, None, []
                valid_pass_rate = sum(1 for i in valid_indices if group[i].reward > 0.5) / len(valid_indices)
                if valid_pass_rate > float(self.cfg.loss.hint_max_pass_rate) + 1e-9:
                    return g_idx, group, None, None, []
                fail_indices = [i for i in valid_indices if group[i].reward <= 0.5]
                if not fail_indices:
                    return g_idx, group, None, None, []
                cand_indices = sorted(
                    fail_indices,
                    key=lambda i: (
                        group[i].terminated_reason == "context_limit",
                        group[i].num_assistant_turns,
                    ),
                )
                rep_r_idx = cand_indices[0]
                ep = group[rep_r_idx]
                full_policy_and_tools = (
                    ep.turns[0].content
                    if ep.turns and ep.turns[0].role == "system"
                    else ep.policy_text
                )
                payload = {
                    "domain": ep.domain,
                    "policy_text": full_policy_and_tools,
                    "messages": [{"role": t.role, "content": t.content} for t in ep.turns],
                    "expected_actions": ep.expected_actions,
                    "eval_details": ep.eval_details,
                }
                crit_list = await self.critic.critique_batch([payload])
                crit = crit_list[0] if crit_list else None
                if crit is None:
                    return g_idx, group, None, None, []
                guidance = crit.to_privileged_guidance(ep.expected_actions)
                h_eps = list(
                    await asyncio.gather(
                        *(
                            self.domain_runner.run_episode(
                                task,
                                self.vllm.generate_turn,
                                extra_system_guidance=guidance,
                            )
                            for _ in range(self.cfg.loss.hint_rollouts_per_task)
                        )
                    )
                )
                return g_idx, group, rep_r_idx, crit, h_eps

            task_coros = [
                _run_task_group_streaming(g_idx, task)
                for g_idx, task in enumerate(batch_tasks)
            ]
            gathered = await asyncio.gather(*(task_coros + replay_coros))
            n_tasks = len(task_coros)
            stream_results = list(gathered[:n_tasks])
            replay_eps = list(gathered[n_tasks:])

            domain_groups = [[] for _ in range(len(batch_tasks))]
            wins_by_task: Dict[int, List[EpisodeResult]] = {}
            for g_idx, group, rep_r_idx, crit, h_eps in stream_results:
                domain_groups[g_idx] = group
                if not any(ep.reward > 0.5 for ep in group):
                    n_zero_fail_tasks += 1
                if rep_r_idx is not None and crit is not None:
                    critiques[(g_idx, rep_r_idx)] = crit
                for tr_i, hep in enumerate(h_eps):
                    n_hint_total_eps += 1
                    self._append_task_diagnostic(
                        step_num=self.step + 1,
                        split="train_hint",
                        ep=hep,
                        trial_idx=tr_i,
                        critique=crit,
                    )
                    miss_think, _ = episode_missing_close_think_count(hep)
                    if (
                        hep.reward > 0.5
                        and hep.terminated_reason not in ("max_turns", "context_limit")
                        and miss_think == 0
                    ):
                        if not is_hint_win_grounded(hep):
                            n_hint_ungrounded += 1
                            continue
                        n_hint_total_wins += 1
                        wins_by_task.setdefault(g_idx, []).append(hep)

            n_hint_solved_tasks = len(wins_by_task)
            cap = max(1, int(self.cfg.loss.max_hint_wins_per_task))
            for g_idx in sorted(wins_by_task.keys()):
                w_eps = wins_by_task[g_idx]
                w_eps.sort(key=_rank_hint_win)
                hint_wins.extend(w_eps[:cap])
        else:
            # Batch path (used when opsd_weight > 0)
            group_coros = []
            for task in batch_tasks:
                for _ in range(g):
                    group_coros.append(
                        self.domain_runner.run_episode(task, self.vllm.generate_turn)
                    )

            all_results = await asyncio.gather(*(group_coros + replay_coros))
            n_domain = len(group_coros)
            domain_flat = list(all_results[:n_domain])
            replay_eps = list(all_results[n_domain:])

            domain_groups = [
                domain_flat[i * g : (i + 1) * g] for i in range(len(batch_tasks))
            ]

            critiques = await self._phase_b_critiques(
                domain_groups,
                only_all_fail_representatives=(hint_enabled and not need_all_failures),
            )

            if hint_enabled:
                hint_coros = []
                hint_task_map: List[int] = []
                for g_idx, group in enumerate(domain_groups):
                    valid_eps = [ep for ep in group if ep.terminated_reason != "user_sim_api_error"]
                    if not valid_eps:
                        continue
                    valid_pass_rate = sum(1 for ep in valid_eps if ep.reward > 0.5) / len(valid_eps)
                    if valid_pass_rate > float(self.cfg.loss.hint_max_pass_rate) + 1e-9:
                        continue
                    n_zero_fail_tasks += 1
                    rep_pair = next(
                        (
                            (r_idx, critiques[(g_idx, r_idx)])
                            for r_idx in range(len(group))
                            if (g_idx, r_idx) in critiques
                        ),
                        None,
                    )
                    if rep_pair is None:
                        continue
                    rep_r_idx, crit = rep_pair
                    guidance = crit.to_privileged_guidance(group[rep_r_idx].expected_actions)
                    task = batch_tasks[g_idx]
                    for _ in range(self.cfg.loss.hint_rollouts_per_task):
                        hint_task_map.append(g_idx)
                        hint_coros.append(
                            self.domain_runner.run_episode(
                                task,
                                self.vllm.generate_turn,
                                extra_system_guidance=guidance,
                            )
                        )

                if hint_coros:
                    hint_eps = list(await asyncio.gather(*hint_coros))
                    n_hint_total_eps = len(hint_eps)
                    wins_by_task = {}
                    hint_trial_counters: Dict[int, int] = {}
                    for g_idx, ep in zip(hint_task_map, hint_eps):
                        tr_i = hint_trial_counters.get(g_idx, 0)
                        hint_trial_counters[g_idx] = tr_i + 1
                        rep_crit = next(
                            (
                                critiques[(g_idx, r_i)]
                                for r_i in range(len(domain_groups[g_idx]))
                                if (g_idx, r_i) in critiques
                            ),
                            None,
                        )
                        self._append_task_diagnostic(
                            step_num=self.step + 1,
                            split="train_hint",
                            ep=ep,
                            trial_idx=tr_i,
                            critique=rep_crit,
                        )
                        miss_think, _ = episode_missing_close_think_count(ep)
                        if (
                            ep.reward > 0.5
                            and ep.terminated_reason not in ("max_turns", "context_limit")
                            and miss_think == 0
                        ):
                            if not is_hint_win_grounded(ep):
                                n_hint_ungrounded += 1
                                continue
                            n_hint_total_wins += 1
                            wins_by_task.setdefault(g_idx, []).append(ep)

                    n_hint_solved_tasks = len(wins_by_task)
                    cap = max(1, int(self.cfg.loss.max_hint_wins_per_task))
                    for g_idx, w_eps in wins_by_task.items():
                        w_eps.sort(key=_rank_hint_win)
                        hint_wins.extend(w_eps[:cap])

        # Hand VRAM back to PyTorch
        self.vllm.sleep()
        self._load_torch_model_to_gpu()

        hint_stats = {
            "zero_fail_tasks": float(n_zero_fail_tasks),
            "hint_solved_tasks": float(n_hint_solved_tasks),
            "hint_total_eps": float(n_hint_total_eps),
            "hint_total_wins": float(n_hint_total_wins),
            "hint_kept_wins": float(len(hint_wins)),
            "hint_ungrounded_rejected": float(n_hint_ungrounded),
        }
        return domain_groups, replay_eps, critiques, hint_wins, hint_stats

    async def _run_dev_probe(self, step_num: int) -> Dict[str, float]:
        """Run a fast fixed-split T=0.2 dev probe on internal official dev tasks."""
        if not self.dev_tasks or self.dev_runner is None:
            return {}

        self._offload_torch_model()
        self.vllm.set_temperature_override(self.cfg.data.dev_probe_temperature)
        self.vllm.wake_up()
        try:
            trials = max(1, int(self.cfg.data.dev_probe_trials))
            coros = [
                self.dev_runner.run_episode(task, self.vllm.generate_turn)
                for task in self.dev_tasks
                for _ in range(trials)
            ]
            dev_eps = list(await asyncio.gather(*coros))
        finally:
            self.vllm.set_temperature_override(None)
            self.vllm.sleep()
            self._load_torch_model_to_gpu()

        n_eps = max(1, len(dev_eps))
        n_pass = sum(1 for e in dev_eps if e.reward > 0.5)
        n_max_turns = sum(1 for e in dev_eps if e.terminated_reason == "max_turns")
        n_ctx = sum(1 for e in dev_eps if e.terminated_reason == "context_limit")
        miss_t = 0
        forced_t = 0
        empty_t = 0
        thk_chars_t = 0
        tot_t = 0
        per_task_pass: Dict[str, int] = {}
        fail_causes: Dict[str, int] = {}
        mut_pass = 0
        mut_total = 0
        nonmut_pass = 0
        nonmut_total = 0
        for idx, e in enumerate(dev_eps):
            m, t = episode_missing_close_think_count(e)
            f_thk, _ = episode_forced_close_think_count(e)
            emp_t, chars_t, _ = episode_think_stats(e)
            miss_t += m
            forced_t += f_thk
            empty_t += emp_t
            thk_chars_t += chars_t
            tot_t += t
            tid = str(e.task_id)
            ep_ok = int(e.reward > 0.5)
            per_task_pass[tid] = per_task_pass.get(tid, 0) + ep_ok
            has_mut = any(
                str(a.get("name", "")) in _MUTATING_TOOLS
                for a in (e.expected_actions or [])
            )
            if has_mut:
                mut_total += 1
                mut_pass += ep_ok
            else:
                nonmut_total += 1
                nonmut_pass += ep_ok
            cat = classify_episode_failure(e)
            if cat != "pass":
                fail_causes[cat] = fail_causes.get(cat, 0) + 1
            self._append_task_diagnostic(
                step_num=step_num,
                split="dev_probe",
                ep=e,
                trial_idx=idx % trials,
                critique=None,
            )
            dev_t_rec = {
                "step": step_num,
                "task_id": tid,
                "trial": idx % trials,
                "reward": e.reward,
                "terminated_reason": e.terminated_reason,
                "failure_category": cat,
                "num_assistant_turns": e.num_assistant_turns,
                "forced_close_think_turns": f_thk,
                "expected_actions": e.expected_actions,
                "eval_details": e.eval_details,
                "turns": [
                    {"role": tr.role, "content": tr.content}
                    for tr in e.turns
                    if tr.role != "system"
                ],
            }
            with self.dev_transcripts_path.open("a", encoding="utf-8") as dtf:
                dtf.write(json.dumps(dev_t_rec, ensure_ascii=False) + "\n")

        pass_at_1 = n_pass / n_eps
        mut_pass_at_1 = mut_pass / max(1, mut_total)
        nonmut_pass_at_1 = nonmut_pass / max(1, nonmut_total)
        pass_pow_k = sum(1 for v in per_task_pass.values() if v >= trials) / max(1, len(per_task_pass))
        max_turns_rate = n_max_turns / n_eps
        miss_rate = miss_t / max(1, tot_t)
        forced_rate = forced_t / max(1, tot_t)
        empty_think_rate = empty_t / max(1, tot_t)
        avg_think_chars = thk_chars_t / max(1, tot_t)
        # Composite dev score balances pass@1 (75%) and pass^k consistency (25%)
        composite_dev = 0.75 * pass_at_1 + 0.25 * pass_pow_k
        score = (round(composite_dev, 6), round(pass_at_1, 6), round(-miss_rate, 6))

        min_best_step = (
            min(max(1, int(self.cfg.data.best_ckpt_min_step)), max(1, int(self.cfg.optim.total_steps)))
            if int(self.cfg.data.best_ckpt_min_step) > 0
            else 1
        )
        saved_best = False
        if step_num == 0:
            self.best_dev_score = score
            self.best_dev_step = 0
        elif step_num >= min_best_step and (
            score > self.best_dev_score
            or (self.best_dev_step > 0 and score == self.best_dev_score)
        ):
            self.best_dev_score = score
            self.best_dev_step = step_num
            self.best_ckpt_dir = self._save_checkpoint(
                custom_name="best", save_optimizer=False
            )
            saved_best = True

        rec = {
            "step": float(step_num),
            "dev_pass_at_1": pass_at_1,
            "dev_mut_pass_at_1": mut_pass_at_1,
            "dev_nonmut_pass_at_1": nonmut_pass_at_1,
            "dev_pass_pow_k": pass_pow_k,
            "dev_pass_count": float(n_pass),
            "dev_total_eps": float(len(dev_eps)),
            "dev_max_turns": float(n_max_turns),
            "dev_context_limit": float(n_ctx),
            "dev_missing_close_think": float(miss_t),
            "dev_forced_close_think": float(forced_t),
            "dev_assistant_turns": float(tot_t),
            "dev_missing_close_think_rate": miss_rate,
            "dev_forced_close_think_rate": forced_rate,
            "dev_avg_think_chars": avg_think_chars,
            "dev_empty_think_rate": empty_think_rate,
            "per_task_pass": per_task_pass,
            "fail_causes": fail_causes,
            "best_dev_composite": self.best_dev_score[0],
            "best_dev_pass_at_1": self.best_dev_score[1],
            "best_dev_step": float(self.best_dev_step),
            "saved_best": saved_best,
        }
        with self.dev_metrics_path.open("a", encoding="utf-8") as df:
            df.write(json.dumps(rec) + "\n")

        tag = " -> SAVED best/" if saved_best else (" (baseline)" if step_num == 0 else "")
        per_task_str = ", ".join(f"{k}:{v}/{trials}" for k, v in sorted(per_task_pass.items()))
        print(
            f"  [dev_probe] step={step_num} dev_pass@1={pass_at_1 * 100:.1f}% ({n_pass}/{len(dev_eps)}) "
            f"[mut={mut_pass_at_1 * 100:.1f}% ({mut_pass}/{mut_total}) nonmut={nonmut_pass_at_1 * 100:.1f}% ({nonmut_pass}/{nonmut_total})] "
            f"dev_pass^{trials}={pass_pow_k * 100:.1f}% "
            f"max_turns={n_max_turns}/{len(dev_eps)} ctx={n_ctx} "
            f"missing_</think>={miss_t}/{tot_t} ({miss_rate * 100:.1f}%) "
            f"forced_</think>={forced_t}/{tot_t} ({forced_rate * 100:.1f}%) "
            f"avg_thk={avg_think_chars:.0f}c empty_thk={empty_think_rate * 100:.1f}% | "
            f"best={self.best_dev_score[1] * 100:.1f}%@step{self.best_dev_step}{tag}\n"
            f"    per_task=[{per_task_str}] | fail_causes={fail_causes}",
            flush=True,
        )
        return rec

    def _append_task_diagnostic(
        self,
        step_num: int,
        split: str,
        ep: EpisodeResult,
        trial_idx: int,
        critique: Optional[CritiqueResult] = None,
    ) -> None:
        """Append 1 compact per-episode root-cause diagnostic record to task_diagnostics.jsonl."""
        miss_t, tot_t = episode_missing_close_think_count(ep)
        forced_t, _ = episode_forced_close_think_count(ep)
        details = ep.eval_details or {}
        env_asserts = details.get("env_assertions")
        rec: Dict[str, Any] = {
            "step": step_num,
            "split": split,
            "task_id": str(ep.task_id),
            "trial": trial_idx,
            "reward": float(ep.reward),
            "terminated_reason": ep.terminated_reason,
            "failure_category": classify_episode_failure(ep),
            "num_assistant_turns": ep.num_assistant_turns,
            "missing_close_think_turns": miss_t,
            "forced_close_think_turns": forced_t,
            "assistant_turns": tot_t,
            "db_match": details.get("db_match"),
            "action_match": details.get("action_match"),
            "env_assertions_met": (
                sum(1 for a in env_asserts if isinstance(a, dict) and a.get("met"))
                if isinstance(env_asserts, list)
                else None
            ),
            "env_assertions_total": len(env_asserts) if isinstance(env_asserts, list) else None,
            "missing_communicate_info": details.get("missing_communicate_info") or [],
            "expected_tools": [str(a.get("name", "")) for a in (ep.expected_actions or [])],
            "executed_tools": [
                str(a.get("name", "")) for a in (details.get("executed_actions") or [])
            ],
        }
        if critique is not None:
            rec["first_error_turn"] = critique.first_error_turn
            rec["violated_rules"] = critique.violated_rules
            rec["error_summary"] = critique.error_summary
        with self.diagnostics_path.open("a", encoding="utf-8") as df:
            df.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async def _phase_b_critiques(
        self,
        domain_groups: Sequence[Sequence[EpisodeResult]],
        only_all_fail_representatives: bool = False,
    ) -> Dict[Tuple[int, int], CritiqueResult]:
        """Phase B: Call frontier critic on failed rollouts (or 1 representative per 0/4 task)."""
        failed_payloads: List[Dict[str, Any]] = []
        failed_keys: List[Tuple[int, int]] = []

        for g_idx, group in enumerate(domain_groups):
            valid_indices = [
                i for i, ep in enumerate(group) if ep.terminated_reason != "user_sim_api_error"
            ]
            rewards = [group[i].reward for i in valid_indices]
            if not rewards or should_skip_group_for_all_pass(
                rewards, self.cfg.loss.skip_all_pass_groups
            ):
                continue

            if only_all_fail_representatives:
                valid_pass_rate = sum(1 for r in rewards if r > 0.5) / len(rewards)
                if valid_pass_rate > float(self.cfg.loss.hint_max_pass_rate) + 1e-9:
                    continue  # Above hint threshold: Dr.GRPO already has ample passes!
                fail_valid_indices = [i for i in valid_indices if group[i].reward <= 0.5]
                if not fail_valid_indices:
                    continue
                # Pick cleanest (shortest non-context-limit) failure as representative
                cand_indices = sorted(
                    fail_valid_indices,
                    key=lambda i: (
                        group[i].terminated_reason == "context_limit",
                        group[i].num_assistant_turns,
                    ),
                )
                target_indices = cand_indices[:1]
            else:
                target_indices = [r_idx for r_idx, ep in enumerate(group) if ep.reward <= 0.5]

            for r_idx in target_indices:
                ep = group[r_idx]
                failed_keys.append((g_idx, r_idx))
                full_policy_and_tools = (
                    ep.turns[0].content
                    if ep.turns and ep.turns[0].role == "system"
                    else ep.policy_text
                )
                failed_payloads.append(
                    {
                        "domain": ep.domain,
                        "policy_text": full_policy_and_tools,
                        "messages": [
                            {"role": t.role, "content": t.content} for t in ep.turns
                        ],
                        "expected_actions": ep.expected_actions,
                        "eval_details": ep.eval_details,
                    }
                )

        if not failed_payloads:
            return {}
        critiques = await self.critic.critique_batch(failed_payloads)
        return dict(zip(failed_keys, critiques))

    def _phase_cd_score_and_update(
        self,
        domain_groups: Sequence[Sequence[EpisodeResult]],
        critiques: Dict[Tuple[int, int], CritiqueResult],
        replay_eps: Sequence[EpisodeResult],
        hint_wins: Sequence[EpisodeResult] = (),
        hint_stats: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Phase C (base ref + replay logprobs) + Phase D (Dr.GRPO + Hint-Guided Self-Distill + Replay KL)."""
        import torch

        self.optimizer.zero_grad(set_to_none=True)
        device = torch.device("cuda:0")

        active_items: List[Tuple[Any, ...]] = []
        shaped_penalty_count = 0
        for g_idx, group in enumerate(domain_groups):
            valid_mask = [ep.terminated_reason != "user_sim_api_error" for ep in group]
            valid_raw_rewards = [ep.reward for ep, ok in zip(group, valid_mask) if ok]
            if not valid_raw_rewards or should_skip_group_for_all_pass(
                valid_raw_rewards, self.cfg.loss.skip_all_pass_groups
            ):
                continue
            shaped_rewards: List[float] = []
            for ep, ok in zip(group, valid_mask):
                if not ok:
                    shaped_rewards.append(0.0)
                    continue
                s_rew, pens = compute_shaped_episode_reward(
                    ep,
                    enabled=self.cfg.loss.shaping_enabled,
                    penalty_dropped_rt_legs=self.cfg.loss.penalty_dropped_rt_legs,
                    penalty_spurious_mutation=self.cfg.loss.penalty_spurious_mutation,
                    penalty_missed_mutation=self.cfg.loss.penalty_missed_mutation,
                    penalty_premature_transfer=self.cfg.loss.penalty_premature_transfer,
                    penalty_max_turns_loop=self.cfg.loss.penalty_max_turns_loop,
                    penalty_runaway_think=self.cfg.loss.penalty_runaway_think,
                    penalty_placeholder_args=self.cfg.loss.penalty_placeholder_args,
                    bonus_partial_env_assertions=self.cfg.loss.bonus_partial_env_assertions,
                )
                shaped_rewards.append(s_rew)
                if s_rew < ep.reward - 1e-9:
                    shaped_penalty_count += 1
            grpo_advs = compute_dr_grpo_group_advantages(
                shaped_rewards, valid_mask=valid_mask
            )
            for r_idx, ep in enumerate(group):
                if not valid_mask[r_idx]:
                    continue
                student_traj = build_masked_trajectory(
                    ep.turns, self.tokenizer, max_seq_len=self.cfg.model.max_seq_len
                )
                if sum(student_traj.assistant_mask) == 0:
                    continue
                critique = critiques.get((g_idx, r_idx))
                active_items.append((ep, student_traj, grpo_advs[r_idx], critique))

        # --- Phase C: Compute teacher & reference logprobs with no_grad ---
        scored_domain: List[Dict[str, Any]] = []
        scored_hint_wins: List[Dict[str, Any]] = []
        with torch.no_grad():
            for ep, student_traj, grpo_adv, critique in active_items:
                teacher_lps_aligned: Optional[List[float]] = None
                first_err_turn = -1

                if ep.reward <= 0.5 and critique is not None:
                    first_err_turn = critique.first_error_turn
                    if self.cfg.loss.opsd_weight > 0.0:
                        guidance = critique.to_privileged_guidance(ep.expected_actions)
                        aligned = build_privileged_teacher_pair(
                            student_traj=student_traj,
                            base_system_prompt=ep.turns[0].content,
                            privileged_guidance=guidance,
                            tokenizer=self.tokenizer,
                            max_seq_len=self.cfg.model.max_seq_len,
                        )
                        student_traj = aligned.student

                        t_ids = torch.tensor(
                            [aligned.teacher_input_ids], dtype=torch.long, device=device
                        )
                        with self.model.disable_adapter():
                            t_lps_full = compute_chunked_token_logprobs(
                                self.model,
                                t_ids,
                                chunk_size=self.cfg.loss.chunk_size,
                                requires_grad=False,
                                active_mask=aligned.teacher_assistant_mask,
                            ).cpu().tolist()

                        teacher_lps_aligned = [0.0] * len(student_traj.input_ids)
                        for s_pos, m in enumerate(student_traj.assistant_mask):
                            if m == 1:
                                t_pos = s_pos + aligned.prefix_delta
                                teacher_lps_aligned[s_pos] = t_lps_full[t_pos]

                # Skip 0/4 all-fail rollouts in Phase C+D when opsd_weight == 0 (zero RL advantage;
                # hint_wins already provide the learning signal for 0/4 tasks -> ~30-40% faster!)
                is_pass = ep.reward > 0.5
                if (
                    not is_pass
                    and self.cfg.loss.opsd_weight <= 0.0
                    and abs(grpo_adv) <= 1e-8
                ):
                    continue

                # Reference logprobs (base model, zero extra VRAM; assistant-mask filtered for ~5x faster lm_head)
                ref_lps_cpu: Optional[Any] = None
                if self.current_kl_weight > 0.0:
                    s_ids = torch.tensor(
                        [student_traj.input_ids], dtype=torch.long, device=device
                    )
                    with self.model.disable_adapter():
                        ref_lps_cpu = compute_chunked_token_logprobs(
                            self.model,
                            s_ids,
                            chunk_size=self.cfg.loss.chunk_size,
                            requires_grad=False,
                            active_mask=student_traj.assistant_mask,
                        ).cpu()

                token_advs = compute_hybrid_token_advantages(
                    reward=ep.reward,
                    grpo_group_adv=grpo_adv,
                    assistant_mask=student_traj.assistant_mask,
                    turn_indices=student_traj.turn_indices,
                    student_old_logprobs=student_traj.old_logprobs,
                    teacher_logprobs=teacher_lps_aligned,
                    opsd_weight=self.cfg.loss.opsd_weight,
                    grpo_weight=self.cfg.loss.grpo_weight,
                    opsd_adv_clip=self.cfg.loss.opsd_adv_clip,
                    first_error_turn=first_err_turn,
                    gate_by_first_error_turn=self.cfg.loss.gate_opsd_by_first_error_turn,
                )
                scored_domain.append(
                    {
                        "traj": student_traj,
                        "advantages": token_advs,
                        "ref_lps": ref_lps_cpu,
                        "is_pass": is_pass,
                    }
                )

            # Hint-Guided Verified Self-Distillation: score hint-stripped native Qwen3 winning rollouts
            for hw in hint_wins:
                h_traj = build_masked_trajectory(
                    hw.turns, self.tokenizer, max_seq_len=self.cfg.model.max_seq_len
                )
                if sum(h_traj.assistant_mask) == 0:
                    continue
                h_ref_lps: Optional[Any] = None
                if self.current_kl_weight > 0.0:
                    h_ids = torch.tensor(
                        [h_traj.input_ids], dtype=torch.long, device=device
                    )
                    with self.model.disable_adapter():
                        h_ref_lps = compute_chunked_token_logprobs(
                            self.model,
                            h_ids,
                            chunk_size=self.cfg.loss.chunk_size,
                            requires_grad=False,
                            active_mask=h_traj.assistant_mask,
                        ).cpu()
                scored_hint_wins.append({"traj": h_traj, "ref_lps": h_ref_lps})

            # Stage-2 Airline replay: score student Airline rollouts with `airline_frozen`
            scored_replay: List[Dict[str, Any]] = []
            if self.cfg.replay.enabled and replay_eps:
                self.model.set_adapter("airline_frozen")
                for rep in replay_eps:
                    r_traj = build_masked_trajectory(
                        rep.turns, self.tokenizer, max_seq_len=self.cfg.model.max_seq_len
                    )
                    if sum(r_traj.assistant_mask) == 0:
                        continue
                    r_ids = torch.tensor(
                        [r_traj.input_ids], dtype=torch.long, device=device
                    )
                    airline_lps_cpu = compute_chunked_token_logprobs(
                        self.model,
                        r_ids,
                        chunk_size=self.cfg.loss.chunk_size,
                        requires_grad=False,
                        active_mask=r_traj.assistant_mask,
                    ).cpu()
                    scored_replay.append(
                        {"traj": r_traj, "airline_lps": airline_lps_cpu}
                    )

        # --- Phase D: Multi-epoch Student LoRA gradient accumulation & optimizer step ---
        self.model.set_adapter("student")
        self.model.train()

        ppo_epochs = max(1, int(self.cfg.optim.ppo_epochs))
        domain_loss_sum = 0.0
        hint_loss_sum = 0.0
        kl_ref_sum = 0.0
        replay_kl_sum = 0.0
        clip_frac_sum = 0.0
        n_domain_active = max(
            1,
            sum(
                1
                for it in scored_domain
                if it["is_pass"] or any(abs(a) > 1e-8 for a in it["advantages"])
            ),
        )
        # Prevent single-task gradient spikes when skip_all_pass_groups drops 4-5 of 6 groups!
        total_batch_rollouts = sum(len(g) for g in domain_groups)
        n_domain_denom = max(n_domain_active, total_batch_rollouts)
        n_domain_updates = max(1, len(scored_domain))
        n_hint_updates = max(1, len(scored_hint_wins))
        n_replay_updates = max(1, len(scored_replay))

        did_step = False
        kl_w = float(self.current_kl_weight)
        # True Dr.GRPO batch-mean token scale: every token across short empty-<think>
        # and deep-<think> trajectories carries equal per-token gradient weight!
        token_norm_scale: Optional[float] = None
        if bool(self.cfg.loss.dr_grpo_length_unbiased) and scored_domain:
            active_tok_counts = [
                sum(
                    1
                    for m, a in zip(it["traj"].assistant_mask, it["advantages"])
                    if m and abs(a) > 1e-8
                )
                for it in scored_domain
            ]
            nonzero_counts = [c for c in active_tok_counts if c > 0]
            if nonzero_counts:
                token_norm_scale = max(1.0, sum(nonzero_counts) / len(nonzero_counts))
        for _epoch in range(ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            epoch_domain_loss = 0.0
            epoch_hint_loss = 0.0
            epoch_kl_ref = 0.0
            epoch_clip = 0.0
            epoch_replay_kl = 0.0
            epoch_had_grad = False
            run_sft_this_epoch = _epoch == 0 or not bool(
                self.cfg.loss.sft_first_epoch_only
            )
            epoch_pos_sft_w = (
                float(self.cfg.loss.positive_sft_weight) if run_sft_this_epoch else 0.0
            )

            for item in scored_domain:
                traj = item["traj"]
                s_ids = torch.tensor([traj.input_ids], dtype=torch.long, device=device)
                old_lps = torch.tensor(traj.old_logprobs, dtype=torch.float32, device=device)
                advs = torch.tensor(item["advantages"], dtype=torch.float32, device=device)
                mask = torch.tensor(traj.assistant_mask, dtype=torch.float32, device=device)
                ref_lps = (
                    item["ref_lps"].to(device) if item["ref_lps"] is not None else None
                )

                student_lps = compute_chunked_token_logprobs(
                    self.model,
                    s_ids,
                    chunk_size=self.cfg.loss.chunk_size,
                    requires_grad=True,
                    active_mask=mask,
                )
                loss, breakdown = compute_dapo_clipped_loss(
                    student_logprobs=student_lps,
                    old_logprobs=old_lps,
                    advantages=advs,
                    assistant_mask=mask,
                    ref_logprobs=ref_lps,
                    clip_low=self.cfg.loss.clip_low,
                    clip_high=self.cfg.loss.clip_high,
                    kl_ref_weight=kl_w,
                    positive_sft_weight=epoch_pos_sft_w,
                    is_positive_example=bool(item.get("is_pass", False)),
                    normalize_by_active_tokens=self.cfg.loss.normalize_by_active_tokens,
                    token_norm_scale=token_norm_scale,
                )
                (loss / n_domain_denom).backward()
                epoch_had_grad = True
                epoch_domain_loss += breakdown.total_loss
                epoch_kl_ref += breakdown.kl_ref_loss
                epoch_clip += breakdown.clip_fraction

            # Hint-Guided Verified Self-Distillation (100% native Qwen3 tokens, KL-anchored;
            # restricted to epoch 0 when sft_first_epoch_only=True to prevent unclipped NLL compounding!)
            if (
                run_sft_this_epoch
                and scored_hint_wins
                and self.cfg.loss.hint_sft_weight > 0.0
            ):
                for hitem in scored_hint_wins:
                    h_traj = hitem["traj"]
                    h_ids = torch.tensor([h_traj.input_ids], dtype=torch.long, device=device)
                    h_mask = torch.tensor(
                        h_traj.assistant_mask, dtype=torch.float32, device=device
                    )
                    h_denom = h_mask.sum().clamp(min=1.0)
                    student_lps = compute_chunked_token_logprobs(
                        self.model,
                        h_ids,
                        chunk_size=self.cfg.loss.chunk_size,
                        requires_grad=True,
                        active_mask=h_mask,
                    )
                    h_nll = -(student_lps * h_mask).sum() / h_denom
                    h_kl = torch.tensor(0.0, device=device, dtype=torch.float32)
                    if hitem["ref_lps"] is not None and kl_w > 0.0:
                        ref_lps = hitem["ref_lps"].to(device)
                        delta = (ref_lps - student_lps).clamp(-20.0, 20.0)
                        k3 = torch.exp(delta) - delta - 1.0
                        h_kl = (k3 * h_mask).sum() / h_denom
                    h_total = (
                        self.cfg.loss.hint_sft_weight * h_nll
                        + kl_w * h_kl
                    )
                    (h_total / n_hint_updates).backward()
                    epoch_had_grad = True
                    epoch_hint_loss += float(h_nll.detach().item())

            if self.cfg.replay.enabled and scored_replay:
                for ritem in scored_replay:
                    r_traj = ritem["traj"]
                    r_ids = torch.tensor([r_traj.input_ids], dtype=torch.long, device=device)
                    mask = torch.tensor(
                        r_traj.assistant_mask, dtype=torch.float32, device=device
                    )
                    airline_lps = ritem["airline_lps"].to(device)

                    student_lps = compute_chunked_token_logprobs(
                        self.model,
                        r_ids,
                        chunk_size=self.cfg.loss.chunk_size,
                        requires_grad=True,
                        active_mask=mask,
                    )
                    kl_loss = compute_replay_reverse_kl_loss(
                        student_logprobs=student_lps,
                        frozen_airline_logprobs=airline_lps,
                        assistant_mask=mask,
                    )
                    weighted = (
                        self.cfg.replay.replay_kl_weight * kl_loss / n_replay_updates
                    )
                    weighted.backward()
                    epoch_had_grad = True
                    epoch_replay_kl += float(kl_loss.detach().item())

            if epoch_had_grad:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    self.cfg.optim.max_grad_norm,
                )
                self.optimizer.step()
                did_step = True

            domain_loss_sum = epoch_domain_loss
            if run_sft_this_epoch:
                hint_loss_sum = epoch_hint_loss
            kl_ref_sum = epoch_kl_ref
            clip_frac_sum = epoch_clip
            replay_kl_sum = epoch_replay_kl

        if did_step:
            self.scheduler.step()
            self._save_adapter_for_hotswap()

        mean_kl_ref = kl_ref_sum / n_domain_updates if scored_domain else 0.0
        if self.cfg.loss.kl_target > 0.0 and mean_kl_ref > 0.0:
            self.current_kl_weight = update_adaptive_kl_weight(
                current_weight=self.current_kl_weight,
                kl_ref=mean_kl_ref,
                kl_target=self.cfg.loss.kl_target,
                min_weight=self.cfg.loss.kl_min_weight,
                max_weight=self.cfg.loss.kl_max_weight,
            )

        all_eps = [ep for grp in domain_groups for ep in grp]
        valid_eps = [ep for ep in all_eps if ep.terminated_reason != "user_sim_api_error"]
        eval_eps_for_metrics = valid_eps if valid_eps else all_eps
        all_rewards = [ep.reward for ep in eval_eps_for_metrics]
        pass_rate = sum(all_rewards) / max(1, len(all_rewards))
        max_turns_rate = sum(
            1 for ep in eval_eps_for_metrics if ep.terminated_reason == "max_turns"
        ) / max(1, len(eval_eps_for_metrics))
        api_err_count = len(all_eps) - len(valid_eps)
        miss_t = 0
        forced_t = 0
        empty_t = 0
        thk_chars_t = 0
        tot_t = 0
        for ep in eval_eps_for_metrics:
            m, t = episode_missing_close_think_count(ep)
            f_thk, _ = episode_forced_close_think_count(ep)
            emp_t, chars_t, _ = episode_think_stats(ep)
            miss_t += m
            forced_t += f_thk
            empty_t += emp_t
            thk_chars_t += chars_t
            tot_t += t
        replay_pass_rate = (
            sum(ep.reward for ep in replay_eps) / len(replay_eps)
            if replay_eps
            else -1.0
        )

        hs = hint_stats or {}
        return {
            "step": float(self.step),
            "domain_pass_at_1": pass_rate,
            "max_turns_rate": max_turns_rate,
            "missing_close_think_rate": miss_t / max(1, tot_t),
            "forced_close_think_rate": forced_t / max(1, tot_t),
            "avg_think_chars": thk_chars_t / max(1, tot_t),
            "empty_think_rate": empty_t / max(1, tot_t),
            "api_error_eps": float(api_err_count),
            "replay_airline_pass_at_1": replay_pass_rate,
            "domain_loss": domain_loss_sum / n_domain_updates if scored_domain else 0.0,
            "hint_loss": hint_loss_sum / n_hint_updates if scored_hint_wins else 0.0,
            "zero_fail_tasks": float(hs.get("zero_fail_tasks", 0.0)),
            "hint_solved_tasks": float(hs.get("hint_solved_tasks", 0.0)),
            "hint_kept_wins": float(len(scored_hint_wins)),
            "shaped_penalties": float(shaped_penalty_count),
            "kl_ref": mean_kl_ref,
            "kl_ref_weight": float(self.current_kl_weight),
            "replay_kl": replay_kl_sum / n_replay_updates if scored_replay else 0.0,
            "clip_fraction": clip_frac_sum / n_domain_updates if scored_domain else 0.0,
            "num_critiques": float(len(critiques)),
            "lr": float(self.scheduler.get_last_lr()[0]),
        }

    def _log_sample_transcripts(
        self,
        step_num: int,
        domain_groups: Sequence[Sequence[EpisodeResult]],
        critiques: Dict[Tuple[int, int], CritiqueResult],
        max_failures: int = 3,
        max_passes: int = 1,
    ) -> None:
        """Save sample failed (+ critique/corrected_turn) and passing conversations to JSONL."""
        n_fail = 0
        n_pass = 0
        records: List[Dict[str, Any]] = []
        for g_idx, group in enumerate(domain_groups):
            for r_idx, ep in enumerate(group):
                is_pass = ep.reward > 0.5
                if is_pass:
                    if n_pass >= max_passes:
                        continue
                    n_pass += 1
                else:
                    if n_fail >= max_failures:
                        continue
                    n_fail += 1
                crit = critiques.get((g_idx, r_idx))
                rec: Dict[str, Any] = {
                    "step": step_num,
                    "task_id": ep.task_id,
                    "domain": ep.domain,
                    "reward": ep.reward,
                    "terminated_reason": ep.terminated_reason,
                    "num_assistant_turns": ep.num_assistant_turns,
                    "expected_actions": ep.expected_actions,
                    "eval_details": ep.eval_details,
                    "turns": [
                        {"role": t.role, "content": t.content}
                        for t in ep.turns
                        if t.role != "system"
                    ],
                }
                if crit is not None:
                    rec["critique"] = {
                        "first_error_turn": crit.first_error_turn,
                        "violated_rules": crit.violated_rules,
                        "error_summary": crit.error_summary,
                        "recommended_action": crit.recommended_action,
                        "corrected_turn": crit.corrected_turn,
                        "raw_model_used": crit.raw_model_used,
                    }
                records.append(rec)
                if n_fail >= max_failures and n_pass >= max_passes:
                    break
            if n_fail >= max_failures and n_pass >= max_passes:
                break
        if records:
            with self.transcripts_path.open("a", encoding="utf-8") as tf:
                for rec in records:
                    tf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _task_sampling_weight(self, task: Dict[str, Any]) -> float:
        """Adaptive difficulty weight: prioritize 0/4-3/4 Goldilocks tasks, downweight mastered 4/4 tasks."""
        if not self.cfg.data.adaptive_task_sampling:
            return 1.0
        tid = str(task.get("id", ""))
        passes, attempts = self.task_stats.get(tid, (0, 0))
        if attempts == 0:
            return 1.0
        rate = passes / attempts
        if rate >= 0.999:
            return 0.05  # Mastered (100% pass, e.g. 8/8) -> strongly downweight to eliminate zero-gradient waste
        return 2.50  # Active learning band (0%..87.5%, e.g. 0/8..7/8)

    def _weighted_sample(self, pool: Sequence[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        k = min(k, len(pool))
        if k <= 0:
            return []
        if not self.cfg.data.adaptive_task_sampling or not self.task_stats:
            return self.rng.sample(list(pool), k=k)
        remaining = list(pool)
        weights = [self._task_sampling_weight(t) for t in remaining]
        chosen: List[Dict[str, Any]] = []
        for _ in range(k):
            tot = sum(weights)
            if tot <= 0.0:
                idx = self.rng.randrange(len(remaining))
            else:
                r = self.rng.random() * tot
                acc = 0.0
                idx = len(remaining) - 1
                for i, w in enumerate(weights):
                    acc += w
                    if acc >= r:
                        idx = i
                        break
            chosen.append(remaining.pop(idx))
            weights.pop(idx)
        return chosen

    def _sample_domain_batch(self) -> List[Dict[str, Any]]:
        ratio = float(self.cfg.data.official_task_ratio)
        k = min(self.cfg.rollout.tasks_per_step, len(self.train_tasks))
        if ratio >= 1.0 and self.official_tasks:
            k = min(self.cfg.rollout.tasks_per_step, len(self.official_tasks))
            batch = self._weighted_sample(self.official_tasks, k=k)
        elif ratio <= 0.0 and self.synthetic_tasks:
            k = min(self.cfg.rollout.tasks_per_step, len(self.synthetic_tasks))
            batch = self._weighted_sample(self.synthetic_tasks, k=k)
        elif self.official_tasks and self.synthetic_tasks and 0.0 < ratio < 1.0:
            n_off = min(len(self.official_tasks), max(1, round(k * ratio)))
            n_syn = min(len(self.synthetic_tasks), k - n_off)
            batch = self._weighted_sample(self.official_tasks, k=n_off) + self._weighted_sample(
                self.synthetic_tasks, k=n_syn
            )
            self.rng.shuffle(batch)
        else:
            batch = self._weighted_sample(self.train_tasks, k=k)

        # Guarantee at least `min_nonmut_per_batch` refusal/non-mutating tasks so
        # policy-refusal discipline never erodes under mutation-heavy batches.
        min_nonmut = max(0, int(self.cfg.data.min_nonmut_per_batch))
        if min_nonmut > 0 and len(batch) > 0:
            cur_nonmut = sum(1 for t in batch if not task_has_mutating_action(t))
            need = min_nonmut - cur_nonmut
            if need > 0:
                chosen_ids = {str(t.get("id", "")) for t in batch}
                pool_src = (
                    self.official_tasks
                    if ratio >= 1.0 and self.official_tasks
                    else (
                        self.synthetic_tasks
                        if ratio <= 0.0 and self.synthetic_tasks
                        else self.train_tasks
                    )
                )
                nonmut_avail = [
                    t
                    for t in pool_src
                    if not task_has_mutating_action(t)
                    and str(t.get("id", "")) not in chosen_ids
                ]
                mut_positions = [
                    i for i, t in enumerate(batch) if task_has_mutating_action(t)
                ]
                n_swap = min(need, len(nonmut_avail), len(mut_positions))
                if n_swap > 0:
                    # Prefer swapping synthetic mutating slots first to keep official ratio intact
                    mut_positions.sort(
                        key=lambda i: (
                            0 if str(batch[i].get("id", "")).startswith("synth_") else 1
                        )
                    )
                    replacements = self.rng.sample(nonmut_avail, k=n_swap)
                    for pos, rep in zip(mut_positions[:n_swap], replacements):
                        batch[pos] = rep
                    self.rng.shuffle(batch)
        return batch

    def train(self) -> Path:
        """Execute full training loop with Hint-Guided Self-Distillation, T=0.2 dev probe & Drive resume."""
        import shutil

        models_to_check = [self.cfg.user_sim.train_model, self.cfg.critic.model]
        if self.dev_tasks:
            dev_m = self.cfg.data.dev_probe_user_sim_model or self.cfg.user_sim.eval_model
            if dev_m not in models_to_check:
                models_to_check.append(dev_m)
        preflight_gemini_check(models_to_check)

        print(
            f"[{self.cfg.stage_name}] Data split: official_train={len(self.official_tasks)}, "
            f"synthetic={len(self.synthetic_tasks)}, official_ratio={self.cfg.data.official_task_ratio:.2f}, "
            f"internal_dev={len(self.dev_tasks)} (disjoint from train & holdout test)",
            flush=True,
        )

        self._setup_model_and_optimizer()
        self._offload_torch_model()
        self.vllm.start()
        self.vllm.sleep()
        self._load_torch_model_to_gpu()

        # Step 0 baseline dev probe at T=0.2 before any gradient updates
        if self.step == 0 and self.dev_tasks and self.cfg.data.dev_probe_every_steps > 0:
            asyncio.run(self._run_dev_probe(step_num=0))

        while self.step < self.cfg.optim.total_steps:
            batch_tasks = self._sample_domain_batch()
            replay_batch = (
                self.rng.sample(
                    self.replay_tasks,
                    k=min(self.cfg.replay.replay_tasks_per_step, len(self.replay_tasks)),
                )
                if self.cfg.replay.enabled and self.replay_tasks
                else []
            )

            domain_groups, replay_eps, critiques, hint_wins, hint_stats = asyncio.run(
                self._phase_ab_rollouts_and_hint_distill(batch_tasks, replay_batch)
            )
            metrics = self._phase_cd_score_and_update(
                domain_groups,
                critiques,
                replay_eps,
                hint_wins=hint_wins,
                hint_stats=hint_stats,
            )

            self.step += 1
            for g_idx, group in enumerate(domain_groups):
                valid_group = [ep for ep in group if ep.terminated_reason != "user_sim_api_error"]
                if valid_group:
                    tid = str(valid_group[0].task_id)
                    prev_p, prev_n = self.task_stats.get(tid, (0, 0))
                    g_pass = sum(1 for ep in valid_group if ep.reward > 0.5)
                    self.task_stats[tid] = (prev_p + g_pass, prev_n + len(valid_group))
                group_crit = next(
                    (
                        critiques[(g_idx, r_i)]
                        for r_i in range(len(group))
                        if (g_idx, r_i) in critiques
                    ),
                    None,
                )
                for r_idx, ep in enumerate(group):
                    self._append_task_diagnostic(
                        step_num=self.step,
                        split="train_unguided",
                        ep=ep,
                        trial_idx=r_idx,
                        critique=critiques.get((g_idx, r_idx), group_crit if ep.reward <= 0.5 else None),
                    )
            self._log_sample_transcripts(self.step, domain_groups, critiques)
            with self.metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics) + "\n")

            api_err_tag = (
                f" api_err={int(metrics['api_error_eps'])}"
                if int(metrics.get("api_error_eps", 0)) > 0
                else ""
            )
            replay_tag = (
                f" rep_p1={metrics.get('replay_airline_pass_at_1', -1.0):.3f}"
                f" rep_kl={metrics.get('replay_kl', 0.0):.4f}"
                if self.cfg.replay.enabled
                else ""
            )
            print(
                f"[{self.cfg.stage_name}] step={self.step}/{self.cfg.optim.total_steps} "
                f"pass@1={metrics['domain_pass_at_1']:.3f} "
                f"max_t={metrics['max_turns_rate']:.2f} "
                f"miss_thk={metrics['missing_close_think_rate']:.2f} "
                f"frc_thk={metrics['forced_close_think_rate']:.2f} "
                f"thk={metrics.get('avg_think_chars', 0.0):.0f}c/{metrics.get('empty_think_rate', 0.0) * 100:.0f}%emp "
                f"hint_solve={int(metrics['hint_solved_tasks'])}/{int(metrics['zero_fail_tasks'])} "
                f"hint_loss={metrics['hint_loss']:.3f} "
                f"sh_pen={int(metrics.get('shaped_penalties', 0))} "
                f"kl_ref={metrics['kl_ref']:.4f} "
                f"kl_w={metrics.get('kl_ref_weight', self.current_kl_weight):.4f} "
                f"clip={metrics['clip_fraction']:.3f} "
                f"critiques={int(metrics['num_critiques'])}{replay_tag}{api_err_tag}",
                flush=True,
            )

            if self.step % self.cfg.checkpoint.save_every_steps == 0:
                self._save_checkpoint(final=False)

            if (
                self.dev_tasks
                and self.cfg.data.dev_probe_every_steps > 0
                and (
                    self.step % self.cfg.data.dev_probe_every_steps == 0
                    or self.step == self.cfg.optim.total_steps
                )
            ):
                asyncio.run(self._run_dev_probe(step_num=self.step))

        # Always save `final_student` alongside `best/` so holdout eval can compare both cleanly!
        self._save_checkpoint(custom_name="final_student", save_optimizer=False)
        # Export `best/` as frozen adapter if a trained step beat Step 0 on dev, else export final step
        final_step_dir = self._save_checkpoint(final=True)
        if self.best_ckpt_dir is not None and self.best_ckpt_dir.exists() and self.best_dev_step > 0:
            export_dir = self.output_dir / self.cfg.checkpoint.export_frozen_name
            if export_dir.exists():
                shutil.rmtree(export_dir)
            shutil.copytree(self.best_ckpt_dir, export_dir)
            print(
                f"Finished {self.cfg.stage_name}! Exported BEST dev checkpoint "
                f"(step {self.best_dev_step}, dev_pass@1={self.best_dev_score[1]*100:.1f}%) to: {export_dir}",
                flush=True,
            )
            return export_dir

        print(
            f"Finished {self.cfg.stage_name}! Exported final adapter to: {final_step_dir}",
            flush=True,
        )
        return final_step_dir
