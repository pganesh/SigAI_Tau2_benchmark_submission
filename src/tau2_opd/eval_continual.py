"""Official continual learning evaluation: pass@1, pass^k, and Backward Transfer (BWT).

Computes tau-bench's exact combinatorial pass^k metric:
    pass^k = (1 / N) * sum_i C(c_i, k) / C(n_trials, k)
where c_i is the number of successful trials out of n_trials on task i.
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import ModelConfig, RolloutConfig, UserSimConfig
from .env_wrapper import Tau2DomainRunner
from .rollout_vllm import VLLMRolloutManager


@dataclass
class DomainMetrics:
    domain: str
    num_tasks: int
    trials_per_task: int
    pass_at_1: float
    pass_pow_k: float
    k: int


def compute_pass_at_1(task_success_counts: Sequence[int], trials: int) -> float:
    if not task_success_counts or trials <= 0:
        return 0.0
    return sum(c / trials for c in task_success_counts) / len(task_success_counts)


def compute_pass_pow_k(task_success_counts: Sequence[int], trials: int, k: int) -> float:
    """Unbiased tau-bench pass^k: probability that all k independent trials succeed."""
    if not task_success_counts or trials < k or k <= 0:
        return 0.0
    denom = math.comb(trials, k)
    total = 0.0
    for c in task_success_counts:
        if c >= k:
            total += math.comb(c, k) / denom
    return total / len(task_success_counts)


def compute_backward_transfer(
    airline_after_stage1: float, airline_after_stage2: float
) -> float:
    """BWT = Airline_Stage2 - Airline_Stage1 (closer to 0 or positive = no forgetting)."""
    return airline_after_stage2 - airline_after_stage1


def render_continual_eval_table(
    results: Dict[str, Dict[str, DomainMetrics]],
) -> str:
    """Render a GitHub-flavored Markdown comparison table across checkpoints (2- or 3-domain)."""
    has_retail = any("retail" in dom_map for dom_map in results.values())
    if has_retail:
        lines = [
            "| Checkpoint | Airline `pass@1` | Airline `pass^k` | Retail `pass@1` | Retail `pass^k` | Telecom `pass@1` | Telecom `pass^k` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for ckpt_name, dom_map in results.items():
            a = dom_map.get("airline")
            r = dom_map.get("retail")
            t = dom_map.get("telecom")
            a1 = f"{a.pass_at_1 * 100:.1f}%" if a else "—"
            ak = f"{a.pass_pow_k * 100:.1f}%" if a else "—"
            r1 = f"{r.pass_at_1 * 100:.1f}%" if r else "—"
            rk = f"{r.pass_pow_k * 100:.1f}%" if r else "—"
            t1 = f"{t.pass_at_1 * 100:.1f}%" if t else "—"
            tk = f"{t.pass_pow_k * 100:.1f}%" if t else "—"
            lines.append(f"| **{ckpt_name}** | {a1} | {ak} | {r1} | {rk} | {t1} | {tk} |")
    else:
        lines = [
            "| Checkpoint | Airline `pass@1` | Airline `pass^k` | Telecom `pass@1` | Telecom `pass^k` |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for ckpt_name, dom_map in results.items():
            a = dom_map.get("airline")
            t = dom_map.get("telecom")
            a1 = f"{a.pass_at_1 * 100:.1f}%" if a else "—"
            ak = f"{a.pass_pow_k * 100:.1f}%" if a else "—"
            t1 = f"{t.pass_at_1 * 100:.1f}%" if t else "—"
            tk = f"{t.pass_pow_k * 100:.1f}%" if t else "—"
            lines.append(f"| **{ckpt_name}** | {a1} | {ak} | {t1} | {tk} |")

    s1_map = results.get("Stage 1 (Airline)")
    s2_map = results.get("Stage 2 (Telecom + Replay)") or results.get("Stage 2 (Retail + Replay)")
    if s1_map and s2_map:
        s1 = s1_map.get("airline")
        s2 = s2_map.get("airline")
        if s1 and s2:
            bwt1 = compute_backward_transfer(s1.pass_at_1, s2.pass_at_1) * 100
            bwtk = compute_backward_transfer(s1.pass_pow_k, s2.pass_pow_k) * 100
            lines.append("")
            lines.append(
                f"**Airline Backward Transfer (BWT):** "
                f"`pass@1` = {bwt1:+.1f} pts | `pass^{s1.k}` = {bwtk:+.1f} pts"
            )
    return "\n".join(lines)


async def evaluate_checkpoint_on_domain(
    vllm_mgr: VLLMRolloutManager,
    adapter_path: Optional[str],
    domain: str,
    holdout_ids_path: str | Path,
    user_sim_cfg: UserSimConfig,
    trials: int = 4,
    chunk_tasks: int = 8,
    eval_mode: bool = False,
    label: str = "",
    transcripts_path: Optional[str | Path] = None,
    eval_all_official: bool = False,
) -> DomainMetrics:
    """Evaluate one checkpoint on official holdout test split (or all official tasks when eval_all_official=True)."""
    import time
    from .data_gen import ensure_tau2_data_dir, silence_tau2_logs

    silence_tau2_logs()
    ensure_tau2_data_dir()
    from tau2.registry import registry  # type: ignore

    all_official = [
        t.model_dump() if hasattr(t, "model_dump") else dict(t)
        for t in registry.get_tasks_loader(domain)()
    ]
    if eval_all_official:
        test_tasks = all_official
    else:
        holdout = json.loads(Path(holdout_ids_path).read_text(encoding="utf-8"))
        test_ids = set(holdout[domain]["test_task_ids"])
        test_tasks = [t for t in all_official if str(t.get("id")) in test_ids]

    vllm_mgr.set_lora_adapter(adapter_path)
    runner = Tau2DomainRunner(domain=domain, user_sim_cfg=user_sim_cfg, eval_mode=eval_mode)

    t_path = Path(transcripts_path) if transcripts_path else None
    if t_path is not None:
        t_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    counts: List[int] = [0] * len(test_tasks)
    done_eps = 0
    total_eps = len(test_tasks) * trials
    tag = label or (Path(adapter_path).name if adapter_path else "Base")

    async def _run_one(t_idx: int, trial_idx: int, task: Dict[str, Any]):
        ep = await runner.run_episode(task, vllm_mgr.generate_turn)
        return t_idx, trial_idx, ep

    for start in range(0, len(test_tasks), max(1, chunk_tasks)):
        batch = list(enumerate(test_tasks[start : start + chunk_tasks], start=start))
        futs = [
            asyncio.create_task(_run_one(t_idx, tr_idx, task))
            for t_idx, task in batch
            for tr_idx in range(trials)
        ]
        for fut in asyncio.as_completed(futs):
            t_idx, trial_idx, ep = await fut
            reward = ep.reward
            reason = ep.terminated_reason
            n_turns = len(ep.turns)
            done_eps += 1
            if reward > 0.5:
                counts[t_idx] += 1
            if t_path is not None:
                record = {
                    "checkpoint": tag,
                    "domain": domain,
                    "task_idx": t_idx,
                    "task_id": ep.task_id,
                    "trial": trial_idx,
                    "reward": reward,
                    "terminated_reason": reason,
                    "num_assistant_turns": ep.num_assistant_turns,
                    "expected_actions": ep.expected_actions,
                    "eval_details": ep.eval_details,
                    "turns": [
                        {"role": t.role, "content": t.content}
                        for t in ep.turns
                        if t.role != "system"
                    ],
                }
                with t_path.open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps(record, ensure_ascii=False) + "\n")
            running_p1 = sum(counts) / done_eps
            print(
                f"  [{tag}|{domain}] ep {done_eps:2d}/{total_eps} task={t_idx:2d} "
                f"r={reward:.0f} turns={n_turns:2d} ({reason}) | "
                f"running pass@1={running_p1 * 100:.1f}% ({time.time() - t0:.0f}s)",
                flush=True,
            )

    p1 = compute_pass_at_1(counts, trials)
    pk = compute_pass_pow_k(counts, trials, k=trials)
    print(
        f"==> [{tag}|{domain}] pass@1={p1 * 100:.1f}% | pass^{trials}={pk * 100:.1f}% "
        f"({time.time() - t0:.0f}s)",
        flush=True,
    )
    return DomainMetrics(
        domain=domain,
        num_tasks=len(test_tasks),
        trials_per_task=trials,
        pass_at_1=p1,
        pass_pow_k=pk,
        k=trials,
    )
