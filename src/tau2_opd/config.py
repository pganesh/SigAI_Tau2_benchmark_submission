"""Typed configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class ModelConfig:
    base_model_id: str = "Qwen/Qwen3.5-9B"
    dtype: str = "bfloat16"
    enable_thinking: bool = True
    max_think_tokens_per_turn: int = 768
    max_seq_len: int = 16384
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class CriticConfig:
    provider: str = "google-genai"
    model: str = "gemini-4-neon"
    fallback_model: str = "gemini-4-hydrogen"
    thinking_level: str = "low"
    max_concurrency: int = 8
    temperature: float = 0.2
    max_output_tokens: int = 4096


@dataclass
class UserSimConfig:
    provider: str = "google-genai"
    train_model: str = "gemini-3.5-flash-lite"
    eval_model: str = "gemini-4-neon"
    temperature: float = 0.3
    max_turns: int = 20


@dataclass
class RolloutConfig:
    tasks_per_step: int = 8
    group_size: int = 4
    temperature: float = 0.7
    top_p: float = 0.95
    max_new_tokens_per_turn: int = 1408
    vllm_gpu_memory_utilization: float = 0.80
    vllm_sleep_level: int = 1
    enable_prefix_caching: bool = True
    max_batch_size: int = 32
    batch_wait_ms: int = 60


@dataclass
class LossConfig:
    opsd_weight: float = 0.0
    grpo_weight: float = 1.5
    positive_sft_weight: float = 0.12
    hint_distill_enabled: bool = True
    hint_rollouts_per_task: int = 4
    hint_sft_weight: float = 0.18
    max_hint_wins_per_task: int = 1
    hint_max_pass_rate: float = 0.0  # 0.0 = 0/8 only; 0.25 = 0/8, 1/8, and 2/8 hard tasks
    opsd_adv_clip: float = 3.0
    gate_opsd_by_first_error_turn: bool = True
    normalize_by_active_tokens: bool = True
    clip_low: float = 0.20
    clip_high: float = 0.28
    kl_ref_weight: float = 0.04
    kl_target: float = 0.0
    kl_min_weight: float = 0.005
    kl_max_weight: float = 0.12
    sft_first_epoch_only: bool = True
    chunk_size: int = 512
    skip_all_pass_groups: bool = False
    dr_grpo_length_unbiased: bool = True
    shaping_enabled: bool = True
    penalty_dropped_rt_legs: float = 0.50
    penalty_spurious_mutation: float = 0.25
    penalty_missed_mutation: float = 0.25
    penalty_premature_transfer: float = 0.25
    penalty_max_turns_loop: float = 0.25
    penalty_runaway_think: float = 0.15
    penalty_placeholder_args: float = 0.20
    bonus_partial_env_assertions: float = 0.25


@dataclass
class OptimConfig:
    lr: float = 2.5e-5
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    total_steps: int = 15
    warmup_steps: int = 2
    ppo_epochs: int = 2
    use_8bit_adam: bool = True


@dataclass
class DataConfig:
    train_tasks_path: str = "data/airline_synth_only_train.json"
    holdout_ids_path: str = "data/holdout_ids.json"
    official_task_ratio: float = 1.0
    dev_probe_num_tasks: int = 8
    dev_probe_synth_tasks: int = 0
    dev_probe_every_steps: int = 5
    dev_probe_trials: int = 2
    dev_probe_temperature: float = 0.2
    dev_probe_user_sim_model: Optional[str] = None
    best_ckpt_min_step: int = 0
    adaptive_task_sampling: bool = True
    min_nonmut_per_batch: int = 0


@dataclass
class ReplayConfig:
    enabled: bool = False
    domain: str = "airline"
    airline_frozen_adapter_path: Optional[str] = None
    replay_tasks_path: Optional[str] = None
    replay_tasks_per_step: int = 0
    replay_group_size: int = 0
    replay_kl_weight: float = 0.75


@dataclass
class CheckpointConfig:
    output_dir: str = "checkpoints/stage1_airline"
    init_adapter_path: Optional[str] = None
    save_every_steps: int = 10
    export_frozen_name: str = "airline_frozen"
    seed: int = 42


@dataclass
class TrainConfig:
    stage_name: str = "stage1_airline"
    domain: str = "airline"
    model: ModelConfig = field(default_factory=ModelConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    user_sim: UserSimConfig = field(default_factory=UserSimConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    def validate(self) -> None:
        if self.domain not in {"airline", "telecom", "retail"}:
            raise ValueError(f"Unsupported domain: {self.domain}")
        if self.rollout.group_size < 1:
            raise ValueError("rollout.group_size must be >= 1")
        if self.loss.chunk_size < 16:
            raise ValueError("loss.chunk_size must be >= 16")
        if self.replay.enabled:
            if not self.replay.airline_frozen_adapter_path:
                raise ValueError(
                    "replay.enabled=True requires replay.airline_frozen_adapter_path"
                )
            if not self.replay.replay_tasks_path:
                raise ValueError(
                    "replay.enabled=True requires replay.replay_tasks_path"
                )
            if self.replay.replay_tasks_per_step <= 0:
                raise ValueError("replay.replay_tasks_per_step must be > 0")


def load_config(path: str | Path) -> TrainConfig:
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = TrainConfig(
        stage_name=raw.get("stage_name", "stage1_airline"),
        domain=raw.get("domain", "airline"),
        model=ModelConfig(**raw.get("model", {})),
        critic=CriticConfig(**raw.get("critic", {})),
        user_sim=UserSimConfig(**raw.get("user_sim", {})),
        rollout=RolloutConfig(**raw.get("rollout", {})),
        loss=LossConfig(**raw.get("loss", {})),
        optim=OptimConfig(**raw.get("optim", {})),
        data=DataConfig(**raw.get("data", {})),
        replay=ReplayConfig(**raw.get("replay", {})),
        checkpoint=CheckpointConfig(**raw.get("checkpoint", {})),
    )
    cfg.validate()
    return cfg
