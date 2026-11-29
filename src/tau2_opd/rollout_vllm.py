"""Single-GPU batched vLLM rollout manager with prefix caching, sleep-mode, & <think> cap.

Performance & Memory design for 1x 80GB Colab (A100/H100):
  - **Dynamic Micro-Batching:** Concurrent episodes calling `await generate_turn(...)`
    are automatically coalesced into batched `LLM.generate(prompts, ...)` calls (up to
    `max_batch_size=32`), feeding vLLM's continuous batching scheduler instead of
    serializing at batch_size=1 (~15-20x rollout speedup!).
  - **Prefix Caching (`enable_prefix_caching=True`):** The 7.7k-char Airline / 23.3k-char
    Telecom system prompt KV cache is computed once and reused across all concurrent
    episodes and turns.
  - **Two-Stage `<think>` Budget Enforcement:** Stage 1 caps thinking tokens across the
    whole batch; only trajectories needing post-`</think>` continuation run in a single
    batched Stage 2 call.
  - **Sleep/Wake VRAM Sharing:** Before Phase C/D (PyTorch teacher scoring & LoRA
    backward pass), `engine.sleep(level=2)` releases ~75GB+ VRAM cleanly for PyTorch;
    after Phase D, `engine.wake_up()` resumes with the updated LoRA adapter hot-swapped.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import ModelConfig, RolloutConfig
from .env_wrapper import AgentStepOutput


def render_qwen3_prompt(
    messages: List[Dict[str, str]], enable_thinking: bool = True
) -> str:
    """Render ChatML prompt ending with `<|im_start|>assistant\\n` (+ optional `<think>`)."""
    parts: List[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    if not enable_thinking:
        parts.append("<think>\n\n</think>\n")
    return "".join(parts)


class VLLMRolloutManager:
    """Manages a single-GPU vLLM engine with batched rollouts, LoRA hot-swap, & sleep-mode."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        rollout_cfg: RolloutConfig,
        llm_override: Optional[Any] = None,
        sampling_params_cls: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.model_cfg = model_cfg
        self.rollout_cfg = rollout_cfg
        self._llm: Any = llm_override
        self._sampling_params_cls = sampling_params_cls
        self._lora_version: int = 0
        self._current_lora_path: Optional[str] = None
        self._is_asleep: bool = False
        self._temp_override: Optional[float] = None

        # Dynamic async micro-batcher state (cooperative single-loop safe)
        self._pending: List[Tuple[str, asyncio.Future[AgentStepOutput]]] = []
        self._flush_task: Optional[asyncio.Task[None]] = None
        self._batch_wait_s: float = max(0.0, rollout_cfg.batch_wait_ms / 1000.0)
        self._max_batch_size: int = max(1, rollout_cfg.max_batch_size)

    def start(self) -> None:
        if self._llm is not None:
            return
        from vllm import LLM  # type: ignore

        self._llm = LLM(
            model=self.model_cfg.base_model_id,
            dtype=self.model_cfg.dtype,
            max_model_len=self.model_cfg.max_seq_len,
            gpu_memory_utilization=self.rollout_cfg.vllm_gpu_memory_utilization,
            enable_prefix_caching=self.rollout_cfg.enable_prefix_caching,
            enable_lora=True,
            max_lora_rank=max(64, self.model_cfg.lora_r),
            enable_sleep_mode=True,
            trust_remote_code=True,
        )
        self._is_asleep = False

    def set_temperature_override(self, temperature: Optional[float]) -> None:
        """Temporarily override rollout sampling temperature (e.g. 0.2 for dev probe)."""
        self._temp_override = temperature

    def _effective_temperature(self) -> float:
        return (
            float(self._temp_override)
            if self._temp_override is not None
            else float(self.rollout_cfg.temperature)
        )

    def set_lora_adapter(self, adapter_dir: Optional[str | Path]) -> None:
        if adapter_dir is None:
            self._current_lora_path = None
        else:
            self._current_lora_path = str(adapter_dir)
            self._lora_version += 1

    def sleep(self) -> None:
        if self._llm is not None and not self._is_asleep:
            self._llm.sleep(level=self.rollout_cfg.vllm_sleep_level)
            self._is_asleep = True

    def wake_up(self) -> None:
        if self._llm is not None and self._is_asleep:
            if self.rollout_cfg.vllm_sleep_level >= 2:
                # Level 2 discards weights; reload them explicitly so model isn't zeroed!
                self._llm.wake_up(tags=["weights"])
                self._llm.collective_rpc("reload_weights")
                self._llm.wake_up(tags=["kv_cache"])
            else:
                self._llm.wake_up()
            self._is_asleep = False

    def _get_sampling_params_cls(self) -> Callable[..., Any]:
        if self._sampling_params_cls is not None:
            return self._sampling_params_cls
        from vllm import SamplingParams  # type: ignore

        return SamplingParams

    def _make_lora_request(self) -> Any:
        if not self._current_lora_path:
            return None
        from vllm.lora.request import LoRARequest  # type: ignore

        return LoRARequest(
            lora_name=f"student_v{self._lora_version}",
            lora_int_id=self._lora_version,
            lora_path=self._current_lora_path,
        )

    def _call_llm_generate(
        self, prompts: Sequence[str], sampling_params: Any, lora_req: Any
    ) -> List[Any]:
        """Invoke vLLM batch generate with `use_tqdm=False` (fallback if mocked/older)."""
        try:
            return list(
                self._llm.generate(
                    list(prompts),
                    sampling_params,
                    lora_request=lora_req,
                    use_tqdm=False,
                )
            )
        except TypeError:
            return list(
                self._llm.generate(
                    list(prompts),
                    sampling_params,
                    lora_request=lora_req,
                )
            )

    def _prompt_token_len(self, text: str) -> int:
        tokenizer = self._llm.get_tokenizer()
        return len(tokenizer.encode(text, add_special_tokens=False))

    def _generate_batch_sync(self, prompts: Sequence[str]) -> List[AgentStepOutput]:
        """Generate one assistant turn for a batch of prompts with `<think>` & context caps.

        Context-length safety:
          - Every prompt is checked against `max_seq_len` BEFORE calling vLLM so a single
            runaway episode can never raise `VLLMValidationError` and crash the batch.
          - Prompts with fewer than 32 tokens of remaining context return an empty
            `AgentStepOutput` so `env_wrapper` terminates only that episode cleanly.

        Two-stage batched generation when `enable_thinking=True`:
          1. Run active prompts in one batched vLLM call capped at `max_think_tokens_per_turn`
             with `stop=["</think>", "<|im_end|>"]`.
          2. For the subset that did not finish with `<|im_end|>` and still has context
             headroom, ensure `</think>\\n` is closed and run ONE batched Stage 2 call.
        """
        if not prompts:
            return []

        SamplingParams = self._get_sampling_params_cls()
        if self._llm is None:
            self.start()
        if self._is_asleep:
            self.wake_up()

        lora_req = self._make_lora_request()
        max_len = self.model_cfg.max_seq_len
        safety_margin = 16
        final_results: List[Optional[AgentStepOutput]] = [None] * len(prompts)

        # Standard single-pass batched generation when thinking is disabled
        if not (
            self.model_cfg.enable_thinking
            and self.model_cfg.max_think_tokens_per_turn > 0
        ):
            active_indices: List[int] = []
            active_prompts: List[str] = []
            active_params: List[Any] = []
            for idx, p in enumerate(prompts):
                avail = max_len - safety_margin - self._prompt_token_len(p)
                if avail < 32:
                    final_results[idx] = AgentStepOutput(
                        text="", token_ids=[], logprobs=[]
                    )
                    continue
                active_indices.append(idx)
                active_prompts.append(p)
                active_params.append(
                    SamplingParams(
                        temperature=self._effective_temperature(),
                        top_p=self.rollout_cfg.top_p,
                        max_tokens=min(self.rollout_cfg.max_new_tokens_per_turn, avail),
                        stop=["<|im_end|>"],
                        include_stop_str_in_output=True,
                        logprobs=1,
                    )
                )
            if active_prompts:
                outs = self._call_llm_generate(active_prompts, active_params, lora_req)
                for idx, out in zip(active_indices, outs):
                    comp = out.outputs[0]
                    ids, lps = _extract_ids_and_logprobs(comp)
                    final_results[idx] = AgentStepOutput(
                        text=comp.text.replace("<|im_end|>", ""),
                        token_ids=ids,
                        logprobs=lps,
                        token_mask=[1] * len(ids),
                    )
            return [
                r if r is not None else AgentStepOutput(text="", token_ids=[], logprobs=[])
                for r in final_results
            ]

        # Stage 1: context-safe batched generation up to think cap
        s1_indices: List[int] = []
        s1_prompts: List[str] = []
        s1_params_list: List[Any] = []
        for idx, p in enumerate(prompts):
            avail = max_len - safety_margin - self._prompt_token_len(p)
            if avail < 32:
                final_results[idx] = AgentStepOutput(
                    text="", token_ids=[], logprobs=[]
                )
                continue
            s1_indices.append(idx)
            s1_prompts.append(p)
            s1_params_list.append(
                SamplingParams(
                    temperature=self._effective_temperature(),
                    top_p=self.rollout_cfg.top_p,
                    max_tokens=min(self.model_cfg.max_think_tokens_per_turn, avail),
                    stop=["</think>", "<|im_end|>"],
                    include_stop_str_in_output=True,
                    logprobs=1,
                )
            )

        if not s1_prompts:
            return [
                r if r is not None else AgentStepOutput(text="", token_ids=[], logprobs=[])
                for r in final_results
            ]

        outs1 = self._call_llm_generate(s1_prompts, s1_params_list, lora_req)

        stage2_indices: List[int] = []
        stage2_prompts: List[str] = []
        stage2_params_list: List[Any] = []
        stage1_cache: Dict[int, Tuple[str, List[int], List[float], str, bool]] = {}
        tokenizer = self._llm.get_tokenizer()

        for idx, prompt, out1 in zip(s1_indices, s1_prompts, outs1):
            comp1 = out1.outputs[0]
            text1 = comp1.text
            ids1, lps1 = _extract_ids_and_logprobs(comp1)

            # Already completed the full turn before/without hitting think cap
            if "<|im_end|>" in text1 or (
                getattr(comp1, "finish_reason", None) == "stop"
                and "</think>" not in text1
            ):
                final_results[idx] = AgentStepOutput(
                    text=text1.replace("<|im_end|>", ""),
                    token_ids=ids1,
                    logprobs=lps1,
                    token_mask=[1] * len(ids1),
                )
                continue

            forced_close = ""
            hit_think_cap = False
            if "</think>" not in text1:
                forced_close = "\n</think>\n"
                hit_think_cap = True
            elif not text1.endswith("\n"):
                forced_close = "\n"

            p2 = prompt + text1 + forced_close
            avail2 = max_len - safety_margin - self._prompt_token_len(p2)
            if avail2 < 16:
                close_ids = (
                    list(tokenizer.encode(forced_close, add_special_tokens=False))
                    if forced_close
                    else []
                )
                final_results[idx] = AgentStepOutput(
                    text=(text1 + forced_close).replace("<|im_end|>", ""),
                    token_ids=ids1 + close_ids,
                    logprobs=lps1 + [0.0] * len(close_ids),
                    token_mask=[1] * len(ids1) + [0] * len(close_ids),
                    forced_close_think=hit_think_cap,
                )
                continue

            remaining = min(
                max(128, self.rollout_cfg.max_new_tokens_per_turn - len(ids1)),
                avail2,
            )
            stage2_indices.append(idx)
            stage2_prompts.append(p2)
            stage2_params_list.append(
                SamplingParams(
                    temperature=self._effective_temperature(),
                    top_p=self.rollout_cfg.top_p,
                    max_tokens=remaining,
                    stop=["<|im_end|>"],
                    include_stop_str_in_output=True,
                    logprobs=1,
                )
            )
            stage1_cache[idx] = (text1, ids1, lps1, forced_close, hit_think_cap)

        # Stage 2: single batched continuation call for all non-finished items
        if stage2_prompts:
            outs2 = self._call_llm_generate(
                stage2_prompts, stage2_params_list, lora_req
            )
            for idx, out2 in zip(stage2_indices, outs2):
                text1, ids1, lps1, forced_close, hit_think_cap = stage1_cache[idx]
                comp2 = out2.outputs[0]
                text2 = comp2.text
                ids2, lps2 = _extract_ids_and_logprobs(comp2)

                if forced_close:
                    close_ids = list(
                        tokenizer.encode(forced_close, add_special_tokens=False)
                    )
                    all_ids = ids1 + close_ids + ids2
                    all_lps = lps1 + [0.0] * len(close_ids) + lps2
                    # Strictly mask out harness-injected </think> / newline tokens
                    all_mask = [1] * len(ids1) + [0] * len(close_ids) + [1] * len(ids2)
                else:
                    all_ids = ids1 + ids2
                    all_lps = lps1 + lps2
                    all_mask = [1] * len(all_ids)

                full_text = (text1 + forced_close + text2).replace("<|im_end|>", "")
                final_results[idx] = AgentStepOutput(
                    text=full_text,
                    token_ids=all_ids,
                    logprobs=all_lps,
                    token_mask=all_mask,
                    forced_close_think=hit_think_cap,
                )

        return [
            r if r is not None else AgentStepOutput(text="", token_ids=[], logprobs=[])
            for r in final_results
        ]

    async def _drain_loop(self) -> None:
        """Coalesce queued turn requests into batched vLLM GPU calls."""
        try:
            while self._pending:
                if (
                    self._batch_wait_s > 0.0
                    and len(self._pending) < self._max_batch_size
                ):
                    await asyncio.sleep(self._batch_wait_s)

                batch = self._pending[: self._max_batch_size]
                del self._pending[: self._max_batch_size]
                if not batch:
                    break

                prompts = [p for p, _ in batch]
                try:
                    outputs = await asyncio.to_thread(
                        self._generate_batch_sync, prompts
                    )
                    if len(outputs) != len(batch):
                        raise RuntimeError(
                            f"vLLM batch size mismatch: sent {len(batch)}, got {len(outputs)}"
                        )
                    for (_, fut), out in zip(batch, outputs):
                        if not fut.done():
                            fut.set_result(out)
                except Exception as exc:
                    for _, fut in batch:
                        if not fut.done():
                            fut.set_exception(exc)
        finally:
            self._flush_task = None
            if self._pending:
                loop = asyncio.get_running_loop()
                self._flush_task = loop.create_task(self._drain_loop())

    async def generate_turn(self, messages: List[Dict[str, str]]) -> AgentStepOutput:
        """Async `PolicyFn` that dynamically micro-batches concurrent episode turns."""
        prompt = render_qwen3_prompt(
            messages, enable_thinking=self.model_cfg.enable_thinking
        )
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[AgentStepOutput] = loop.create_future()
        self._pending.append((prompt, fut))
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = loop.create_task(self._drain_loop())
        return await fut


def _extract_ids_and_logprobs(completion_output: Any) -> Tuple[List[int], List[float]]:
    token_ids = list(completion_output.token_ids)
    logprobs: List[float] = []
    raw_lps = completion_output.logprobs or []
    for idx, tid in enumerate(token_ids):
        lp_val = 0.0
        if idx < len(raw_lps) and raw_lps[idx] and tid in raw_lps[idx]:
            entry = raw_lps[idx][tid]
            lp_val = float(entry.logprob if hasattr(entry, "logprob") else entry)
        logprobs.append(lp_val)
    return token_ids, logprobs
