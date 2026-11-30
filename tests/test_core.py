"""CPU unit tests for masking, OPSD alignment, critic parsing, losses, leakage, and eval."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Sequence

from tau2_opd.critic import CritiqueResult, parse_critique_json
from tau2_opd.data_gen import assert_no_holdout_leakage
from tau2_opd.env_wrapper import parse_qwen3_tool_calls
from tau2_opd.eval_continual import (
    DomainMetrics,
    compute_backward_transfer,
    compute_pass_at_1,
    compute_pass_pow_k,
    render_continual_eval_table,
)
from tau2_opd.losses import (
    compute_dr_grpo_group_advantages,
    compute_hybrid_token_advantages,
    schulman_k3_kl_scalar,
    should_skip_group_for_all_pass,
)
from tau2_opd.masking import (
    ChatTurn,
    build_masked_trajectory,
    build_privileged_teacher_pair,
    enforce_think_budget_text,
)


class ByteTokenizer:
    """Deterministic byte-level tokenizer for zero-dependency CPU testing."""

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return bytes(ids).decode("utf-8", errors="replace")


class TestMaskingAndAlignment(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = ByteTokenizer()

    def test_dual_control_telecom_masking_excludes_user_and_tools(self) -> None:
        turns = [
            ChatTurn(role="system", content="Telecom policy rules."),
            ChatTurn(role="user", content="My mobile data stopped working."),
            ChatTurn(
                role="assistant",
                content='<think>Check customer line first.</think>\n<tool_call>{"name": "get_line", "arguments": {"id": "1"}}</tool_call>',
            ),
            ChatTurn(role="tool", content='{"status": "active", "roaming": false}'),
            ChatTurn(
                role="assistant",
                content="<think>Ask user to toggle airplane mode.</think>\nPlease toggle airplane mode off.",
            ),
            # Telecom dual-control user device tool output MUST be masked out (0)
            ChatTurn(
                role="user_tool_result",
                content="[User ran device tool `toggle_airplane_mode` -> ok]",
            ),
            ChatTurn(role="user", content="Done, it works now!"),
        ]
        traj = build_masked_trajectory(turns, self.tok, max_seq_len=4096)

        masked_text = self.tok.decode(
            [tid for tid, m in zip(traj.input_ids, traj.assistant_mask) if m == 1]
        )
        # Assistant tokens ARE present in masked text
        self.assertIn("Check customer line first.", masked_text)
        self.assertIn("Please toggle airplane mode off.", masked_text)
        # System, user, tool, and user_tool_result tokens MUST NOT be masked in
        self.assertNotIn("Telecom policy rules.", masked_text)
        self.assertNotIn("My mobile data stopped working.", masked_text)
        self.assertNotIn("roaming", masked_text)
        self.assertNotIn("toggle_airplane_mode", masked_text)
        self.assertNotIn("Done, it works now!", masked_text)

        # Crucially, user_tool_result MUST NOT appear in student input_ids at all
        # (it is never visible to vLLM during rollout; including it causes clip mismatch & leakage)
        full_student_text = self.tok.decode(traj.input_ids)
        self.assertNotIn("toggle_airplane_mode", full_student_text)
        self.assertIn("Done, it works now!", full_student_text)

        # Turn indices track 0 and 1 cleanly for the two assistant turns
        distinct_turns = sorted(set(t for t, m in zip(traj.turn_indices, traj.assistant_mask) if m == 1))
        self.assertEqual(distinct_turns, [0, 1])

    def test_privileged_teacher_exact_suffix_alignment(self) -> None:
        base_sys = "Airline policy: Basic Economy cannot be modified."
        turns = [
            ChatTurn(role="system", content=base_sys),
            ChatTurn(role="user", content="Change my Basic Economy flight."),
            ChatTurn(role="assistant", content="<think>Sure!</think>\nI can change it."),
        ]
        student_traj = build_masked_trajectory(turns, self.tok, max_seq_len=4096)
        pair = build_privileged_teacher_pair(
            student_traj=student_traj,
            base_system_prompt=base_sys,
            privileged_guidance="Turn 0 violated Basic Economy policy. Politely refuse.",
            tokenizer=self.tok,
            max_seq_len=4096,
        )
        self.assertGreater(pair.prefix_delta, 0)
        for s_pos, m in enumerate(pair.student.assistant_mask):
            if m == 1:
                t_pos = s_pos + pair.prefix_delta
                self.assertEqual(pair.teacher_assistant_mask[t_pos], 1)
                self.assertEqual(
                    pair.student.input_ids[s_pos], pair.teacher_input_ids[t_pos]
                )

    def test_think_budget_capper_closes_unterminated_think(self) -> None:
        raw = "<think>one two three four five six seven eight"
        capped, truncated = enforce_think_budget_text(raw, max_think_chars_or_tokens=4)
        self.assertTrue(truncated)
        self.assertIn("</think>", capped)
        self.assertIn("one two three four", capped)

        already_closed = "<think>short</think>\nHello!"
        out, truncated2 = enforce_think_budget_text(already_closed, max_think_chars_or_tokens=4)
        self.assertFalse(truncated2)
        self.assertEqual(out, already_closed)


class TestCriticAndToolParsing(unittest.TestCase):
    def test_parse_fenced_critic_json(self) -> None:
        raw = """```json
        {
          "first_error_turn": 2,
          "violated_rules": ["Must confirm before cancel_reservation"],
          "error_summary": "Called cancel_reservation without explicit confirmation.",
          "recommended_action": "Ask user to confirm flight number and refund amount first."
        }
        ```"""
        res = parse_critique_json(raw, model_used="gemini-4-neon")
        self.assertEqual(res.first_error_turn, 2)
        self.assertEqual(res.raw_model_used, "gemini-4-neon")
        guidance = res.to_privileged_guidance([{"name": "cancel_reservation", "arguments": {"id": "R1"}}])
        # Ultra-concise guidance: includes violated_rules + recommended_action, omits verbose summary & raw JSON
        self.assertIn("Must confirm before cancel_reservation", guidance)
        self.assertIn("Ask user to confirm flight number", guidance)
        self.assertNotIn("Called cancel_reservation without explicit confirmation.", guidance)
        self.assertNotIn('"id": "R1"', guidance)

    def test_parse_qwen3_tool_calls_strips_think(self) -> None:
        msg = (
            "<think>Need to look up reservation.</think>\n"
            '<tool_call>{"name": "get_reservation_details", "arguments": {"reservation_id": "ABC123"}}</tool_call>'
        )
        visible, calls = parse_qwen3_tool_calls(msg)
        self.assertEqual(visible, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "get_reservation_details")
        self.assertEqual(calls[0]["arguments"]["reservation_id"], "ABC123")


class TestHybridLossesAndReplayKL(unittest.TestCase):
    def test_all_fail_group_not_skipped_and_gets_opsd_signal(self) -> None:
        rewards = [0.0, 0.0, 0.0, 0.0]
        self.assertFalse(should_skip_group_for_all_pass(rewards, skip_all_pass=True))
        self.assertTrue(should_skip_group_for_all_pass([1.0, 1.0, 1.0, 1.0], skip_all_pass=True))

        grpo_advs = compute_dr_grpo_group_advantages(rewards)
        self.assertEqual(grpo_advs, [0.0, 0.0, 0.0, 0.0])

        # Turn 0 is fine, Turn 1 has error, Turn 2 is broken downstream state ->
        # first_error_turn=1 gates BOTH Turn 0 (<1) and Turn 2 (>1) OPSD to 0
        advs = compute_hybrid_token_advantages(
            reward=0.0,
            grpo_group_adv=0.0,
            assistant_mask=[0, 1, 1, 0, 1, 1, 0, 1, 1],
            turn_indices=[-1, 0, 0, -1, 1, 1, -1, 2, 2],
            student_old_logprobs=[0.0, -1.0, -1.0, 0.0, -0.2, -2.5, 0.0, -0.5, -0.5],
            teacher_logprobs=[0.0, -3.0, -3.0, 0.0, -4.2, -0.5, 0.0, -3.5, -3.5],
            opsd_weight=1.0,
            grpo_weight=0.5,
            opsd_adv_clip=5.0,
            first_error_turn=1,
            gate_by_first_error_turn=True,
        )
        # Non-assistant tokens are strictly 0
        self.assertEqual(advs[0], 0.0)
        self.assertEqual(advs[3], 0.0)
        self.assertEqual(advs[6], 0.0)
        # Turn 0 gated out (before first_error_turn=1)
        self.assertEqual(advs[1], 0.0)
        self.assertEqual(advs[2], 0.0)
        # Turn 1 gets exact signed reverse-KL: -4.2 - (-0.2) = -4.0 and -0.5 - (-2.5) = +2.0
        self.assertAlmostEqual(advs[4], -4.0, places=5)
        self.assertAlmostEqual(advs[5], 2.0, places=5)
        # Turn 2 gated out (broken downstream state after first_error_turn=1)
        self.assertEqual(advs[7], 0.0)
        self.assertEqual(advs[8], 0.0)

    def test_passing_rollout_uses_grpo_only_without_teacher(self) -> None:
        grpo_advs = compute_dr_grpo_group_advantages([1.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(grpo_advs[0], 0.5)
        advs = compute_hybrid_token_advantages(
            reward=1.0,
            grpo_group_adv=grpo_advs[0],
            assistant_mask=[0, 1, 1],
            turn_indices=[-1, 0, 0],
            student_old_logprobs=[0.0, -1.0, -1.0],
            teacher_logprobs=None,
            opsd_weight=1.0,
            grpo_weight=0.5,
        )
        self.assertEqual(advs, [0.0, 0.25, 0.25])

    def test_schulman_k3_non_negative_and_zero_at_match(self) -> None:
        self.assertAlmostEqual(schulman_k3_kl_scalar(-1.5, -1.5), 0.0, places=9)
        self.assertGreater(schulman_k3_kl_scalar(-1.0, -2.5), 0.0)
        self.assertGreater(schulman_k3_kl_scalar(-2.5, -1.0), 0.0)


class TestLeakageAndEvalMetrics(unittest.TestCase):
    def test_holdout_leakage_guard_raises_on_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            holdout_path = Path(tmp) / "holdout_ids.json"
            holdout_path.write_text(
                json.dumps({"airline": {"test_task_ids": ["task_42", "task_43"]}}),
                encoding="utf-8",
            )
            # Clean split passes
            assert_no_holdout_leakage([{"id": "synth_airline_0001"}], holdout_path, "airline")
            # Leaked test ID fails loudly
            with self.assertRaises(RuntimeError):
                assert_no_holdout_leakage(
                    [{"id": "synth_airline_0001"}, {"id": "task_42"}],
                    holdout_path,
                    "airline",
                )

    def test_pass_pow_k_and_bwt_table(self) -> None:
        # 2 tasks, 4 trials each: task0 passes 4/4, task1 passes 2/4
        counts = [4, 2]
        self.assertAlmostEqual(compute_pass_at_1(counts, 4), 0.75)
        # pass^4: task0 = C(4,4)/C(4,4)=1.0, task1 = 0.0 -> avg = 0.50
        self.assertAlmostEqual(compute_pass_pow_k(counts, 4, k=4), 0.50)
        self.assertAlmostEqual(compute_backward_transfer(0.70, 0.68), -0.02)

        table = render_continual_eval_table(
            {
                "Stage 1 (Airline)": {
                    "airline": DomainMetrics("airline", 15, 4, 0.72, 0.52, 4),
                    "telecom": DomainMetrics("telecom", 40, 4, 0.30, 0.12, 4),
                },
                "Stage 2 (Telecom + Replay)": {
                    "airline": DomainMetrics("airline", 15, 4, 0.71, 0.51, 4),
                    "telecom": DomainMetrics("telecom", 40, 4, 0.68, 0.48, 4),
                },
            }
        )
        self.assertIn("Backward Transfer (BWT)", table)
        self.assertIn("-1.0 pts", table)


class _FakeLogprob:
    def __init__(self, logprob: float) -> None:
        self.logprob = logprob


class _FakeCompletion:
    def __init__(self, text: str, finish_reason: str = "stop") -> None:
        self.text = text
        self.token_ids = list(text.encode("utf-8"))
        self.logprobs = [{tid: _FakeLogprob(-0.25)} for tid in self.token_ids]
        self.finish_reason = finish_reason


class _FakeReqOutput:
    def __init__(self, text: str, finish_reason: str = "stop") -> None:
        self.outputs = [_FakeCompletion(text, finish_reason=finish_reason)]


class _FakeVLLMEngine:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.batch_sizes: List[int] = []
        self.delay_s = delay_s
        self.tok = ByteTokenizer()

    def get_tokenizer(self) -> ByteTokenizer:
        return self.tok

    def generate(self, prompts, sampling_params, lora_request=None, use_tqdm=False):
        import time

        if self.delay_s > 0:
            time.sleep(self.delay_s)
        self.batch_sizes.append(len(prompts))
        outputs = []
        for p in prompts:
            is_stage2 = "</think>" in p
            if not is_stage2:
                if "EARLY_DONE" in p:
                    outputs.append(_FakeReqOutput("Direct reply.<|im_end|>", "stop"))
                elif "NATURAL_THINK" in p:
                    outputs.append(_FakeReqOutput("<think>Check rule.</think>", "stop"))
                else:
                    outputs.append(_FakeReqOutput("<think>Still thinking", "length"))
            else:
                outputs.append(_FakeReqOutput("Final action.<|im_end|>", "stop"))
        return outputs


class TestBatchedVLLMRolloutManager(unittest.TestCase):
    def test_vllm_micro_batching_coalesces_concurrent_turns(self) -> None:
        import asyncio
        from tau2_opd.config import ModelConfig, RolloutConfig
        from tau2_opd.rollout_vllm import VLLMRolloutManager

        fake_llm = _FakeVLLMEngine()
        mgr = VLLMRolloutManager(
            ModelConfig(enable_thinking=True, max_think_tokens_per_turn=768),
            RolloutConfig(max_batch_size=32, batch_wait_ms=20),
            llm_override=fake_llm,
            sampling_params_cls=lambda **kw: kw,
        )

        async def _run():
            return await asyncio.gather(
                mgr.generate_turn([{"role": "user", "content": "EARLY_DONE"}]),
                mgr.generate_turn([{"role": "user", "content": "NATURAL_THINK"}]),
                mgr.generate_turn([{"role": "user", "content": "CAPPED_THINK"}]),
            )

        out_early, out_nat, out_cap = asyncio.run(_run())
        # Stage 1 ran as 1 batch of 3; Stage 2 ran as 1 batch of 2 (skipping EARLY_DONE)
        self.assertEqual(fake_llm.batch_sizes, [3, 2])
        self.assertEqual(out_early.text, "Direct reply.")
        self.assertEqual(out_nat.text, "<think>Check rule.</think>\nFinal action.")
        self.assertEqual(out_cap.text, "<think>Still thinking\n</think>\nFinal action.")
        self.assertEqual(len(out_cap.token_ids or []), len(out_cap.logprobs or []))
        self.assertEqual(len(out_cap.token_ids or []), len(out_cap.token_mask or []))

        # Verify harness-injected `\n</think>\n` tokens are strictly masked to 0 end-to-end
        tok = ByteTokenizer()
        turns = [
            ChatTurn(role="system", content="Airline policy."),
            ChatTurn(role="user", content="CAPPED_THINK"),
            ChatTurn(
                role="assistant",
                content=out_cap.text,
                assistant_turn_idx=0,
                rollout_token_ids=out_cap.token_ids,
                rollout_logprobs=out_cap.logprobs,
                rollout_token_mask=out_cap.token_mask,
            ),
        ]
        traj = build_masked_trajectory(turns, tok, max_seq_len=4096)
        masked_text = tok.decode([tid for tid, m in zip(traj.input_ids, traj.assistant_mask) if m == 1])
        self.assertIn("<think>Still thinking", masked_text)
        self.assertIn("Final action.", masked_text)
        self.assertNotIn("</think>", masked_text)
        pair = build_privileged_teacher_pair(
            student_traj=traj,
            base_system_prompt="Airline policy.",
            privileged_guidance="Policy rules:\n- Check fees",
            tokenizer=tok,
            max_seq_len=4096,
        )
        self.assertEqual(sum(pair.student.assistant_mask), sum(pair.teacher_assistant_mask))

    def test_vllm_micro_batching_multi_wave_no_deadlock(self) -> None:
        import asyncio
        from tau2_opd.config import ModelConfig, RolloutConfig
        from tau2_opd.rollout_vllm import VLLMRolloutManager

        fake_llm = _FakeVLLMEngine(delay_s=0.03)
        mgr = VLLMRolloutManager(
            ModelConfig(enable_thinking=False),
            RolloutConfig(max_batch_size=4, batch_wait_ms=10),
            llm_override=fake_llm,
            sampling_params_cls=lambda **kw: kw,
        )

        async def _run():
            wave1 = [
                asyncio.create_task(mgr.generate_turn([{"role": "user", "content": f"EARLY_DONE {i}"}]))
                for i in range(4)
            ]
            await asyncio.sleep(0.015)
            wave2 = [
                asyncio.create_task(mgr.generate_turn([{"role": "user", "content": f"EARLY_DONE {i}"}]))
                for i in range(4, 7)
            ]
            return await asyncio.gather(*(wave1 + wave2))

        results = asyncio.run(_run())
        self.assertEqual(len(results), 7)
        self.assertEqual(sum(fake_llm.batch_sizes), 7)
        self.assertGreaterEqual(max(fake_llm.batch_sizes), 3)

    def test_vllm_context_length_guard_skips_oversized_prompt(self) -> None:
        import asyncio
        from tau2_opd.config import ModelConfig, RolloutConfig
        from tau2_opd.rollout_vllm import VLLMRolloutManager

        fake_llm = _FakeVLLMEngine()
        mgr = VLLMRolloutManager(
            ModelConfig(enable_thinking=True, max_think_tokens_per_turn=64, max_seq_len=200),
            RolloutConfig(max_batch_size=8, batch_wait_ms=10),
            llm_override=fake_llm,
            sampling_params_cls=lambda **kw: kw,
        )

        async def _run():
            return await asyncio.gather(
                mgr.generate_turn([{"role": "user", "content": "X" * 300}]),  # > 200 bytes
                mgr.generate_turn([{"role": "user", "content": "EARLY_DONE"}]),
            )

        out_over, out_ok = asyncio.run(_run())
        # Oversized prompt was never sent to vLLM; healthy prompt succeeded
        self.assertEqual(fake_llm.batch_sizes, [1])
        self.assertEqual(out_over.text, "")
        self.assertEqual(out_over.token_ids, [])
        self.assertEqual(out_ok.text, "Direct reply.")

    def test_frontier_critic_multi_event_loop_semaphore(self) -> None:
        import asyncio
        import time
        from tau2_opd.config import CriticConfig
        from tau2_opd.critic import FrontierCritic

        critic = FrontierCritic(CriticConfig(max_concurrency=2))

        def fake_call(prompt: str, model_name: str) -> str:
            time.sleep(0.01)
            return '{"first_error_turn": 0, "violated_rules": ["R1"], "error_summary": "bad", "recommended_action": "fix"}'

        critic._call_sync = fake_call  # type: ignore[method-assign]
        items = [
            {
                "domain": "airline",
                "policy_text": "policy",
                "messages": [{"role": "assistant", "content": "hi"}],
                "expected_actions": [],
                "eval_details": {},
            }
            for _ in range(5)
        ]
        # Two consecutive asyncio.run() calls mimic Step 1 -> Step 2 event loop recreation
        res1 = asyncio.run(critic.critique_batch(items))
        res2 = asyncio.run(critic.critique_batch(items))
        self.assertEqual(len(res1), 5)
        self.assertEqual(len(res2), 5)
        self.assertTrue(all(r.first_error_turn == 0 for r in res2))

    def test_fatal_api_error_raises_immediately(self) -> None:
        import asyncio
        from tau2_opd.config import CriticConfig
        from tau2_opd.critic import FrontierCritic, is_fatal_api_error

        self.assertTrue(is_fatal_api_error(RuntimeError("402 RESOURCE_EXHAUSTED: prepayment credits are depleted")))
        self.assertFalse(is_fatal_api_error(TimeoutError("temporary timeout")))

        critic = FrontierCritic(CriticConfig(max_concurrency=2))

        def fail_402(prompt: str, model_name: str) -> str:
            raise RuntimeError("402 RESOURCE_EXHAUSTED: Your prepayment credits are depleted.")

        critic._call_sync = fail_402  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            asyncio.run(
                critic.critique_batch(
                    [
                        {
                            "domain": "airline",
                            "policy_text": "p",
                            "messages": [{"role": "assistant", "content": "x"}],
                            "expected_actions": [],
                            "eval_details": {},
                        }
                    ]
                )
            )

    def test_vllm_sleep_level_1_default_and_level_2_reloads_weights(self) -> None:
        from tau2_opd.config import ModelConfig, RolloutConfig
        from tau2_opd.rollout_vllm import VLLMRolloutManager

        self.assertEqual(RolloutConfig().vllm_sleep_level, 1)

        events: List[str] = []

        class _SleepFake:
            def sleep(self, level=1):
                events.append(f"sleep:{level}")

            def wake_up(self, tags=None):
                events.append(f"wake:{tags}")

            def collective_rpc(self, name):
                events.append(f"rpc:{name}")

        mgr = VLLMRolloutManager(
            ModelConfig(),
            RolloutConfig(vllm_sleep_level=2),
            llm_override=_SleepFake(),
        )
        mgr.sleep()
        mgr.wake_up()
        self.assertEqual(
            events,
            ["sleep:2", "wake:['weights']", "rpc:reload_weights", "wake:['kv_cache']"],
        )

    def test_telecom_user_tool_output_always_surfaced_even_with_preamble_text(self) -> None:
        import asyncio
        from tau2_opd.config import UserSimConfig
        from tau2_opd.env_wrapper import AgentStepOutput, Tau2DomainRunner

        runner = Tau2DomainRunner("telecom", UserSimConfig(max_turns=3))

        class _FakeEnv:
            def get_policy(self): return "Telecom policy."
            def get_tools(self): return []
            def get_user_tools(self): return [{"type": "function", "function": {"name": "get_status_bar"}}]
            user_tools = [True]
            def use_user_tool(self, name, **kwargs):
                return "Airplane Mode: ON, Signal: No Service"

        runner._build_tau2_env = lambda task: _FakeEnv()  # type: ignore[method-assign]
        runner._evaluate_tau2 = lambda env, t, acts, assistant_visible_replies=None: (1.0, {})  # type: ignore[method-assign]

        user_calls = {"n": 0}
        async def fake_user_respond(sys_p, hist, user_tools=None):
            user_calls["n"] += 1
            if user_calls["n"] == 1:
                return "My data is broken.", []
            if user_calls["n"] == 2:
                # Preamble text PLUS a device tool call (previously dropped the tool result!)
                return "Sure, checking now!", [{"name": "get_status_bar", "arguments": {}}]
            if user_calls["n"] == 3:
                # Must receive the actual device output in hist[-1]
                assert "Airplane Mode: ON" in hist[-1]["content"]
                return "It says Airplane Mode is ON and No Service.", []
            return "Fixed! ###STOP###", []

        runner.user_sim.respond = fake_user_respond  # type: ignore[method-assign]

        seen_agent_msgs: List[List[Dict[str, str]]] = []
        async def fake_policy(msgs):
            seen_agent_msgs.append(list(msgs))
            return AgentStepOutput(text="<think>Ask user.</think>\nPlease check your status bar.")

        ep = asyncio.run(runner.run_episode({"id": "t1", "user_scenario": {"instructions": "x"}}, fake_policy))
        # On turn 2, the agent MUST see the reported device tool output!
        self.assertGreaterEqual(len(seen_agent_msgs), 2)
        self.assertIn("Airplane Mode is ON", seen_agent_msgs[1][-1]["content"])
        self.assertEqual(ep.reward, 1.0)

    def test_v2_yaml_configs_load_and_validate(self) -> None:
        from tau2_opd.config import load_config

        root = Path(__file__).resolve().parents[1]
        c1 = load_config(root / "configs" / "stage1_airline.yaml")
        c1_v5 = load_config(root / "configs" / "stage1_airline_v5_warmstart.yaml")
        c1_warm = load_config(root / "configs" / "stage1_airline_v4_warmstart.yaml")
        c1_v3 = load_config(root / "configs" / "stage1_airline_v3_frozen.yaml")
        c2 = load_config(root / "configs" / "stage2_telecom_replay.yaml")
        # From-scratch v5 config
        self.assertEqual(c1.model.lora_r, 32)
        self.assertEqual(c1.model.lora_alpha, 64)
        self.assertEqual(c1.model.max_think_tokens_per_turn, 1280)
        self.assertEqual(c1.model.max_seq_len, 24576)
        self.assertEqual(c1.rollout.max_new_tokens_per_turn, 2048)
        self.assertEqual(c1.user_sim.train_model, "gemini-3.8-flash")
        self.assertEqual(c1.critic.max_output_tokens, 4096)
        self.assertEqual(c1.loss.opsd_weight, 0.0)
        self.assertEqual(c1.loss.grpo_weight, 2.0)
        self.assertAlmostEqual(c1.loss.positive_sft_weight, 0.05)
        self.assertEqual(c1.loss.correction_sft_weight, 0.0)
        self.assertAlmostEqual(c1.loss.correction_think_weight, 0.0)
        self.assertTrue(c1.loss.hint_distill_enabled)
        self.assertEqual(c1.loss.hint_rollouts_per_task, 4)
        self.assertAlmostEqual(c1.loss.hint_sft_weight, 0.25)
        self.assertAlmostEqual(c1.loss.kl_ref_weight, 0.025)
        self.assertAlmostEqual(c1.loss.kl_target, 0.065)
        self.assertTrue(c1.loss.sft_first_epoch_only)
        self.assertAlmostEqual(c1.optim.lr, 3.0e-5)
        self.assertAlmostEqual(c1.optim.min_lr_ratio, 0.20)
        self.assertFalse(c1.optim.use_8bit_adam)
        self.assertEqual(c1.optim.total_steps, 60)
        self.assertEqual(c1.optim.ppo_epochs, 2)
        self.assertAlmostEqual(c1.data.official_task_ratio, 0.30)
        self.assertEqual(c1.data.min_nonmut_per_batch, 2)
        self.assertIsNone(c1.checkpoint.init_adapter_path)
        self.assertEqual(c1.data.dev_probe_num_tasks, 8)
        self.assertEqual(c1.data.dev_probe_synth_tasks, 8)
        self.assertEqual(c1.data.dev_probe_trials, 4)
        self.assertEqual(c1.data.best_ckpt_min_step, 10)
        self.assertTrue(c1.data.adaptive_task_sampling)
        self.assertTrue(c1.loss.normalize_by_active_tokens)
        self.assertTrue(c1.loss.skip_all_pass_groups)
        # Warm-start v5 config (+35 steps from v4 airline_frozen)
        self.assertEqual(c1_v5.optim.total_steps, 35)
        self.assertEqual(c1_v5.optim.ppo_epochs, 2)
        self.assertAlmostEqual(c1_v5.optim.lr, 2.5e-5)
        self.assertAlmostEqual(c1_v5.loss.kl_ref_weight, 0.025)
        self.assertAlmostEqual(c1_v5.loss.kl_target, 0.065)
        self.assertTrue(c1_v5.loss.sft_first_epoch_only)
        self.assertEqual(c1_v5.data.min_nonmut_per_batch, 2)
        self.assertIn("stage1_airline_v4/airline_frozen", str(c1_v5.checkpoint.init_adapter_path))
        self.assertEqual(c1_v5.checkpoint.seed, 202)
        # Preserved v4 warm-start config
        self.assertEqual(c1_warm.optim.total_steps, 50)
        self.assertEqual(c1_warm.optim.ppo_epochs, 3)
        self.assertAlmostEqual(c1_warm.optim.min_lr_ratio, 0.25)
        self.assertEqual(c1_warm.loss.kl_ref_weight, 0.01)
        self.assertIn("stage1_airline_v3/airline_frozen", str(c1_warm.checkpoint.init_adapter_path))
        self.assertEqual(c1_warm.checkpoint.seed, 101)
        # Frozen v3 snapshot config preserved
        self.assertEqual(c1_v3.optim.total_steps, 25)
        self.assertAlmostEqual(c1_v3.optim.lr, 3.5e-5)
        self.assertEqual(c1_v3.loss.kl_ref_weight, 0.04)
        self.assertEqual(c2.model.max_think_tokens_per_turn, 1280)
        self.assertEqual(c2.model.max_seq_len, 24576)
        self.assertEqual(c2.loss.positive_sft_weight, 0.15)
        self.assertTrue(c2.replay.enabled)
        self.assertEqual(c1.user_sim.max_turns, 24)
        self.assertEqual(c2.user_sim.max_turns, 16)

    def test_critique_and_correct_turn_masking(self) -> None:
        from tau2_opd.masking import build_corrected_turn_trajectory

        raw = """```json
        {
          "first_error_turn": 1,
          "violated_rules": ["Basic Economy cannot be modified"],
          "error_summary": "Offered to change a Basic Economy flight.",
          "recommended_action": "Politely explain Basic Economy flights cannot be modified.",
          "corrected_turn": "<think>This reservation is Basic Economy, so changes are not allowed.</think>\\nI'm sorry, Basic Economy reservations cannot be modified."
        }
        ```"""
        res = parse_critique_json(raw, model_used="gemini-4-neon")
        self.assertEqual(res.first_error_turn, 1)
        self.assertIn("Basic Economy reservations cannot be modified", res.corrected_turn)

        turns = [
            ChatTurn(role="system", content="Airline policy."),
            ChatTurn(role="user", content="Change my reservation ABC123."),
            ChatTurn(role="assistant", content='<think>Look it up.</think>\n<tool_call>{"name": "get_reservation_details", "arguments": {"reservation_id": "ABC123"}}</tool_call>'),
            ChatTurn(role="tool", content='{"cabin": "basic_economy"}'),
            ChatTurn(role="assistant", content="<think>Sure!</think>\nI will change your flight right now!"),
            ChatTurn(role="user", content="Great!"),
        ]
        tok = ByteTokenizer()
        # Default soft think_token_weight=0.15: prefix has weight 0.0, <think> has 0.15, action has 1.0
        corr_soft = build_corrected_turn_trajectory(
            turns=turns,
            first_error_turn=1,
            corrected_turn_text=res.corrected_turn,
            tokenizer=tok,
            max_seq_len=4096,
            think_token_weight=0.15,
        )
        self.assertIsNotNone(corr_soft)
        assert corr_soft is not None and corr_soft.token_weights is not None
        soft_think_text = tok.decode(
            [tid for tid, w in zip(corr_soft.input_ids, corr_soft.token_weights) if abs(w - 0.15) < 1e-6]
        )
        full_action_text = tok.decode(
            [tid for tid, w in zip(corr_soft.input_ids, corr_soft.token_weights) if abs(w - 1.0) < 1e-6]
        )
        self.assertIn("This reservation is Basic Economy", soft_think_text)
        self.assertIn("Basic Economy reservations cannot be modified", full_action_text)
        self.assertNotIn("get_reservation_details", soft_think_text + full_action_text)

        # Also verify think_token_weight=0.0 masks <think> completely to 0
        corr = build_corrected_turn_trajectory(
            turns=turns,
            first_error_turn=1,
            corrected_turn_text=res.corrected_turn,
            tokenizer=tok,
            max_seq_len=4096,
            think_token_weight=0.0,
        )
        self.assertIsNotNone(corr)
        assert corr is not None
        full_text = tok.decode(corr.input_ids)
        masked_text = tok.decode([tid for tid, m in zip(corr.input_ids, corr.assistant_mask) if m == 1])
        self.assertIn("get_reservation_details", full_text)
        self.assertNotIn("get_reservation_details", masked_text)
        self.assertNotIn("I will change your flight right now!", full_text)
        self.assertIn("This reservation is Basic Economy", full_text)
        self.assertNotIn("This reservation is Basic Economy", masked_text)
        self.assertNotIn("</think>", masked_text)
        self.assertIn("Basic Economy reservations cannot be modified", masked_text)
        self.assertNotIn("Great!", full_text)

    def test_dapo_loss_positive_sft_and_active_token_norm(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in local CPU venv")
        from tau2_opd.losses import compute_dapo_clipped_loss

        # 4 masked tokens, only last 2 have non-zero advantage (-1.0)
        s_lp = torch.tensor([-0.5, -0.5, -1.0, -1.0], requires_grad=True)
        o_lp = torch.tensor([-0.5, -0.5, -1.0, -1.0])
        advs = torch.tensor([0.0, 0.0, -1.0, -1.0])
        mask = torch.tensor([1.0, 1.0, 1.0, 1.0])

        loss_active, _ = compute_dapo_clipped_loss(
            s_lp, o_lp, advs, mask, kl_ref_weight=0.0, normalize_by_active_tokens=True
        )
        loss_all, _ = compute_dapo_clipped_loss(
            s_lp, o_lp, advs, mask, kl_ref_weight=0.0, normalize_by_active_tokens=False
        )
        # Active-token norm divides by 2 instead of 4 -> 2x stronger undiluted signal
        self.assertAlmostEqual(loss_active.item(), 2.0 * loss_all.item(), places=5)

        # All-pass rollout (advs=0) still receives positive NLL anchor when is_positive_example=True
        zero_advs = torch.zeros(4)
        loss_pos, br = compute_dapo_clipped_loss(
            s_lp,
            o_lp,
            zero_advs,
            mask,
            kl_ref_weight=0.0,
            positive_sft_weight=0.2,
            is_positive_example=True,
        )
        self.assertAlmostEqual(br.sft_loss, 0.75, places=5)
        self.assertAlmostEqual(loss_pos.item(), 0.15, places=5)

    def test_sample_transcript_logging_captures_critique_and_turns(self) -> None:
        from tau2_opd.env_wrapper import EpisodeResult
        from tau2_opd.trainer import SingleGPUContinualTrainer

        with tempfile.TemporaryDirectory() as tmp:
            trainer = SingleGPUContinualTrainer.__new__(SingleGPUContinualTrainer)
            trainer.transcripts_path = Path(tmp) / "sample_transcripts.jsonl"

            ep_fail = EpisodeResult(
                task_id="task_1",
                domain="airline",
                reward=0.0,
                turns=[
                    ChatTurn(role="system", content="LONG SYSTEM PROMPT"),
                    ChatTurn(role="user", content="Cancel my flight."),
                    ChatTurn(role="assistant", content="<think>Ok</think>\nDone."),
                ],
                policy_text="policy",
                eval_details={"db_match": False},
                num_assistant_turns=1,
                terminated_reason="max_turns",
            )
            ep_pass = EpisodeResult(
                task_id="task_2",
                domain="airline",
                reward=1.0,
                turns=[
                    ChatTurn(role="system", content="LONG SYSTEM PROMPT"),
                    ChatTurn(role="user", content="Hi"),
                    ChatTurn(role="assistant", content="<think>Hi</think>\nHello!"),
                ],
                policy_text="policy",
                eval_details={"db_match": True},
                num_assistant_turns=1,
                terminated_reason="user_stop",
            )
            crit = CritiqueResult(
                first_error_turn=0,
                violated_rules=["Confirm before cancel"],
                error_summary="Skipped confirmation",
                recommended_action="Ask confirmation",
                corrected_turn="<think>Ask first.</think>\nCould you confirm?",
                raw_model_used="gemini-4-neon",
            )
            trainer._log_sample_transcripts(
                step_num=3,
                domain_groups=[[ep_fail, ep_pass]],
                critiques={(0, 0): crit},
            )
            lines = trainer.transcripts_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            r0, r1 = json.loads(lines[0]), json.loads(lines[1])
            self.assertEqual(r0["task_id"], "task_1")
            self.assertEqual(r0["terminated_reason"], "max_turns")
            self.assertEqual(r0["critique"]["corrected_turn"], "<think>Ask first.</think>\nCould you confirm?")
            self.assertTrue(all(t["role"] != "system" for t in r0["turns"]))
            self.assertEqual(r1["task_id"], "task_2")
            self.assertNotIn("critique", r1)

    def test_transfer_to_human_agents_terminates_episode_immediately(self) -> None:
        import asyncio
        from tau2_opd.config import UserSimConfig
        from tau2_opd.env_wrapper import AgentStepOutput, Tau2DomainRunner

        runner = Tau2DomainRunner("airline", UserSimConfig(max_turns=6))

        class _FakeEnv:
            def get_policy(self): return "Airline policy."
            def get_tools(self): return []
            def use_tool(self, name, **kwargs): return "Transfer successful"

        runner._build_tau2_env = lambda task: _FakeEnv()  # type: ignore[method-assign]
        runner._evaluate_tau2 = lambda env, t, acts, assistant_visible_replies=None: (1.0, {})  # type: ignore[method-assign]

        user_calls = {"n": 0}
        async def fake_user_respond(sys_p, hist, user_tools=None):
            user_calls["n"] += 1
            return "Help me cancel.", []

        runner.user_sim.respond = fake_user_respond  # type: ignore[method-assign]

        async def fake_policy(msgs):
            return AgentStepOutput(
                text='<think>Need human.</think>\n<tool_call>{"name": "transfer_to_human_agents", "arguments": {"summary": "edge case"}}</tool_call>'
            )

        ep = asyncio.run(runner.run_episode({"id": "t_xfer", "user_scenario": {"instructions": "x"}}, fake_policy))
        self.assertEqual(ep.terminated_reason, "agent_transfer")
        self.assertEqual(ep.num_assistant_turns, 1)
        # User sim only spoke the opening turn — never trapped in a post-transfer loop
        self.assertEqual(user_calls["n"], 1)

    def test_official_dist_airline_data_gen_helpers(self) -> None:
        from tau2_opd.data_gen import (
            AIRLINE_SCENARIO_SLOTS,
            _compute_payment_split,
            _free_bag_allowance,
            _pick_update_payment_id,
        )

        # Official baggage waiver table: regular(0/1/2), silver(1/2/3), gold(2/3/4) per pax
        self.assertEqual(_free_bag_allowance("regular", "basic_economy", 2), 0)
        self.assertEqual(_free_bag_allowance("silver", "economy", 2), 4)
        self.assertEqual(_free_bag_allowance("gold", "business", 3), 12)

        # Payment split respects <=1 cert (no wasted excess), <=3 gift cards, <=1 credit card
        user = {
            "payment_methods": {
                "cert_1": {"source": "certificate", "id": "cert_1", "amount": 500.0},
                "gc_1": {"source": "gift_card", "id": "gc_1", "amount": 120.0},
                "cc_1": {"source": "credit_card", "id": "cc_1", "brand": "visa", "last_four": "1234"},
            }
        }
        split = _compute_payment_split(user, 700)
        self.assertIsNotNone(split)
        payments, cc_amt, _ = split  # type: ignore[misc]
        self.assertEqual(sum(p["amount"] for p in payments), 700)
        self.assertEqual(cc_amt, 80)
        self.assertEqual([p["payment_id"] for p in payments], ["cert_1", "gc_1", "cc_1"])

        # Update payment picks GC if sufficient else CC
        self.assertEqual(_pick_update_payment_id(user, 100), "gc_1")
        self.assertEqual(_pick_update_payment_id(user, 200), "cc_1")

        # 20-slot schedule includes book_reservation, update_reservation_flights, cancel, & refusals
        slot_tools = [t for _, _, t in AIRLINE_SCENARIO_SLOTS]
        self.assertGreaterEqual(slot_tools.count("book_reservation"), 4)
        self.assertGreaterEqual(slot_tools.count("update_reservation_flights"), 5)
        self.assertGreaterEqual(slot_tools.count("cancel_reservation"), 3)
        self.assertGreaterEqual(slot_tools.count(None), 4)

    def test_official_only_sampling_and_disjoint_dev_split(self) -> None:
        from tau2_opd.config import CheckpointConfig, DataConfig, TrainConfig, load_config
        from tau2_opd.trainer import SingleGPUContinualTrainer

        # Both stage1 configs load cleanly with hint_distill_enabled=True & zero off-policy correction SFT
        for cfg_name in ("stage1_airline.yaml", "stage1_airline_sanity5.yaml"):
            cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / cfg_name)
            self.assertGreater(cfg.data.official_task_ratio, 0.0)
            self.assertLessEqual(cfg.data.official_task_ratio, 0.5)
            self.assertTrue(cfg.loss.hint_distill_enabled)
            self.assertEqual(cfg.loss.correction_sft_weight, 0.0)
            self.assertEqual(cfg.data.dev_probe_num_tasks, 8)
            self.assertEqual(cfg.data.dev_probe_temperature, 0.2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            holdout = tmp_p / "holdout_ids.json"
            holdout.write_text(
                json.dumps({"airline": {"test_task_ids": ["99"]}}), encoding="utf-8"
            )
            tasks = [{"id": str(i)} for i in range(20)] + [
                {"id": f"synth_airline_{i:04d}"} for i in range(30)
            ]
            tasks_p = tmp_p / "train.json"
            tasks_p.write_text(json.dumps(tasks), encoding="utf-8")

            tcfg = TrainConfig(
                domain="airline",
                data=DataConfig(
                    train_tasks_path=str(tasks_p),
                    holdout_ids_path=str(holdout),
                    official_task_ratio=1.0,
                    dev_probe_num_tasks=6,
                ),
                checkpoint=CheckpointConfig(output_dir=str(tmp_p / "out")),
            )
            trainer = SingleGPUContinualTrainer(tcfg)
            self.assertEqual(len(trainer.dev_tasks), 6)
            self.assertEqual(len(trainer.official_tasks), 14)
            dev_ids = {t["id"] for t in trainer.dev_tasks}
            off_ids = {t["id"] for t in trainer.official_tasks}
            self.assertEqual(dev_ids & off_ids, set())
            for _ in range(10):
                batch = trainer._sample_domain_batch()
                for item in batch:
                    self.assertNotIn(item["id"], dev_ids)
                    self.assertFalse(str(item["id"]).startswith("synth_"))

    def test_hint_guided_verified_self_distillation_filters_and_strips_hints(self) -> None:
        import asyncio
        from tau2_opd.config import CheckpointConfig, DataConfig, LossConfig, RolloutConfig, TrainConfig
        from tau2_opd.env_wrapper import EpisodeResult
        from tau2_opd.trainer import SingleGPUContinualTrainer

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            holdout = tmp_p / "holdout_ids.json"
            holdout.write_text(json.dumps({"airline": {"test_task_ids": ["99"]}}), encoding="utf-8")
            tasks = [{"id": str(i)} for i in range(12)]
            tasks_p = tmp_p / "train.json"
            tasks_p.write_text(json.dumps(tasks), encoding="utf-8")

            tcfg = TrainConfig(
                domain="airline",
                rollout=RolloutConfig(tasks_per_step=2, group_size=2),
                loss=LossConfig(
                    opsd_weight=0.0,
                    correction_sft_weight=0.0,
                    hint_distill_enabled=True,
                    hint_rollouts_per_task=3,
                    hint_sft_weight=0.18,
                    max_hint_wins_per_task=1,
                ),
                data=DataConfig(
                    train_tasks_path=str(tasks_p),
                    holdout_ids_path=str(holdout),
                    official_task_ratio=1.0,
                    dev_probe_num_tasks=0,
                ),
                checkpoint=CheckpointConfig(output_dir=str(tmp_p / "out")),
            )
            trainer = SingleGPUContinualTrainer(tcfg)
            trainer._offload_torch_model = lambda: None  # type: ignore[method-assign]
            trainer._load_torch_model_to_gpu = lambda: None  # type: ignore[method-assign]
            trainer.vllm.wake_up = lambda: None  # type: ignore[method-assign]
            trainer.vllm.sleep = lambda: None  # type: ignore[method-assign]

            # Task 0: mixed (1 pass, 1 fail) -> NO critique, NO hint rollout!
            # Task 1: 0/2 all-fail -> 1 representative critique, 3 hint rollouts:
            #   - trial 0: reward=1.0 but broken </think> -> REJECTED
            #   - trial 1: reward=1.0, user_stop, 4 turns -> candidate
            #   - trial 2: reward=1.0, user_stop, 2 turns -> KEPT (shortest clean win!)
            unguided_calls = {"0": 0, "1": 0}
            hint_calls = {"1": 0}

            async def fake_run_episode(task, policy_fn, extra_system_guidance=None):
                tid = str(task["id"])
                if extra_system_guidance is None:
                    c = unguided_calls[tid]
                    unguided_calls[tid] += 1
                    r = 1.0 if (tid == "0" and c == 0) else 0.0
                    return EpisodeResult(
                        task_id=tid,
                        domain="airline",
                        reward=r,
                        expected_actions=[],
                        turns=[
                            ChatTurn(role="system", content="BASE_SYS"),
                            ChatTurn(role="assistant", content="<think>x</think>\nOk."),
                        ],
                        policy_text="BASE_SYS",
                        num_assistant_turns=2,
                        terminated_reason="user_stop",
                    )
                self.assertIn("Check rule X", extra_system_guidance)
                hc = hint_calls[tid]
                hint_calls[tid] += 1
                if hc == 0:
                    return EpisodeResult(
                        task_id=tid, domain="airline", reward=1.0, expected_actions=[],
                        turns=[
                            ChatTurn(role="system", content="BASE_SYS"),
                            ChatTurn(role="assistant", content="<think>broken no close"),
                        ],
                        policy_text="BASE_SYS", num_assistant_turns=1, terminated_reason="user_stop",
                    )
                n_t = 4 if hc == 1 else 2
                return EpisodeResult(
                    task_id=tid, domain="airline", reward=1.0, expected_actions=[],
                    turns=[
                        ChatTurn(role="system", content="BASE_SYS"),
                        ChatTurn(role="assistant", content="<think>clean</think>\nDone."),
                    ],
                    policy_text="BASE_SYS", num_assistant_turns=n_t, terminated_reason="user_stop",
                )

            trainer.domain_runner.run_episode = fake_run_episode  # type: ignore[method-assign]

            critique_payload_counts = []
            async def fake_critique_batch(payloads):
                critique_payload_counts.append(len(payloads))
                return [
                    CritiqueResult(
                        first_error_turn=0,
                        violated_rules=["Rule X"],
                        error_summary="Missed X",
                        recommended_action="Check rule X",
                        corrected_turn="",
                        raw_model_used="gemini-4-neon",
                    )
                    for _ in payloads
                ]

            trainer.critic.critique_batch = fake_critique_batch  # type: ignore[method-assign]

            groups, _, critiques, hint_wins, stats = asyncio.run(
                trainer._phase_ab_rollouts_and_hint_distill([{"id": "0"}, {"id": "1"}], [])
            )
            # Only 1 critique for the 0/2 task (mixed task 0 was NOT critiqued!)
            self.assertEqual(critique_payload_counts, [1])
            self.assertEqual(len(critiques), 1)
            self.assertEqual(stats["zero_fail_tasks"], 1.0)
            self.assertEqual(stats["hint_solved_tasks"], 1.0)
            self.assertEqual(stats["hint_kept_wins"], 1.0)
            self.assertEqual(len(hint_wins), 1)
            # Kept the shortest clean win (2 turns, NOT the broken-think 1-turn win, NOT 4-turn)
            self.assertEqual(hint_wins[0].num_assistant_turns, 2)
            # System prompt in turns[0] is clean unguided BASE_SYS (hint stripped)
            self.assertEqual(hint_wins[0].turns[0].content, "BASE_SYS")
            # Every hint rollout was logged to task_diagnostics.jsonl with failure_category & violated_rules
            diag_lines = [
                json.loads(ln)
                for ln in trainer.diagnostics_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(diag_lines), 3)
            self.assertEqual([d["split"] for d in diag_lines], ["train_hint"] * 3)
            self.assertEqual(diag_lines[0]["missing_close_think_turns"], 1)
            self.assertEqual(diag_lines[1]["failure_category"], "pass")
            self.assertEqual(diag_lines[0]["violated_rules"], ["Rule X"])

    def test_classify_episode_failure_categories(self) -> None:
        from tau2_opd.env_wrapper import EpisodeResult
        from tau2_opd.trainer import classify_episode_failure

        def _ep(**kw):
            defaults = dict(
                task_id="1", domain="airline", reward=0.0, expected_actions=[],
                turns=[ChatTurn(role="assistant", content="<think>ok</think>\nHi.")],
                policy_text="", eval_details={}, num_assistant_turns=1, terminated_reason="user_stop",
            )
            defaults.update(kw)
            return EpisodeResult(**defaults)

        self.assertEqual(classify_episode_failure(_ep(reward=1.0)), "pass")
        self.assertEqual(classify_episode_failure(_ep(terminated_reason="max_turns")), "max_turns_loop")
        self.assertEqual(classify_episode_failure(_ep(terminated_reason="context_limit")), "context_limit")
        self.assertEqual(
            classify_episode_failure(_ep(turns=[ChatTurn(role="assistant", content="<think>oops no close")])),
            "missing_close_think",
        )
        self.assertEqual(
            classify_episode_failure(_ep(terminated_reason="agent_transfer", expected_actions=[])),
            "premature_transfer",
        )
        self.assertEqual(
            classify_episode_failure(_ep(eval_details={"db_match": True, "missing_communicate_info": ["1786"]})),
            "communicate_info_only",
        )
        self.assertEqual(
            classify_episode_failure(
                _ep(
                    expected_actions=[],
                    eval_details={"db_match": False, "executed_actions": [{"name": "cancel_reservation"}]},
                )
            ),
            "wrong_db_mutation",
        )
        self.assertEqual(
            classify_episode_failure(
                _ep(
                    expected_actions=[{"name": "book_reservation"}],
                    eval_details={"db_match": False, "executed_actions": [{"name": "get_user_details"}]},
                )
            ),
            "missed_db_action",
        )

    def test_max_turns_forces_zero_reward_matching_official_tau2(self) -> None:
        import asyncio
        from tau2_opd.config import UserSimConfig
        from tau2_opd.env_wrapper import AgentStepOutput, Tau2DomainRunner

        runner = Tau2DomainRunner("airline", UserSimConfig(max_turns=2))

        class _FakeEnv:
            def get_policy(self): return "Policy."
            def get_tools(self): return []
            def use_tool(self, name, **kwargs): return "ok"

        runner._build_tau2_env = lambda task: _FakeEnv()  # type: ignore[method-assign]
        # Even if DB hash matches (no-op task), max_turns must force reward=0.0!
        runner._evaluate_tau2 = lambda env, t, acts, assistant_visible_replies=None: (1.0, {"db_match": True})  # type: ignore[method-assign]

        async def fake_user(sys_p, hist, user_tools=None):
            return "Hello, still waiting.", []

        runner.user_sim.respond = fake_user  # type: ignore[method-assign]

        async def loop_policy(msgs):
            return AgentStepOutput(text='<think>loop</think>\n<tool_call>{"name":"get_flight_status","arguments":{}}</tool_call>')

        ep = asyncio.run(runner.run_episode({"id": "t_loop", "user_scenario": {"instructions": "x"}}, loop_policy))
        self.assertEqual(ep.terminated_reason, "max_turns")
        self.assertEqual(ep.reward, 0.0)
        self.assertTrue(ep.eval_details.get("terminated_zeroed"))

    def test_hint_win_grounding_filter_rejects_telepathic_ids(self) -> None:
        from tau2_opd.env_wrapper import EpisodeResult
        from tau2_opd.trainer import is_hint_win_grounded

        # Telepathic Task-42 style: calls cancel_reservation("FDZ0T5") without get_reservation_details("FDZ0T5")!
        ungrounded_ep = EpisodeResult(
            task_id="42", domain="airline", reward=1.0, policy_text="",
            turns=[
                ChatTurn(role="system", content="BASE"),
                ChatTurn(role="user", content="Cancel my conflicting flights."),
                ChatTurn(role="assistant", content="<think>check</think>", tool_calls=[{"name": "get_user_details", "arguments": {"user_id": "u1"}}]),
                ChatTurn(role="tool", content="reservations=['FDZ0T5', '5BGGWZ']"),
                ChatTurn(role="assistant", content="<think>cancel</think>", tool_calls=[{"name": "cancel_reservation", "arguments": {"reservation_id": "FDZ0T5"}}]),
            ],
        )
        self.assertFalse(is_hint_win_grounded(ungrounded_ep))

        # Properly grounded: calls get_reservation_details("FDZ0T5") BEFORE cancel_reservation("FDZ0T5")
        grounded_ep = EpisodeResult(
            task_id="42", domain="airline", reward=1.0, policy_text="",
            turns=[
                ChatTurn(role="system", content="BASE"),
                ChatTurn(role="user", content="Cancel my conflicting flights."),
                ChatTurn(role="assistant", content="<think>check</think>", tool_calls=[{"name": "get_user_details", "arguments": {"user_id": "u1"}}]),
                ChatTurn(role="tool", content="reservations=['FDZ0T5', '5BGGWZ']"),
                ChatTurn(role="assistant", content="<think>inspect</think>", tool_calls=[{"name": "get_reservation_details", "arguments": {"reservation_id": "FDZ0T5"}}]),
                ChatTurn(role="tool", content="reservation_id='FDZ0T5' cabin='business'"),
                ChatTurn(role="assistant", content="<think>cancel</think>", tool_calls=[{"name": "cancel_reservation", "arguments": {"reservation_id": "FDZ0T5"}}]),
            ],
        )
        self.assertTrue(is_hint_win_grounded(grounded_ep))

        # Ungrounded flight number (never appeared in search or user message)
        bad_flight_ep = EpisodeResult(
            task_id="20", domain="airline", reward=1.0, policy_text="",
            turns=[
                ChatTurn(role="system", content="BASE"),
                ChatTurn(role="user", content="Book flight for u1 with cc_1."),
                ChatTurn(role="assistant", content="<think>book</think>", tool_calls=[{
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": "u1",
                        "flights": [{"flight_number": "HAT999", "date": "2024-05-20"}],
                        "payment_methods": [{"payment_id": "cc_1", "amount": 100}],
                    },
                }]),
            ],
        )
        self.assertFalse(is_hint_win_grounded(bad_flight_ep))

    def test_roundtrip_split_and_adaptive_curriculum_weights(self) -> None:
        from tau2_opd.config import CheckpointConfig, DataConfig, TrainConfig
        from tau2_opd.data_gen import _split_roundtrip_legs
        from tau2_opd.trainer import SingleGPUContinualTrainer

        res_4leg = {
            "flight_type": "round_trip",
            "origin": "JFK",
            "destination": "LAX",
            "flights": [
                {"origin": "JFK", "destination": "ORD", "flight_number": "H1", "date": "2024-05-18"},
                {"origin": "ORD", "destination": "LAX", "flight_number": "H2", "date": "2024-05-18"},
                {"origin": "LAX", "destination": "DEN", "flight_number": "H3", "date": "2024-05-22"},
                {"origin": "DEN", "destination": "JFK", "flight_number": "H4", "date": "2024-05-22"},
            ],
        }
        split = _split_roundtrip_legs(res_4leg)
        self.assertIsNotNone(split)
        out_legs, ret_legs = split  # type: ignore[misc]
        self.assertEqual([f["flight_number"] for f in out_legs], ["H1", "H2"])
        self.assertEqual([f["flight_number"] for f in ret_legs], ["H3", "H4"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            holdout = tmp_p / "holdout_ids.json"
            holdout.write_text(json.dumps({"airline": {"test_task_ids": ["99"]}}), encoding="utf-8")
            tasks = [{"id": str(i)} for i in range(16)] + [
                {"id": f"synth_airline_{i:04d}"} for i in range(24)
            ]
            tasks_p = tmp_p / "train.json"
            tasks_p.write_text(json.dumps(tasks), encoding="utf-8")
            tcfg = TrainConfig(
                domain="airline",
                data=DataConfig(
                    train_tasks_path=str(tasks_p),
                    holdout_ids_path=str(holdout),
                    official_task_ratio=0.5,
                    dev_probe_num_tasks=4,
                    dev_probe_synth_tasks=6,
                    adaptive_task_sampling=True,
                ),
                checkpoint=CheckpointConfig(output_dir=str(tmp_p / "out")),
            )
            trainer = SingleGPUContinualTrainer(tcfg)
            self.assertEqual(len(trainer.dev_tasks), 10)  # 4 official + 6 synthetic
            dev_ids = {t["id"] for t in trainer.dev_tasks}
            self.assertEqual(dev_ids & {t["id"] for t in trainer.train_tasks}, set())
            trainer.task_stats["synth_airline_0000"] = (4, 4)  # mastered
            trainer.task_stats["synth_airline_0001"] = (1, 4)  # active Goldilocks
            self.assertAlmostEqual(trainer._task_sampling_weight({"id": "synth_airline_0000"}), 0.20)
            self.assertAlmostEqual(trainer._task_sampling_weight({"id": "synth_airline_0001"}), 1.50)
            self.assertAlmostEqual(trainer._task_sampling_weight({"id": "synth_airline_0002"}), 1.00)

    def test_v3_stratified_dev_loop_guard_forced_think_and_streaming_hints(self) -> None:
        import asyncio
        from tau2_opd.config import CheckpointConfig, DataConfig, LossConfig, RolloutConfig, TrainConfig
        from tau2_opd.data_gen import _split_roundtrip_legs
        from tau2_opd.env_wrapper import EpisodeResult
        from tau2_opd.trainer import (
            SingleGPUContinualTrainer,
            episode_forced_close_think_count,
            select_stratified_official_dev,
            task_has_mutating_action,
        )

        # 1. Loop reservation (origin == destination) must be rejected by _split_roundtrip_legs
        res_loop = {
            "flight_type": "round_trip",
            "origin": "EWR",
            "destination": "EWR",
            "flights": [
                {"origin": "EWR", "destination": "IAH", "flight_number": "H1", "date": "2024-05-28"},
                {"origin": "IAH", "destination": "EWR", "flight_number": "H2", "date": "2024-05-28"},
            ],
        }
        self.assertIsNone(_split_roundtrip_legs(res_loop))

        # 2. Stratified official dev split must pick 50/50 mutation vs non-mutation
        official = [
            {"id": f"m{i}", "evaluation_criteria": {"actions": [{"name": "update_reservation_flights"}]}}
            for i in range(10)
        ] + [
            {"id": f"r{i}", "evaluation_criteria": {"actions": []}}
            for i in range(20)
        ]
        dev_s, train_s = select_stratified_official_dev(official, n_dev=8, seed=12345)
        self.assertEqual(len(dev_s), 8)
        self.assertEqual(len(train_s), 22)
        n_mut_dev = sum(1 for t in dev_s if task_has_mutating_action(t))
        self.assertEqual(n_mut_dev, 4)

        # 3. Forced-close-think turn tracking
        ep_ft = EpisodeResult(
            task_id="t1",
            domain="airline",
            reward=0.0,
            turns=[
                ChatTurn(role="assistant", content="<think>x</think>\nA", forced_close_think=True),
                ChatTurn(role="assistant", content="<think>y</think>\nB", forced_close_think=False),
            ],
            policy_text="",
        )
        self.assertEqual(episode_forced_close_think_count(ep_ft), (1, 2))

        # 4. Streaming per-task hint distillation only critiques & re-rolls 0/4 tasks
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            holdout = tmp_p / "holdout_ids.json"
            holdout.write_text(json.dumps({"airline": {"test_task_ids": ["99"]}}), encoding="utf-8")
            tasks = [{"id": "t_mixed"}, {"id": "t_zero"}]
            tasks_p = tmp_p / "train.json"
            tasks_p.write_text(json.dumps(tasks), encoding="utf-8")
            tcfg = TrainConfig(
                domain="airline",
                rollout=RolloutConfig(tasks_per_step=2, group_size=2),
                loss=LossConfig(
                    opsd_weight=0.0,
                    correction_sft_weight=0.0,
                    hint_distill_enabled=True,
                    hint_rollouts_per_task=2,
                    hint_sft_weight=0.25,
                ),
                data=DataConfig(
                    train_tasks_path=str(tasks_p),
                    holdout_ids_path=str(holdout),
                    dev_probe_num_tasks=0,
                    dev_probe_synth_tasks=0,
                ),
                checkpoint=CheckpointConfig(output_dir=str(tmp_p / "out")),
            )
            trainer = SingleGPUContinualTrainer(tcfg)
            trainer._offload_torch_model = lambda: None  # type: ignore[method-assign]
            trainer._load_torch_model_to_gpu = lambda: None  # type: ignore[method-assign]
            trainer.vllm.wake_up = lambda: None  # type: ignore[method-assign]
            trainer.vllm.sleep = lambda: None  # type: ignore[method-assign]

            calls = {"mixed": 0, "zero_unguided": 0, "zero_hint": 0, "critiques": 0}

            async def fake_run(task, policy_fn, extra_system_guidance=None):
                tid = task["id"]
                if tid == "t_mixed":
                    calls["mixed"] += 1
                    rew = 1.0 if calls["mixed"] == 1 else 0.0
                elif extra_system_guidance:
                    calls["zero_hint"] += 1
                    rew = 1.0
                else:
                    calls["zero_unguided"] += 1
                    rew = 0.0
                return EpisodeResult(
                    task_id=tid,
                    domain="airline",
                    reward=rew,
                    turns=[
                        ChatTurn(role="system", content="BASE"),
                        ChatTurn(role="user", content="Hi"),
                        ChatTurn(role="assistant", content="<think>ok</think>\nDone."),
                    ],
                    policy_text="p",
                    num_assistant_turns=1,
                    terminated_reason="user_stop",
                )

            async def fake_critique_batch(payloads):
                calls["critiques"] += len(payloads)
                return [
                    CritiqueResult(
                        first_error_turn=0,
                        violated_rules=["Check policy"],
                        error_summary="Missed check",
                        recommended_action="Check first",
                        raw_model_used="mock",
                    )
                    for _ in payloads
                ]

            trainer.domain_runner.run_episode = fake_run  # type: ignore[method-assign]
            trainer.critic.critique_batch = fake_critique_batch  # type: ignore[method-assign]
            groups, _, crits, hwins, hstats = asyncio.run(
                trainer._phase_ab_rollouts_and_hint_distill(tasks, [])
            )
            self.assertEqual(len(groups), 2)
            self.assertEqual(calls["critiques"], 1)  # Only t_zero critiqued, NEVER t_mixed!
            self.assertEqual(calls["zero_hint"], 2)
            self.assertEqual(len(crits), 1)
            self.assertEqual(len(hwins), 1)  # max_hint_wins_per_task=1
            self.assertEqual(hstats["zero_fail_tasks"], 1.0)
            self.assertEqual(hstats["hint_solved_tasks"], 1.0)

    def test_adaptive_kl_controller(self) -> None:
        from tau2_opd.trainer import update_adaptive_kl_weight

        # Disabled when kl_target <= 0
        self.assertEqual(update_adaptive_kl_weight(0.025, 0.20, 0.0), 0.025)
        # Deadband: 0.70*0.065=0.0455 .. 1.25*0.065=0.08125 -> unchanged
        self.assertEqual(update_adaptive_kl_weight(0.025, 0.060, 0.065), 0.025)
        # Above upper band -> brakes drift up to max_weight
        up = update_adaptive_kl_weight(0.025, 0.090, 0.065, min_weight=0.01, max_weight=0.10)
        self.assertGreater(up, 0.025)
        self.assertLessEqual(up, 0.10)
        self.assertEqual(update_adaptive_kl_weight(0.095, 0.12, 0.065, max_weight=0.10), 0.10)
        # Below lower band -> relaxes down to min_weight
        dn = update_adaptive_kl_weight(0.025, 0.030, 0.065, min_weight=0.01, max_weight=0.10)
        self.assertLess(dn, 0.025)
        self.assertGreaterEqual(dn, 0.01)
        self.assertEqual(update_adaptive_kl_weight(0.011, 0.01, 0.065, min_weight=0.01), 0.01)

    def test_min_nonmut_per_batch_guarantee(self) -> None:
        from tau2_opd.config import DataConfig, RolloutConfig, TrainConfig
        from tau2_opd.trainer import SingleGPUContinualTrainer, task_has_mutating_action

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tasks = []
            # 12 mutating tasks + 4 non-mutating tasks (both official and synth)
            for i in range(6):
                tasks.append(
                    {
                        "id": str(i),
                        "evaluation_criteria": {
                            "actions": [{"name": "cancel_reservation", "arguments": {}}]
                        },
                    }
                )
            for i in range(6, 12):
                tasks.append(
                    {
                        "id": f"synth_airline_{i:04d}",
                        "evaluation_criteria": {
                            "actions": [{"name": "update_reservation_flights", "arguments": {}}]
                        },
                    }
                )
            for i in range(12, 16):
                tasks.append(
                    {
                        "id": f"synth_airline_{i:04d}",
                        "evaluation_criteria": {"actions": []},
                    }
                )
            t_path = td_p / "train.json"
            h_path = td_p / "holdout.json"
            t_path.write_text(json.dumps(tasks), encoding="utf-8")
            h_path.write_text(json.dumps({"airline": {"test_task_ids": ["999"]}}), encoding="utf-8")

            cfg = TrainConfig(
                domain="airline",
                rollout=RolloutConfig(tasks_per_step=8, group_size=2),
                data=DataConfig(
                    train_tasks_path=str(t_path),
                    holdout_ids_path=str(h_path),
                    official_task_ratio=0.30,
                    dev_probe_num_tasks=0,
                    dev_probe_synth_tasks=0,
                    min_nonmut_per_batch=2,
                ),
            )
            cfg.checkpoint.output_dir = str(td_p / "out")
            trainer = SingleGPUContinualTrainer(cfg)
            # Even if all non-mutating tasks are heavily downweighted as mastered, min_nonmut_per_batch=2 holds!
            for t in tasks:
                if not task_has_mutating_action(t):
                    trainer.task_stats[str(t["id"])] = (8, 8)
            for _ in range(10):
                batch = trainer._sample_domain_batch()
                self.assertEqual(len(batch), 8)
                ids = [str(t["id"]) for t in batch]
                self.assertEqual(len(ids), len(set(ids)))  # No duplicates
                n_nonmut = sum(1 for t in batch if not task_has_mutating_action(t))
                self.assertGreaterEqual(n_nonmut, 2)


if __name__ == "__main__":
    unittest.main()
