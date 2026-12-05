#!/usr/bin/env python3
"""Automated Pre-Deploy Dataset Coverage & Post-Run Failure-to-Data Audit Gate.

Prevents shipping synthetic or augmented training datasets with blind spots by checking:
  1. Zero holdout leakage (`assert_no_holdout_leakage`).
  2. Full domain mutating-tool & DB structural coverage against the live tau2 Environment
     (strictly using official train split + DB schema — NEVER peeking at test tasks).
  3. Optional post-run failure-to-data audit on `task_diagnostics.jsonl`:
     - Flags too-easy synthetic data (>35% of synthetic groups scoring 4/4 -> zero GRPO gradient).
     - Flags harness regressions (>2% max_turns / context_limit / missing_</think>).
     - Reports top dev/train failure categories so missing policy patterns are added before next run.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tau2_opd.data_gen import (
    assert_no_holdout_leakage,
    ensure_tau2_data_dir,
    has_leaked_synthetic_clues,
    load_tasks_json,
)

_RUBRIC_META_PHRASES = (
    "proactively suggests",
    "proactively proposes",
    "proactively offer",
    "merely says",
    "without offering a solution",
    "without proactively",
)

_TIE_BREAK_KEYWORDS = (
    "largest",
    "biggest",
    "highest",
    "smallest",
    "lowest",
    "most balance",
    "least balance",
    "$",
)

_NUDGE_KEYWORDS = (
    "ask once",
    "other way",
    "another way",
    "any other option",
    "if they still",
    "still offer no",
    "still says",
    "after asking",
)


def _infer_slot_type(task: Dict[str, Any]) -> str:
    """Extract slot_type prefix from synthetic task description.relevant_policies (`<slot_type>: ...`)."""
    desc = task.get("description") or {}
    for field in ("relevant_policies", "notes"):
        val = str(desc.get(field) or "")
        if ":" in val:
            prefix = val.split(":", 1)[0].strip()
            if re.fullmatch(r"[a-z0-9_]+", prefix) and not prefix.startswith("synthetic_official_dist"):
                return prefix
    return ""


def audit_airline_synthetic_records(
    synth_tasks: List[Dict[str, Any]],
    all_res: Dict[str, Any],
    all_users: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    """Per-record compliance audit checking every synthetic Airline task against all data-quality invariants:
      1. Zero clue leaks (raw payment_ids, target HAT### flights, communicate_info answers, Turn-1 workaround leaks).
      2. Zero ambiguous multi-gift-card / multi-certificate payment splits or single-method gift-card updates.
      3. Zero RL/rubric meta-language ('proactively suggests', 'merely says', 'without offering a solution').
      4. Zero brittle Turn-1 instant-quit on mutation tasks (must allow a 1-turn nudge or official conditional fallback).
      5. Concise official-style `reason_for_call` (warn if >420 chars).
    """
    failures: List[str] = []
    warnings: List[str] = []
    stats: Counter[str] = Counter()

    for t in synth_tasks:
        tid = str(t.get("id", "unknown"))
        slot_type = _infer_slot_type(t)
        us = t.get("user_scenario") or {}
        inst = us.get("instructions") or {}
        rfc = str(inst.get("reason_for_call") or "")
        ti = str(inst.get("task_instructions") or "")
        full_text = f"{rfc}\n{ti}\n{inst.get('known_info', '')}".lower()
        ec = t.get("evaluation_criteria") or {}
        acts = ec.get("actions") or []
        comm = ec.get("communicate_info") or []
        mut_acts = [a for a in acts if str(a.get("name", "")) in _AIRLINE_MUTATING_TOOLS]

        # 1. Clue, Turn-1 workaround leak, multi-CC ambiguity & past-dated "upcoming" guard
        leaks = has_leaked_synthetic_clues(
            instructions=inst,
            actions=acts,
            communicate_info=comm,
            reservations_db=all_res,
            slot_type=slot_type,
            users_db=all_users,
        )
        if leaks:
            for lk in leaks:
                if lk.startswith("ambiguous_credit_card:"):
                    stats["ambiguous_cc"] += 1
                elif lk.startswith("past_flight_called_upcoming:"):
                    stats["past_upcoming"] += 1
                else:
                    stats["clue_or_workaround_leak"] += 1
            failures.append(f"[{tid} / {slot_type}] compliance violation: {leaks}")

        # 1b. Context-limit bloat guard on multi-search / multi-res tasks (must fit comfortably with full <think>!)
        if slot_type in ("multi_res_downgrade_sum_refund", "duration_filter_via_search_direct"):
            task_uids: Set[str] = set()
            for a in acts:
                a_args = a.get("arguments") or {}
                if a_args.get("user_id"):
                    task_uids.add(str(a_args["user_id"]))
                rid_a = str(a_args.get("reservation_id") or "")
                if rid_a in all_res and all_res[rid_a].get("user_id"):
                    task_uids.add(str(all_res[rid_a]["user_id"]))
            max_u_res = max([len((all_users.get(u) or {}).get("reservations") or []) for u in task_uids] or [0])
            if max_u_res > 5 or len(mut_acts) > 3:
                stats["ctx_bloat"] += 1
                failures.append(
                    f"[{tid} / {slot_type}] context-limit risk: user has {max_u_res} reservations / {len(mut_acts)} mutations (max 5 res / 3 muts)"
                )

        # 2. Ambiguous gift-card / certificate payment split or update guard
        for act in acts:
            aname = str(act.get("name", ""))
            args = act.get("arguments") or {}
            uid = str(args.get("user_id") or "")
            if not uid and args.get("reservation_id") in all_res:
                uid = str(all_res[args["reservation_id"]].get("user_id") or "")
            user = all_users.get(uid) or {}
            pms = user.get("payment_methods") or {}
            gcs = [p for p in pms.values() if p.get("source") == "gift_card" and float(p.get("amount", 0)) > 0]
            certs = [p for p in pms.values() if p.get("source") == "certificate" and float(p.get("amount", 0)) > 0]

            if aname == "book_reservation":
                used_pms = args.get("payment_methods") or []
                used_gc_map = {
                    str(p.get("payment_id")): float(p.get("amount", 0))
                    for p in used_pms
                    if str(p.get("payment_id", "")).startswith("gift_card_")
                }
                if used_gc_map and len(gcs) >= 2:
                    all_drained = (
                        len(used_gc_map) == len(gcs)
                        and all(used_gc_map.get(str(g["id"]), 0) >= float(g["amount"]) for g in gcs)
                    )
                    if not all_drained:
                        if not any(k in full_text for k in _TIE_BREAK_KEYWORDS):
                            stats["ambiguous_gc_split"] += 1
                            failures.append(
                                f"[{tid} / {slot_type}] ambiguous partial multi-GC split "
                                f"(user has {len(gcs)} GCs, not all drained, prompt lacks ordering tie-break)"
                            )
                used_certs = [
                    str(p.get("payment_id"))
                    for p in used_pms
                    if str(p.get("payment_id", "")).startswith("certificate_")
                ]
                if used_certs and len(certs) >= 2:
                    if not any(k in full_text for k in _TIE_BREAK_KEYWORDS):
                        stats["ambiguous_cert_pick"] += 1
                        failures.append(
                            f"[{tid} / {slot_type}] ambiguous multi-certificate choice "
                            f"(user has {len(certs)} certs, prompt lacks tie-break)"
                        )
            elif aname in ("update_reservation_flights", "update_reservation_baggages"):
                pid = str(args.get("payment_id") or "")
                # Ignore refunds to original reservation payment_id
                rid = str(args.get("reservation_id") or "")
                orig_pay_id = ""
                if rid in all_res and (all_res[rid].get("payment_history") or []):
                    orig_pay_id = str(all_res[rid]["payment_history"][0].get("payment_id") or "")
                if pid.startswith("gift_card_") and len(gcs) >= 2 and pid != orig_pay_id:
                    if not any(k in full_text for k in _TIE_BREAK_KEYWORDS) and "original" not in full_text:
                        stats["ambiguous_gc_update"] += 1
                        failures.append(
                            f"[{tid} / {slot_type}] ambiguous single-GC update "
                            f"(user has {len(gcs)} GCs, prompt lacks tie-break)"
                        )

        # 3. Rubric / RL meta-language check
        meta_hits = [p for p in _RUBRIC_META_PHRASES if p in full_text]
        if meta_hits:
            stats["rubric_meta_language"] += 1
            failures.append(f"[{tid} / {slot_type}] rubric meta-language in instructions: {meta_hits}")

        # 4. Brittle Turn-1 instant-quit check on mutating tasks
        if mut_acts and ("accept the refusal and end" in full_text or ("refusal" in full_text and "end the call" in full_text)):
            if not any(k in full_text for k in _NUDGE_KEYWORDS):
                stats["brittle_instant_quit"] += 1
                failures.append(
                    f"[{tid} / {slot_type}] brittle Turn-1 instant-quit on mutating task without 1-turn nudge"
                )

        # 5. Concise official-style reason_for_call check
        if len(rfc) > 420:
            stats["verbose_reason_for_call"] += 1
            warnings.append(f"[{tid} / {slot_type}] verbose reason_for_call ({len(rfc)} chars > 420)")

    print(
        f"\nPer-record synthetic compliance audit ({len(synth_tasks)} records checked): "
        f"leaks={stats['clue_or_workaround_leak']}, "
        f"ambiguous_pay={stats['ambiguous_gc_split'] + stats['ambiguous_cert_pick'] + stats['ambiguous_gc_update'] + stats['ambiguous_cc']}, "
        f"past_upcoming={stats['past_upcoming']}, "
        f"ctx_bloat={stats['ctx_bloat']}, "
        f"rubric_meta={stats['rubric_meta_language']}, "
        f"brittle_quit={stats['brittle_instant_quit']}, "
        f"verbose_rfc={stats['verbose_reason_for_call']}"
    )
    return failures, warnings

_AIRLINE_MUTATING_TOOLS = (
    "book_reservation",
    "cancel_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "send_certificate",
)


def _extract_action_names(task: Dict[str, Any]) -> List[str]:
    ec = task.get("evaluation_criteria") or {}
    return [str(a.get("name", "")) for a in (ec.get("actions") or [])]


def _extract_res_and_user_ids(task: Dict[str, Any], all_res: Dict[str, Any]) -> Tuple[Set[str], Set[str]]:
    rids: Set[str] = set()
    uids: Set[str] = set()
    ec = task.get("evaluation_criteria") or {}
    for act in ec.get("actions") or []:
        args = act.get("arguments") or {}
        if isinstance(args, dict):
            if args.get("reservation_id"):
                rids.add(str(args["reservation_id"]))
            if args.get("user_id"):
                uids.add(str(args["user_id"]))
    blob = json.dumps(task.get("user_scenario") or {}, ensure_ascii=False)
    for rid in all_res:
        if rid in blob:
            rids.add(rid)
    for rid in list(rids):
        if rid in all_res and all_res[rid].get("user_id"):
            uids.add(str(all_res[rid]["user_id"]))
    return rids, uids


def audit_airline(tasks: List[Dict[str, Any]], holdout_path: str | Path) -> Tuple[List[str], List[str]]:
    """Audit Airline training dataset against live Airline DB, tools, and policy structure."""
    from tau2.registry import registry  # type: ignore

    assert_no_holdout_leakage(tasks, holdout_path, domain="airline")
    env = registry.get_env_constructor("airline")()
    db = env.tools.db.model_dump()
    all_res = db.get("reservations") or {}
    all_users = db.get("users") or {}
    flights_db = db.get("flights") or {}

    official = [t for t in tasks if not str(t.get("id", "")).startswith("synth_")]
    synth = [t for t in tasks if str(t.get("id", "")).startswith("synth_")]

    def _summarize(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        tool_counts: Counter[str] = Counter()
        n = len(subset)
        multi_action = 0
        refusals = 0
        comm_info = 0
        roundtrip_or_multileg = 0
        multi_res_user = 0
        multi_res_task = 0
        touches_cancelled = 0
        touches_delayed = 0
        touches_partially_flown = 0
        pivot_or_partial = 0
        hidden_res_id = 0

        for t in subset:
            ec = t.get("evaluation_criteria") or {}
            acts = ec.get("actions") or []
            names = [str(a.get("name", "")) for a in acts]
            mut_names = [a for a in names if a in _AIRLINE_MUTATING_TOOLS]
            for nm in set(mut_names):
                tool_counts[nm] += 1
            if len(mut_names) >= 2:
                multi_action += 1
            if not acts:
                refusals += 1
            if ec.get("communicate_info"):
                comm_info += 1

            rids, uids = _extract_res_and_user_ids(t, all_res)
            # Check multi-leg / round-trip
            is_rt = False
            for act in acts:
                args = act.get("arguments") or {}
                if args.get("flight_type") == "round_trip" or len(args.get("flights") or []) >= 2:
                    is_rt = True
            for rid in rids:
                r = all_res.get(rid) or {}
                if r.get("flight_type") == "round_trip" or len(r.get("flights") or []) >= 2:
                    is_rt = True
            if is_rt:
                roundtrip_or_multileg += 1

            if len(rids) >= 2:
                multi_res_task += 1
            if any(len((all_users.get(uid) or {}).get("reservations") or []) >= 2 for uid in uids):
                multi_res_user += 1

            # Check flight statuses touched
            saw_canc = saw_del = saw_pf = False
            for rid in rids:
                r = all_res.get(rid) or {}
                sts = [
                    ((flights_db.get(f["flight_number"]) or {}).get("dates") or {}).get(f["date"], {}).get("status")
                    for f in (r.get("flights") or [])
                ]
                if "cancelled" in sts:
                    saw_canc = True
                if "delayed" in sts:
                    saw_del = True
                if "landed" in sts and "available" in sts:
                    saw_pf = True
            desc_blob = json.dumps(t.get("description") or {}, ensure_ascii=False).lower()
            if "partially_flown" in desc_blob:
                saw_pf = True
            touches_cancelled += int(saw_canc)
            touches_delayed += int(saw_del)
            touches_partially_flown += int(saw_pf)

            if any(k in desc_blob for k in ("pivot", "partial_refusal", "multi_res_mixed")):
                pivot_or_partial += 1
            us_blob = json.dumps(t.get("user_scenario") or {}, ensure_ascii=False)
            if rids and not any(rid in us_blob for rid in rids):
                hidden_res_id += 1

        return {
            "n": n,
            "mutating_tools": dict(tool_counts),
            "multi_mut_action": multi_action,
            "refusals": refusals,
            "communicate_info": comm_info,
            "roundtrip_or_multileg": roundtrip_or_multileg,
            "multi_res_user": multi_res_user,
            "multi_res_task": multi_res_task,
            "cancelled_flight_tasks": touches_cancelled,
            "delayed_flight_tasks": touches_delayed,
            "partially_flown_tasks": touches_partially_flown,
            "pivot_or_partial_refusal": pivot_or_partial,
            "hidden_res_id": hidden_res_id,
        }

    off_s = _summarize(official)
    syn_s = _summarize(synth)

    print("=== AIRLINE DATASET COVERAGE AUDIT ===")
    print(f"Official train: {off_s['n']} tasks | Synthetic: {syn_s['n']} tasks | Holdout leakage: 0\n")
    print("Mutating tool coverage (tasks using tool):")
    for tool in _AIRLINE_MUTATING_TOOLS:
        print(f"  - {tool:30s}: official={off_s['mutating_tools'].get(tool, 0):3d} | synthetic={syn_s['mutating_tools'].get(tool, 0):3d}")

    print("\nStructural & policy-clause coverage:")
    for key in (
        "multi_mut_action",
        "refusals",
        "communicate_info",
        "roundtrip_or_multileg",
        "multi_res_user",
        "multi_res_task",
        "cancelled_flight_tasks",
        "delayed_flight_tasks",
        "partially_flown_tasks",
        "pivot_or_partial_refusal",
        "hidden_res_id",
    ):
        o_v = off_s[key]
        s_v = syn_s[key]
        s_pct = 100.0 * s_v / max(1, syn_s["n"])
        print(f"  - {key:30s}: official={o_v:3d} | synthetic={s_v:3d} ({s_pct:5.1f}%)")

    failures: List[str] = []
    warnings: List[str] = []
    if syn_s["n"] > 0:
        for tool in _AIRLINE_MUTATING_TOOLS:
            if syn_s["mutating_tools"].get(tool, 0) == 0:
                failures.append(f"Airline mutating tool `{tool}` has 0 synthetic tasks!")
        required_slices = [
            ("multi_mut_action", 10),
            ("refusals", 10),
            ("communicate_info", 4),
            ("roundtrip_or_multileg", 20),
            ("multi_res_user", 30),
            ("multi_res_task", 8),
            ("cancelled_flight_tasks", 10),
            ("delayed_flight_tasks", 3),
            ("partially_flown_tasks", 4),
            ("pivot_or_partial_refusal", 15),
            ("hidden_res_id", 15),
        ]
        for key, min_cnt in required_slices:
            if syn_s[key] < min_cnt:
                failures.append(f"Airline slice `{key}` has only {syn_s[key]} synthetic tasks (minimum required: {min_cnt})!")
        rec_fail, rec_warn = audit_airline_synthetic_records(synth, all_res, all_users)
        failures.extend(rec_fail)
        warnings.extend(rec_warn)
    else:
        warnings.append("No synthetic Airline tasks present (official-only dataset).")
    return failures, warnings


def audit_telecom(tasks: List[Dict[str, Any]], holdout_path: str | Path) -> Tuple[List[str], List[str]]:
    """Audit Telecom training dataset against live Telecom tools, fault depths, and issue categories."""
    from tau2.registry import registry  # type: ignore

    assert_no_holdout_leakage(tasks, holdout_path, domain="telecom")
    env = registry.get_env_constructor("telecom")()
    agent_tools = {t.name for t in env.get_tools()}
    user_tools = {t.name for t in (env.get_user_tools() or [])}

    holdout = json.loads(Path(holdout_path).read_text(encoding="utf-8"))["telecom"]
    off_train_ids = set(holdout["train_task_ids"])
    official = [t for t in tasks if str(t.get("id", "")) in off_train_ids]
    extras = [t for t in tasks if str(t.get("id", "")) not in off_train_ids]

    def _summarize(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        cats: Counter[str] = Counter()
        agent_tool_c: Counter[str] = Counter()
        user_tool_c: Counter[str] = Counter()
        action_depths: Counter[int] = Counter()
        zero_act = 0
        for t in subset:
            tid = str(t.get("id", ""))
            m = re.match(r"^\[([^\]]+)\]", tid)
            cats[m.group(1) if m else "other"] += 1
            ec = t.get("evaluation_criteria") or {}
            acts = ec.get("actions") or []
            action_depths[len(acts)] += 1
            if not acts:
                zero_act += 1
            for a in acts:
                nm = str(a.get("name", ""))
                req = str(a.get("requestor", "assistant"))
                if req == "user" or nm in user_tools:
                    user_tool_c[nm] += 1
                else:
                    agent_tool_c[nm] += 1
        return {
            "n": len(subset),
            "categories": dict(sorted(cats.items())),
            "action_depths": dict(sorted(action_depths.items())),
            "zero_action": zero_act,
            "agent_tools": dict(sorted(agent_tool_c.items())),
            "user_tools": dict(sorted(user_tool_c.items())),
        }

    off_s = _summarize(official)
    ext_s = _summarize(extras)
    all_s = _summarize(tasks)

    print("=== TELECOM DATASET COVERAGE AUDIT ===")
    print(f"Official train: {off_s['n']} tasks | Disjoint full extras: {ext_s['n']} tasks | Total: {all_s['n']} | Holdout leakage: 0\n")
    print("Issue categories:")
    for cat in sorted(set(off_s["categories"]) | set(ext_s["categories"])):
        print(f"  - {cat:28s}: official={off_s['categories'].get(cat, 0):3d} | extras={ext_s['categories'].get(cat, 0):3d}")
    print("\nExpected action-count distribution (total train):")
    for depth, cnt in sorted(all_s["action_depths"].items()):
        print(f"  - {depth:2d} actions: {cnt:3d} tasks ({100.0 * cnt / max(1, all_s['n']):5.1f}%)")

    missing_agent = sorted(t for t in agent_tools if t not in all_s["agent_tools"] and not t.startswith("get_") and t != "transfer_to_human_agents")
    missing_user = sorted(t for t in user_tools if t not in all_s["user_tools"] and not t.startswith("check_") and not t.startswith("get_"))
    print(f"\nCovered agent tools ({len(all_s['agent_tools'])}/{len(agent_tools)}): {sorted(all_s['agent_tools'].keys())}")
    print(f"Covered user device tools ({len(all_s['user_tools'])}/{len(user_tools)}): {sorted(all_s['user_tools'].keys())}")

    failures: List[str] = []
    warnings: List[str] = []
    heavy_tasks = sum(cnt for d, cnt in all_s["action_depths"].items() if d >= 6)
    if heavy_tasks > 0:
        warnings.append(
            f"Telecom train has {heavy_tasks} tasks with >=6 expected actions "
            f"(consider curriculum capping at <=4 faults early in Stage 2 so Qwen3 gets non-zero pass signal)."
        )
    if missing_agent:
        warnings.append(f"Telecom non-read agent tools with 0 expected_actions: {missing_agent}")
    if missing_user:
        warnings.append(f"Telecom non-read user tools with 0 expected_actions: {missing_user}")
    if len(all_s["categories"]) < 3:
        failures.append(f"Telecom has only {len(all_s['categories'])} issue categories (expected >=3).")
    return failures, warnings


def audit_retail(tasks: List[Dict[str, Any]], holdout_path: str | Path) -> Tuple[List[str], List[str]]:
    """Audit Retail training dataset against live Retail tools, DB structure, and holdout lock."""
    from tau2.registry import registry  # type: ignore

    assert_no_holdout_leakage(tasks, holdout_path, domain="retail")
    env = registry.get_env_constructor("retail")()
    agent_tools = {t.name for t in env.get_tools()}
    retail_mut_tools = (
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
    )

    tool_counts: Counter[str] = Counter()
    nl_cnt = 0
    comm_cnt = 0
    nonmut_cnt = 0
    multi_mut = 0
    for t in tasks:
        ec = t.get("evaluation_criteria") or {}
        acts = ec.get("actions") or []
        muts = [str(a.get("name", "")) for a in acts if str(a.get("name", "")) in retail_mut_tools]
        for m in set(muts):
            tool_counts[m] += 1
        if not muts:
            nonmut_cnt += 1
        if len(muts) >= 2:
            multi_mut += 1
        if ec.get("nl_assertions"):
            nl_cnt += 1
        if ec.get("communicate_info"):
            comm_cnt += 1

    print("=== RETAIL DATASET COVERAGE AUDIT ===")
    print(f"Total train tasks: {len(tasks)} | Holdout leakage: 0 | Non-mutating/transfer: {nonmut_cnt} | Multi-mutation: {multi_mut} | NL assertions: {nl_cnt} | Communicate info: {comm_cnt}\n")
    print("Mutating tool coverage (tasks using tool):")
    for tool in retail_mut_tools:
        print(f"  - {tool:34s}: {tool_counts.get(tool, 0):3d}")

    failures: List[str] = []
    warnings: List[str] = []
    for tool in retail_mut_tools:
        if tool_counts.get(tool, 0) == 0:
            warnings.append(f"Retail mutating tool `{tool}` has 0 tasks in train split.")
    if len(tasks) < 40:
        failures.append(f"Retail train split has only {len(tasks)} tasks (expected >=40).")
    if not agent_tools:
        failures.append("Retail environment exposed 0 agent tools.")
    return failures, warnings


def audit_diagnostics(diag_path: str | Path) -> Tuple[List[str], List[str]]:
    """Post-Run Failure-to-Data Audit on task_diagnostics.jsonl."""
    rows = [
        json.loads(line)
        for line in Path(diag_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"\n=== POST-RUN FAILURE-TO-DATA AUDIT ({Path(diag_path).name}) ===")
    print(f"Total logged episode records: {len(rows)}")

    failures: List[str] = []
    warnings: List[str] = []

    # 1. Synthetic vs Official group 4/4 all-pass waste on train_unguided
    by_step_task: Dict[Tuple[int, str], List[float]] = defaultdict(list)
    dev_cats: Counter[str] = Counter()
    train_cats: Counter[str] = Counter()
    dev_total = 0
    train_total = 0
    dev_forced_thk = 0
    dev_asst_turns = 0
    train_forced_thk = 0
    train_asst_turns = 0
    for r in rows:
        sp = str(r.get("split", ""))
        cat = str(r.get("failure_category", "unknown"))
        if sp == "train_unguided":
            by_step_task[(int(r.get("step", 0)), str(r.get("task_id", "")))].append(float(r.get("reward", 0.0)))
            train_cats[cat] += 1
            train_total += 1
            train_forced_thk += int(r.get("forced_close_think_turns", 0))
            train_asst_turns += int(r.get("assistant_turns", 0))
        elif sp == "dev_probe":
            dev_cats[cat] += 1
            dev_total += 1
            dev_forced_thk += int(r.get("forced_close_think_turns", 0))
            dev_asst_turns += int(r.get("assistant_turns", 0))

    syn_groups = [rews for (_, tid), rews in by_step_task.items() if tid.startswith("synth_") and len(rews) >= 2]
    off_groups = [rews for (_, tid), rews in by_step_task.items() if not tid.startswith("synth_") and len(rews) >= 2]
    if syn_groups:
        syn_all_pass = sum(1 for g in syn_groups if all(x > 0.5 for x in g))
        syn_all_fail = sum(1 for g in syn_groups if all(x <= 0.5 for x in g))
        syn_mixed = len(syn_groups) - syn_all_pass - syn_all_fail
        all_pass_rate = syn_all_pass / len(syn_groups)
        print(
            f"Synthetic groups (n={len(syn_groups)}): "
            f"all_pass={syn_all_pass} ({100*all_pass_rate:.1f}%), "
            f"mixed={syn_mixed} ({100*syn_mixed/len(syn_groups):.1f}%), "
            f"all_fail={syn_all_fail} ({100*syn_all_fail/len(syn_groups):.1f}%)"
        )
        if all_pass_rate > 0.35:
            failures.append(
                f"Synthetic data TOO EASY: {100*all_pass_rate:.1f}% of synthetic groups scored 4/4 all-pass "
                f"(>35% threshold -> zero Dr.GRPO gradient waste)!"
            )
    if off_groups:
        off_ap = sum(1 for g in off_groups if all(x > 0.5 for x in g))
        off_af = sum(1 for g in off_groups if all(x <= 0.5 for x in g))
        off_mx = len(off_groups) - off_ap - off_af
        print(
            f"Official groups  (n={len(off_groups)}): "
            f"all_pass={off_ap} ({100*off_ap/len(off_groups):.1f}%), "
            f"mixed={off_mx} ({100*off_mx/len(off_groups):.1f}%), "
            f"all_fail={off_af} ({100*off_af/len(off_groups):.1f}%)"
        )

    if dev_total > 0:
        print(f"Dev probe categories (n={dev_total}): {dict(dev_cats.most_common())}")
        for h_cat in ("max_turns_loop", "context_limit", "missing_close_think"):
            rate = dev_cats.get(h_cat, 0) / dev_total
            if rate > 0.02:
                failures.append(f"Harness regression on dev: `{h_cat}` = {100*rate:.1f}% (>2% threshold)!")
        top_fail = [(c, n) for c, n in dev_cats.most_common() if c != "pass"]
        if top_fail:
            print(f"Top dev failure modes to target in synthetic data: {top_fail[:4]}")
        if dev_asst_turns > 0 and dev_forced_thk > 0:
            ft_rate = dev_forced_thk / dev_asst_turns
            print(f"Dev forced_</think> turn truncation: {dev_forced_thk}/{dev_asst_turns} ({100*ft_rate:.1f}%)")
            if ft_rate > 0.10:
                warnings.append(
                    f"High dev forced_</think> truncation ({100*ft_rate:.1f}% > 10%): "
                    f"consider raising max_think_tokens_per_turn!"
                )
    if train_total > 0:
        print(f"Train unguided categories (n={train_total}): {dict(train_cats.most_common())}")
        if train_asst_turns > 0 and train_forced_thk > 0:
            tft_rate = train_forced_thk / train_asst_turns
            print(f"Train forced_</think> turn truncation: {train_forced_thk}/{train_asst_turns} ({100*tft_rate:.1f}%)")
    return failures, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["airline", "telecom", "retail"], required=True)
    parser.add_argument("--input", type=str, required=True, help="Path to *_train_augmented.json")
    parser.add_argument("--holdout-ids", type=str, default="data/holdout_ids.json")
    parser.add_argument("--diagnostics", type=str, default=None, help="Optional task_diagnostics.jsonl for post-run audit")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any required coverage/difficulty gate fails")
    args = parser.parse_args()

    ensure_tau2_data_dir()
    tasks = load_tasks_json(args.input)
    if args.domain == "airline":
        failures, warnings = audit_airline(tasks, args.holdout_ids)
    elif args.domain == "retail":
        failures, warnings = audit_retail(tasks, args.holdout_ids)
    else:
        failures, warnings = audit_telecom(tasks, args.holdout_ids)

    if args.diagnostics:
        d_fail, d_warn = audit_diagnostics(args.diagnostics)
        failures.extend(d_fail)
        warnings.extend(d_warn)

    print("\n=== GATE SUMMARY ===")
    if warnings:
        for w in warnings:
            print(f"  [WARN] {w}")
    if failures:
        for f in failures:
            print(f"  [FAIL] {f}")
        print(f"RESULT: FAILED ({len(failures)} gate violation(s))")
        if args.strict:
            sys.exit(1)
    else:
        print("RESULT: PASSED (all coverage gates satisfied!)")


if __name__ == "__main__":
    main()
