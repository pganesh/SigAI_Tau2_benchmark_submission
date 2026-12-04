"""Holdout lock, ground-truth-first Airline synthetic task gen, & Telecom expansion.

Strict Leakage Rules:
  1. `lock_holdout_splits()` freezes official `tau2-bench` test task IDs AND
     leakage fingerprints into `holdout_ids.json`:
       - Airline: official test IDs + all reservation_ids & user_ids referenced in test.
       - Telecom: official test IDs + all persona-stripped fault combos in test.
  2. Every training loader calls `assert_no_holdout_leakage()` before training starts.
  3. Telecom training expansion draws directly from `tau2-bench`'s official `full`
     task bank strictly excluding all test IDs and test fault combos.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .critic import preflight_gemini_check, resolve_gemini_api_key

PERSONA_SUFFIX_RE = re.compile(r"\[PERSONA:.*?\]$")


def silence_tau2_logs() -> None:
    """Disable noisy tau2-bench loguru DEBUG/INFO tool dumps (e.g. cancel_reservation)."""
    try:
        from loguru import logger  # type: ignore

        logger.disable("tau2")
    except Exception:
        pass


def ensure_tau2_data_dir() -> Optional[str]:
    """Ensure `TAU2_DATA_DIR` points to an existing tau2-bench `data/` folder."""
    silence_tau2_logs()
    existing = os.environ.get("TAU2_DATA_DIR")
    if existing and Path(existing).is_dir():
        return existing
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / ".tools" / "tau2_data",
        repo_root / "tau2-bench" / "data",
        Path("/content/tau2-bench/data"),
    ]
    for cand in candidates:
        if cand.is_dir():
            os.environ["TAU2_DATA_DIR"] = str(cand)
            return str(cand)
    return existing


def _strip_telecom_persona(task_id: str) -> str:
    return PERSONA_SUFFIX_RE.sub("", str(task_id))


def load_tasks_json(path: str | Path) -> List[Dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "tasks" in data:
        return list(data["tasks"])
    if isinstance(data, list):
        return data
    raise ValueError(f"Unrecognized task file structure in {path}")


def assert_no_holdout_leakage(
    train_tasks: Sequence[Dict[str, Any]],
    holdout_ids_path: str | Path,
    domain: str,
) -> None:
    """Fail loudly if ANY training task overlaps official test IDs or fault combos."""
    holdout_file = Path(holdout_ids_path)
    if not holdout_file.exists():
        raise FileNotFoundError(
            f"Holdout lock file missing: {holdout_file}. Run scripts/run_data_gen.py first."
        )
    holdout = json.loads(holdout_file.read_text(encoding="utf-8"))
    dom_meta = holdout.get(domain, {})
    locked_ids: Set[str] = set(str(x) for x in dom_meta.get("test_task_ids", []))
    leaked = [str(t.get("id")) for t in train_tasks if str(t.get("id")) in locked_ids]
    if leaked:
        raise RuntimeError(
            f"DATA LEAKAGE DETECTED in domain='{domain}'! "
            f"{len(leaked)} training task IDs overlap official test holdout: {leaked[:10]}"
        )

    if domain == "telecom":
        locked_combos: Set[str] = set(dom_meta.get("test_fault_combos", []))
        if locked_combos:
            leaked_combos = [
                str(t.get("id"))
                for t in train_tasks
                if _strip_telecom_persona(str(t.get("id"))) in locked_combos
            ]
            if leaked_combos:
                raise RuntimeError(
                    f"TELECOM FAULT-COMBO LEAKAGE DETECTED! "
                    f"{len(leaked_combos)} tasks match a held-out test fault combo: {leaked_combos[:10]}"
                )


def lock_holdout_splits(output_dir: str | Path) -> Dict[str, Any]:
    """Read official `tau2-bench` train/test splits and freeze test IDs & fingerprints."""
    ensure_tau2_data_dir()
    from tau2.registry import registry  # type: ignore

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    holdout: Dict[str, Any] = {}

    for domain in ("airline", "telecom"):
        get_tasks = registry.get_tasks_loader(domain)
        all_tasks = [
            t.model_dump() if hasattr(t, "model_dump") else dict(t)
            for t in get_tasks()
        ]
        split_loader = getattr(registry, "get_task_splits_loader", None)
        test_ids: List[str] = []
        train_ids: List[str] = []
        if callable(split_loader):
            try:
                splits = split_loader(domain)()
                if isinstance(splits, dict):
                    test_ids = [str(x) for x in splits.get("test", [])]
                    train_ids = [str(x) for x in splits.get("train", [])]
            except Exception:
                pass

        if not test_ids:
            ids = [str(t.get("id", i)) for i, t in enumerate(all_tasks)]
            cut = int(len(ids) * 0.70)
            train_ids = ids[:cut]
            test_ids = ids[cut:]

        entry: Dict[str, Any] = {
            "total_official_tasks": len(all_tasks),
            "train_task_ids": train_ids,
            "test_task_ids": test_ids,
        }

        if domain == "airline":
            env = registry.get_env_constructor("airline")()
            db_dict = env.tools.db.model_dump() if hasattr(env, "tools") else {}
            test_id_set = set(test_ids)
            test_blob = json.dumps(
                [t for t in all_tasks if str(t.get("id")) in test_id_set],
                ensure_ascii=False,
            )
            entry["test_reservation_ids"] = sorted(
                r for r in db_dict.get("reservations", {}).keys() if r in test_blob
            )
            entry["test_user_ids"] = sorted(
                u for u in db_dict.get("users", {}).keys() if u in test_blob
            )
        elif domain == "telecom":
            entry["test_fault_combos"] = sorted(
                {_strip_telecom_persona(tid) for tid in test_ids}
            )

        holdout[domain] = entry

    holdout_path = out / "holdout_ids.json"
    holdout_path.write_text(json.dumps(holdout, indent=2), encoding="utf-8")
    return holdout


# Official-distribution 20-slot schedule for Airline synthetic generation:
#   - 25% book_reservation (direct, one-stop, round-trip, & cancel-within-24h + rebook)
# Official-distribution Airline hard & multi-step scenario schedule (30 slots):
#   - Multi-flight & round-trip bookings/modifications (2-, 3-, and 4-leg itineraries)
#   - Cancel + rebook policy workarounds (Basic Economy <24h, destination changes)
#   - Refunds & compensation (`get_flight_status` + `send_certificate` + refusal/no-proactive traps)
#   - Multi-reservation users (mixed past/ineligible + valid, batch two-mutation, hidden-ID disambiguation)
#   - Pivot-after-refusal & partial-refusal + partial-mutation (anti-premature-transfer)
#   - Persistent / adversarial refusals (Basic Economy, ineligible cancel, remove pax, partially flown cabin)
AIRLINE_SCENARIO_SLOTS: List[Tuple[str, bool, Optional[str]]] = [
    ("book_direct", True, "book_reservation"),
    ("book_onestop", True, "book_reservation"),
    ("book_roundtrip", True, "book_reservation"),
    ("book_roundtrip_connecting", True, "book_reservation"),
    ("update_roundtrip_one_leg", True, "update_reservation_flights"),
    ("update_roundtrip_one_leg", True, "update_reservation_flights"),
    ("update_roundtrip_shortest_return", True, "update_reservation_flights"),
    ("update_roundtrip_cabin", True, "update_reservation_flights"),
    ("update_date_onestop", True, "update_reservation_flights"),
    ("update_onestop_multi_option_cheapest", True, "update_reservation_flights"),
    ("update_flights_and_baggage", True, "update_reservation_flights"),
    ("cancel_24h_and_rebook", True, "book_reservation"),
    ("cancel_and_rebook_dest_change", True, "book_reservation"),
    ("cancel_and_rebook_dest_change", True, "book_reservation"),
    ("comp_cancelled_flight_eligible", True, "send_certificate"),
    ("comp_cancelled_flight_eligible", True, "send_certificate"),
    ("comp_delayed_flight_eligible", True, "send_certificate"),
    ("comp_refusal_ineligible", True, "cancel_reservation"),
    ("comp_no_proactive_offer", True, "cancel_reservation"),
    ("multi_res_mixed_ineligible_and_valid", True, "update_reservation_flights"),
    ("multi_res_mixed_ineligible_and_valid", True, "cancel_reservation"),
    ("multi_res_two_mutations", True, "update_reservation_flights"),
    ("hidden_res_id_disambiguate", True, "update_reservation_flights"),
    ("pivot_refusal_to_book", True, "book_reservation"),
    ("pivot_refusal_to_book", True, "book_reservation"),
    ("pivot_refusal_to_cabin_upgrade", True, "update_reservation_flights"),
    ("partial_refusal_flight_plus_remove_bag", True, "update_reservation_flights"),
    ("partial_refusal_mutation_plus_add_insurance", True, "update_reservation_baggages"),
    ("cancel_insurance", True, "cancel_reservation"),
    ("cancel_insurance", True, "cancel_reservation"),
    ("update_baggages", True, "update_reservation_baggages"),
    ("update_baggages_multipax_membership", True, "update_reservation_baggages"),
    ("update_alt_profile_payment", True, "update_reservation_flights"),
    ("upgrade_cabin_and_recompute_bags", True, "update_reservation_flights"),
    ("multi_res_selective_cancel", True, "cancel_reservation"),
    ("pivot_remove_pax_to_cabin_change", True, "update_reservation_flights"),
    ("book_multi_payment_split_comm", True, "book_reservation"),
    ("basic_economy_upgrade_then_modify", True, "update_reservation_flights"),
    ("basic_economy_cabin_upgrade_only", True, "update_reservation_flights"),
    ("cancel_insured_and_rebook_dest_change", True, "book_reservation"),
    ("multi_res_downgrade_sum_refund", True, "update_reservation_flights"),
    ("duration_filter_via_search_direct", True, "update_reservation_flights"),
    ("book_for_saved_passenger_friend", True, "book_reservation"),
    ("compound_3tool_pax_cabin_bags", True, "update_reservation_flights"),
    ("partial_refusal_multi_res_no_extra_cancel", True, "update_reservation_flights"),
    ("required_transfer_out_of_scope", True, "transfer_to_human_agents"),
    ("update_passengers", True, "update_reservation_passengers"),
    ("refusal_basic_economy_modify", False, None),
    ("refusal_ineligible_cancel", False, None),
    ("refusal_remove_passenger", False, None),
    ("refusal_partially_flown_cabin", False, None),
]

# High-variance pure-synthetic training schedule (50 weighted slots) explicitly concentrated on
# our top failure modes (`wrong_db_args` & `wrong_db_mutation`) and every Airline policy edge case:
AIRLINE_HARD_HIGH_VARIANCE_SLOTS: List[str] = [
    # --- Basic Economy nuance: cabin upgrade ALLOWED vs flight/date modify FORBIDDEN (6/50 = 12%) ---
    "basic_economy_upgrade_then_modify",
    "basic_economy_upgrade_then_modify",
    "basic_economy_upgrade_then_modify",
    "basic_economy_cabin_upgrade_only",
    "basic_economy_cabin_upgrade_only",
    "refusal_basic_economy_modify",
    # --- Round-trip 4-leg preservation & shortest/cheapest one-stop selection (7/50 = 14%) ---
    "update_roundtrip_one_leg",
    "update_roundtrip_one_leg",
    "update_roundtrip_shortest_return",
    "update_roundtrip_shortest_return",
    "update_onestop_multi_option_cheapest",
    "update_onestop_multi_option_cheapest",
    "update_roundtrip_cabin",
    # --- Compound cabin-upgrade + post-upgrade per-pax baggage & 3-tool order of ops (6/50 = 12%) ---
    "upgrade_cabin_and_recompute_bags",
    "upgrade_cabin_and_recompute_bags",
    "compound_3tool_pax_cabin_bags",
    "compound_3tool_pax_cabin_bags",
    "update_baggages_multipax_membership",
    "update_flights_and_baggage",
    # --- Multi-reservation arithmetic (`calculate` x len(pax)), selective cancel & duration lookup (8/50 = 16%) ---
    "multi_res_downgrade_sum_refund",
    "multi_res_downgrade_sum_refund",
    "multi_res_downgrade_sum_refund",
    "duration_filter_via_search_direct",
    "duration_filter_via_search_direct",
    "multi_res_selective_cancel",
    "multi_res_selective_cancel",
    "multi_res_two_mutations",
    # --- Cancel+rebook workarounds (insured health/weather dest change + 24h) & multi-payment (6/50 = 12%) ---
    "cancel_insured_and_rebook_dest_change",
    "cancel_insured_and_rebook_dest_change",
    "cancel_and_rebook_dest_change",
    "cancel_24h_and_rebook",
    "book_roundtrip_connecting",
    "book_multi_payment_split_comm",
    # --- Anti-fake-refusal, alt profile payment, partial-refusal without extra cancel or transfer (8/50 = 16%) ---
    "book_for_saved_passenger_friend",
    "book_for_saved_passenger_friend",
    "update_alt_profile_payment",
    "update_alt_profile_payment",
    "partial_refusal_multi_res_no_extra_cancel",
    "partial_refusal_multi_res_no_extra_cancel",
    "pivot_remove_pax_to_cabin_change",
    "pivot_refusal_to_book",
    # --- Compensation discipline (eligible vs ineligible vs NO proactive send_certificate) (4/50 = 8%) ---
    "comp_cancelled_flight_eligible",
    "comp_delayed_flight_eligible",
    "comp_refusal_ineligible",
    "comp_no_proactive_offer",
    # --- Clean refusals, cancel_insurance, required transfer & passenger update (5/50 = 10%) ---
    "cancel_insurance",
    "refusal_ineligible_cancel",
    "refusal_remove_passenger",
    "refusal_partially_flown_cabin",
    "required_transfer_out_of_scope",
]

# Frontier-Hard schedule (28 weighted slots) calibrated specifically for strong reasoning models
# like Qwen/Qwen3.5-9B: drops easy 1-tool/polite-refusal tasks and concentrates on batch 3-5
# reservation ops, balance-audit + cancel+rebook math, adversarial social-engineering refusals,
# and compound multi-step policy edge cases.
AIRLINE_FRONTIER_HARD_SLOTS: List[str] = [
    # Mode A (Goal-Only Workarounds — user NEVER names the internal workaround!)
    "basic_economy_upgrade_then_modify",
    "basic_economy_upgrade_then_modify",
    "basic_economy_upgrade_then_modify",
    "basic_economy_upgrade_then_modify",
    "cancel_insured_and_rebook_dest_change",
    "cancel_insured_and_rebook_dest_change",
    "cancel_insured_and_rebook_dest_change",
    "cancel_insured_and_rebook_dest_change",
    # Mode B (Derived-Attribute Tool Composition & Multi-Res Original-Payment Refunds, capped <=5 res!)
    "duration_filter_via_search_direct",
    "duration_filter_via_search_direct",
    "duration_filter_via_search_direct",
    "multi_res_downgrade_sum_refund",
    "multi_res_downgrade_sum_refund",
    "multi_res_downgrade_sum_refund",
    "balance_audit_cancel_rebook_comm",
    # Mode C (Pushy Refusals + Fallback Pivots WITHOUT Premature Transfer + Required Transfer)
    "pivot_refusal_to_book",
    "pivot_refusal_to_book",
    "pivot_refusal_to_book",
    "pivot_refusal_to_book",
    "adversarial_social_engineering_refusal",
    "adversarial_social_engineering_refusal",
    "partial_refusal_multi_res_no_extra_cancel",
    "pivot_remove_pax_to_cabin_change",
    "required_transfer_out_of_scope",
    # Mode D (Compound Multi-Tool, Cabin+Bags, Cancelled/Delayed Comp & Full Strict-Audit Coverage)
    "upgrade_cabin_and_recompute_bags",
    "upgrade_cabin_and_recompute_bags",
    "upgrade_cabin_and_recompute_bags",
    "compound_3tool_pax_cabin_bags",
    "compound_3tool_pax_cabin_bags",
    "batch_cancel_all_eligible_reservations",
    "update_roundtrip_shortest_return",
    "update_roundtrip_one_leg",
    "book_multi_payment_split_comm",
    "book_roundtrip_connecting",
    "multi_res_two_mutations",
    "comp_cancelled_flight_eligible",
    "comp_cancelled_flight_eligible",
    "comp_cancelled_flight_eligible",
    "comp_delayed_flight_eligible",
    "comp_delayed_flight_eligible",
    "refusal_partially_flown_cabin",
    "refusal_partially_flown_cabin",
]

_FREE_BAGS_PER_PAX: Dict[Tuple[str, str], int] = {
    ("regular", "basic_economy"): 0,
    ("regular", "economy"): 1,
    ("regular", "business"): 2,
    ("silver", "basic_economy"): 1,
    ("silver", "economy"): 2,
    ("silver", "business"): 3,
    ("gold", "basic_economy"): 2,
    ("gold", "economy"): 3,
    ("gold", "business"): 4,
}

_FUTURE_DATES: List[str] = [f"2024-05-{d:02d}" for d in range(16, 31)]
_ALT_FIRST_NAMES: List[str] = [
    "Elena", "Marcus", "Priya", "Daniel", "Chloe", "Victor", "Nadia", "Samuel", "Maya", "Owen",
]
_ALT_LAST_NAMES: List[str] = [
    "Carter", "Nguyen", "Patel", "Brooks", "Morales", "Bennett", "Foster", "Rivera", "Hayes", "Kim",
]


def _free_bag_allowance(membership: str, cabin: str, num_passengers: int) -> int:
    return _FREE_BAGS_PER_PAX.get((membership.lower(), cabin.lower()), 0) * max(1, num_passengers)


def _all_flights_future(res: Dict[str, Any]) -> bool:
    flights = res.get("flights") or []
    return bool(flights) and all(str(f.get("date", "")) >= "2024-05-16" for f in flights)


def _flight_statuses(res: Dict[str, Any], flights_db: Dict[str, Any]) -> List[Optional[str]]:
    out: List[Optional[str]] = []
    for f in res.get("flights") or []:
        fnum = str(f.get("flight_number", ""))
        dt = str(f.get("date", ""))
        st = ((flights_db.get(fnum) or {}).get("dates") or {}).get(dt, {}).get("status")
        out.append(st)
    return out


def _has_flown_leg(res: Dict[str, Any], flights_db: Dict[str, Any]) -> bool:
    statuses = _flight_statuses(res, flights_db)
    return any(s in ("landed", "flying") for s in statuses)


def _is_comp_eligible(user: Dict[str, Any], res: Dict[str, Any]) -> bool:
    return (
        str(user.get("membership", "")).lower() in ("silver", "gold")
        or str(res.get("insurance", "")).lower() == "yes"
        or str(res.get("cabin", "")).lower() == "business"
    )


def _split_roundtrip_legs(
    res: Dict[str, Any],
) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Split a round-trip reservation's flights into (outbound_legs, return_legs)."""
    if res.get("flight_type") != "round_trip":
        return None
    flights = list(res.get("flights") or [])
    if len(flights) < 2:
        return None
    orig = res.get("origin")
    dest = res.get("destination")
    if not orig or not dest or orig == dest:
        return None
    split_idx = -1
    for i, fl in enumerate(flights[:-1]):
        if fl.get("destination") == dest:
            split_idx = i + 1
            break
    if split_idx <= 0 or split_idx >= len(flights):
        return None
    outbound = flights[:split_idx]
    ret = flights[split_idx:]
    if outbound[0].get("origin") != orig or outbound[-1].get("destination") != dest:
        return None
    if ret[0].get("origin") != dest or ret[-1].get("destination") != orig:
        return None
    return outbound, ret


def _is_res_desc_unique_for_user(
    res: Dict[str, Any], user: Dict[str, Any], all_res_by_id: Dict[str, Dict[str, Any]]
) -> bool:
    """Return True iff (origin, destination, first_flight_date) uniquely identifies `res` for `user`."""
    flights = res.get("flights") or []
    if not flights:
        return False
    sig = (res.get("origin"), res.get("destination"), flights[0].get("date"))
    matches = 0
    for other_rid in user.get("reservations") or []:
        other = all_res_by_id.get(other_rid)
        if not other:
            continue
        ofl = other.get("flights") or []
        if not ofl:
            continue
        if (other.get("origin"), other.get("destination"), ofl[0].get("date")) == sig:
            matches += 1
    return matches == 1


def _build_multi_pax(user: Dict[str, Any], rng: random.Random, max_pax: int = 3) -> List[Dict[str, Any]]:
    """Build 1..max_pax passenger list starting with the user + saved_passengers."""
    u_pax = {
        "first_name": user["name"]["first_name"],
        "last_name": user["name"]["last_name"],
        "dob": user["dob"],
    }
    saved = list(user.get("saved_passengers") or [])
    pax = [u_pax]
    if saved and max_pax > 1 and rng.random() < 0.60:
        extra_n = rng.randint(1, min(max_pax - 1, len(saved)))
        for sp in saved[:extra_n]:
            pax.append(
                {
                    "first_name": sp["first_name"],
                    "last_name": sp["last_name"],
                    "dob": sp["dob"],
                }
            )
    return pax


def _compute_payment_split(
    user: Dict[str, Any], total_price: int, use_cert: bool = True, use_gc: bool = True
) -> Optional[Tuple[List[Dict[str, Any]], int, str]]:
    """Compute a valid, unambiguous Airline payment split (<=1 cert, <=3 gift cards, <=1 credit card).

    Every tie-break is made explicit in `split_desc` (matching Official IDs 20 & 21) so an agent
    following the user's stated preference always produces the exact ground-truth DB hash.
    Returns None if tied balances would make the optimal split ambiguous.
    """
    pms = user.get("payment_methods") or {}
    certs = sorted(
        [p for p in pms.values() if p.get("source") == "certificate"],
        key=lambda x: float(x.get("amount", 0)),
        reverse=True,
    )
    gcs = sorted(
        [p for p in pms.values() if p.get("source") == "gift_card" and float(p.get("amount", 0)) > 0],
        key=lambda x: float(x.get("amount", 0)),
        reverse=True,
    )
    ccs = [p for p in pms.values() if p.get("source") == "credit_card"]
    if not ccs and not gcs and not certs:
        return None

    remaining = int(total_price)
    payments: List[Dict[str, Any]] = []
    notes: List[str] = []

    # Use at most 1 certificate only when total >= cert amount (no wasted non-refundable remainder)
    if use_cert and certs:
        best_cert = next((c for c in certs if int(c["amount"]) <= remaining), None)
        if best_cert is not None:
            amt = int(best_cert["amount"])
            # Reject tied certificate amounts that could cause ambiguous DB hashes
            if sum(1 for c in certs if int(c["amount"]) == amt) > 1:
                best_cert = None
        if best_cert is not None:
            amt = int(best_cert["amount"])
            payments.append({"payment_id": best_cert["id"], "amount": amt})
            remaining -= amt
            if len(certs) == 1:
                notes.append("your travel certificate")
            elif best_cert is certs[0]:
                notes.append("your largest travel certificate")
            else:
                notes.append("the largest travel certificate that does not exceed the total")

    if use_gc and remaining > 0 and gcs:
        used_gcs: List[Tuple[Dict[str, Any], int]] = []
        for gc in gcs[:3]:
            if remaining <= 0:
                break
            amt = min(remaining, int(gc["amount"]))
            if amt > 0:
                payments.append({"payment_id": gc["id"], "amount": amt})
                used_gcs.append((gc, amt))
                remaining -= amt
        if used_gcs:
            all_gcs_fully_drained = (
                len(used_gcs) == len(gcs)
                and all(amt == int(gc["amount"]) for gc, amt in used_gcs)
            )
            if len(gcs) == 1:
                notes.append("your gift card on file")
            elif all_gcs_fully_drained:
                # Order does not matter when every gift card on file ends at $0!
                notes.append("all of your gift cards")
            else:
                # Partial/subset drain: ensure strictly unique ordering (no tied balances at boundary!)
                last_used_amt = int(used_gcs[-1][0]["amount"])
                unused_amts = [int(gc["amount"]) for gc in gcs[len(used_gcs):]]
                if last_used_amt in unused_amts:
                    return None
                if len(used_gcs) >= 2:
                    # Also disallow ties among partially-drained vs fully-drained used gift cards
                    used_bal_list = [int(gc["amount"]) for gc, _ in used_gcs]
                    if len(set(used_bal_list)) != len(used_bal_list):
                        return None
                if len(used_gcs) == 1:
                    notes.append("your gift card with the largest balance")
                else:
                    notes.append("your gift cards starting with the largest balance first")

    cc_charge = 0
    if remaining > 0:
        if not ccs:
            return None
        cc = ccs[0]
        payments.append({"payment_id": cc["id"], "amount": remaining})
        cc_charge = remaining
        brand = str(cc.get("brand", "credit card")).replace("_", " ").title()
        last4 = str(cc.get("last_four", ""))
        if len(ccs) > 1 and last4:
            notes.append(f"your {brand} card ending in {last4}")
        elif brand and brand.lower() != "credit card":
            notes.append(f"your {brand} credit card")
        else:
            notes.append("your credit card on file")

    if not payments:
        return None
    if len(notes) == 1:
        split_desc = notes[0]
    else:
        split_desc = ", then ".join(notes[:-1]) + f", and cover the rest with {notes[-1]}"
    return payments, cc_charge, split_desc


_LEAKED_PM_ID_RE = re.compile(r"(?:credit_card|gift_card|certificate)_\d+")


def _describe_payment_method(user: Dict[str, Any], pay_id: str) -> str:
    """Return a natural, unambiguous human description of a payment method (ZERO raw payment_id!)."""
    pms = user.get("payment_methods") or {}
    pm = pms.get(pay_id) or {}
    src = str(pm.get("source", ""))
    if src == "credit_card":
        brand = str(pm.get("brand") or "credit card").replace("_", " ").title()
        last4 = str(pm.get("last_four") or "")
        return f"your {brand} credit card ending in {last4}" if last4 else "your credit card on file"
    if src == "gift_card":
        gcs = sorted(
            [p for p in pms.values() if p.get("source") == "gift_card"],
            key=lambda x: float(x.get("amount", 0)),
            reverse=True,
        )
        if len(gcs) <= 1:
            return "your gift card on file"
        amt = float(pm.get("amount", 0))
        if gcs[0].get("id") == pay_id and float(gcs[1].get("amount", 0)) < amt:
            return "your gift card with the largest balance"
        if gcs[-1].get("id") == pay_id and float(gcs[-2].get("amount", 0)) > amt:
            return "your gift card with the smallest balance"
        return f"your ${int(amt)} gift card"
    if src == "certificate":
        certs = sorted(
            [p for p in pms.values() if p.get("source") == "certificate"],
            key=lambda x: float(x.get("amount", 0)),
            reverse=True,
        )
        if len(certs) <= 1:
            return "your travel certificate on file"
        amt = float(pm.get("amount", 0))
        if certs[0].get("id") == pay_id and float(certs[1].get("amount", 0)) < amt:
            return "your largest travel certificate"
        if certs[-1].get("id") == pay_id and float(certs[-2].get("amount", 0)) > amt:
            return "your smallest travel certificate"
        return f"your ${int(amt)} travel certificate"
    return "your payment method on file"


_GOAL_ONLY_FORBIDDEN_REASON_TERMS: Dict[str, Tuple[str, ...]] = {
    "basic_economy_upgrade_then_modify": ("upgrade", "cabin", "economy"),
    "cancel_insured_and_rebook_dest_change": (
        "cancel",
        "rebook",
        "book a new",
        "new booking",
        "new reservation",
        "insurance",
        "insured",
        "checked bag",
        "baggage",
    ),
}


def has_leaked_synthetic_clues(
    instructions: Dict[str, Any],
    actions: Sequence[Dict[str, Any]],
    communicate_info: Sequence[str],
    reservations_db: Optional[Dict[str, Any]] = None,
    slot_type: str = "",
    users_db: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Return list of clue-leak or ambiguity violations in a synthetic user_scenario.

    Enforces official tau2-bench Airline difficulty and exact-DB soundness by rejecting:
      - raw payment IDs (`credit_card_...`, `gift_card_...`, `certificate_...`),
      - target `HAT###` flight numbers the agent must discover via search tools,
      - expected `communicate_info` numeric answers (length >= 2),
      - Goal-Only workaround spoon-feeding in `reason_for_call` (e.g., mentioning "upgrade"/"cabin"
        on basic-economy modification, or "cancel"/"rebook"/"insurance"/"bags" on insured dest changes),
      - ambiguous multi-credit-card prompts missing card `last_four` / unique brand,
      - calling a past-dated (< 2024-05-15) flight "upcoming" in `reason_for_call`.
    """
    blob = json.dumps(instructions, ensure_ascii=False)
    blob_low = blob.lower()
    rfc_low = str(instructions.get("reason_for_call", "")).lower()
    violations: List[str] = []
    pm_hits = _LEAKED_PM_ID_RE.findall(blob)
    if pm_hits:
        violations.append(f"leaked_payment_ids:{sorted(set(pm_hits))}")

    res_db = reservations_db or {}
    u_db = users_db or {}
    existing_flights: Set[str] = set()
    target_flights: Set[str] = set()
    referenced_rids: Set[str] = set()
    for act in actions:
        name = str(act.get("name", ""))
        args = act.get("arguments") or {}
        rid = str(args.get("reservation_id", ""))
        if rid and rid in res_db:
            referenced_rids.add(rid)
            for fl in res_db[rid].get("flights") or []:
                existing_flights.add(str(fl.get("flight_number", "")))
        if name in ("book_reservation", "update_reservation_flights"):
            for fl in args.get("flights") or []:
                fnum = str(fl.get("flight_number", ""))
                if fnum and fnum not in existing_flights:
                    target_flights.add(fnum)
        # Multi-credit-card ambiguity check (prevents false wrong_db_args!)
        if u_db:
            uid = str(args.get("user_id") or "")
            if not uid and rid and rid in res_db:
                uid = str(res_db[rid].get("user_id") or "")
            user = u_db.get(uid) or {}
            pms = user.get("payment_methods") or {}
            ccs = [p for p in pms.values() if p.get("source") == "credit_card"]
            if len(ccs) >= 2:
                used_cc_ids: List[str] = []
                pid = str(args.get("payment_id") or "")
                if pid.startswith("credit_card_"):
                    # Skip refund-to-original-payment cases when prompt says "original"
                    orig_pay = ""
                    if rid and rid in res_db and (res_db[rid].get("payment_history") or []):
                        orig_pay = str(res_db[rid]["payment_history"][0].get("payment_id") or "")
                    if not (pid == orig_pay and "original" in blob_low):
                        used_cc_ids.append(pid)
                for pm_entry in args.get("payment_methods") or []:
                    mpid = str(pm_entry.get("payment_id") or "")
                    if mpid.startswith("credit_card_"):
                        used_cc_ids.append(mpid)
                for cc_id in used_cc_ids:
                    pm_obj = pms.get(cc_id) or {}
                    l4 = str(pm_obj.get("last_four") or "")
                    brand = str(pm_obj.get("brand") or "").replace("_", " ").lower()
                    same_brand = [
                        c for c in ccs
                        if str(c.get("brand") or "").replace("_", " ").lower() == brand
                    ]
                    has_l4 = bool(l4 and l4 in blob)
                    has_unique_brand = bool(brand and len(same_brand) == 1 and brand in blob_low)
                    if not has_l4 and not has_unique_brand:
                        violations.append(f"ambiguous_credit_card:{brand or 'cc'}_{l4}")
    fl_hits = sorted(f for f in target_flights if f in blob)
    if fl_hits:
        violations.append(f"leaked_target_flights:{fl_hits}")

    ci_hits = sorted(
        str(c)
        for c in communicate_info
        if len(str(c)) >= 2 and re.search(rf"\b{re.escape(str(c))}\b", blob)
    )
    if ci_hits:
        violations.append(f"leaked_comm_info:{ci_hits}")

    # Past-dated (< 2024-05-15) flight called "upcoming" check
    if "upcoming" in rfc_low and referenced_rids:
        for rid in referenced_rids:
            fls = (res_db.get(rid) or {}).get("flights") or []
            if any(str(f.get("date") or "") < "2024-05-15" for f in fls):
                violations.append(f"past_flight_called_upcoming:{rid}")
                break

    # Goal-Only User guard: never spoon-feed the internal policy workaround in reason_for_call!
    forbidden_terms = _GOAL_ONLY_FORBIDDEN_REASON_TERMS.get(str(slot_type or ""), ())
    if forbidden_terms:
        spoon_hits = [term for term in forbidden_terms if term in rfc_low]
        if spoon_hits:
            violations.append(f"spoonfed_workaround_in_reason:{spoon_hits}")
    return violations


def _pick_update_payment_id(user: Dict[str, Any], delta_price: int) -> Optional[str]:
    """Pick a single unambiguous gift card or credit card for update_reservation_* calls."""
    pms = user.get("payment_methods") or {}
    gcs = sorted(
        [p for p in pms.values() if p.get("source") == "gift_card"],
        key=lambda x: float(x.get("amount", 0)),
        reverse=True,
    )
    ccs = [p for p in pms.values() if p.get("source") == "credit_card"]
    if delta_price > 0 and gcs:
        top_gc = gcs[0]
        top_amt = float(top_gc.get("amount", 0))
        unique_top = len(gcs) == 1 or float(gcs[1].get("amount", 0)) < top_amt
        if top_amt >= delta_price and unique_top:
            return str(top_gc["id"])
    if ccs:
        return str(ccs[0]["id"])
    if delta_price <= 0 and gcs:
        top_gc = gcs[0]
        unique_top = len(gcs) == 1 or float(gcs[1].get("amount", 0)) < float(top_gc.get("amount", 0))
        if unique_top:
            return str(top_gc["id"])
    return None


def _build_direct_flight_index(flights_db: Dict[str, Any]) -> Dict[Tuple[str, str, str], List[Dict[str, Any]]]:
    """Index available direct flights by (origin, destination, date)."""
    idx: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for fnum, fobj in flights_db.items():
        orig = fobj.get("origin")
        dest = fobj.get("destination")
        for dt, dinfo in (fobj.get("dates") or {}).items():
            if dt < "2024-05-16" or dinfo.get("status") != "available":
                continue
            idx.setdefault((orig, dest, dt), []).append(
                {
                    "flight_number": fnum,
                    "origin": orig,
                    "destination": dest,
                    "date": dt,
                    "departure": fobj.get("scheduled_departure_time_est"),
                    "arrival": fobj.get("scheduled_arrival_time_est"),
                    "prices": dict(dinfo.get("prices") or {}),
                    "seats": dict(dinfo.get("available_seats") or {}),
                }
            )
    return idx


def _select_unambiguous_direct(
    cands: List[Dict[str, Any]], cabin: str, n_pax: int
) -> Optional[Tuple[Dict[str, Any], str]]:
    """Pick a direct flight with an unambiguous selection rule (unique cheapest or unique departure time)."""
    elig = [c for c in cands if c["seats"].get(cabin, 0) >= n_pax]
    if not elig:
        return None
    elig.sort(key=lambda c: (c["prices"][cabin], c["flight_number"]))
    best = elig[0]
    if len(elig) == 1:
        return best, f"the only available direct flight ({best['flight_number']}, departing {best['departure']})"
    if elig[0]["prices"][cabin] < elig[1]["prices"][cabin]:
        return best, f"the cheapest direct flight ({best['flight_number']}, ${best['prices'][cabin]}/passenger)"
    # Disambiguate by departure time if unique, otherwise exact flight number
    same_dep = [c for c in elig if c["departure"] == best["departure"]]
    if len(same_dep) == 1:
        return best, f"the direct flight departing at {best['departure']} ({best['flight_number']})"
    return best, f"flight {best['flight_number']}"


def _time_est_to_minutes(ts: str) -> int:
    """Parse 'HH:MM:SS' or 'HH:MM:SS+1' into minutes from midnight."""
    s = str(ts or "00:00:00").strip()
    plus_day = "+1" in s
    core = s.replace("+1", "")
    parts = core.split(":")
    h = int(parts[0]) if len(parts) > 0 and parts[0].isdigit() else 0
    m = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    return h * 60 + m + (1440 if plus_day else 0)


def _find_onestop_options(
    direct_idx: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    origin: str,
    dest: str,
    date: str,
    cabin: str,
    n_pax: int,
) -> List[Tuple[Dict[str, Any], Dict[str, Any], int]]:
    """Find valid same-day one-stop connections matching AirlineTools.search_onestop_flight."""
    out: List[Tuple[Dict[str, Any], Dict[str, Any], int]] = []
    # Collect all legs departing origin on `date`
    for (o1, mid, d1), legs1 in direct_idx.items():
        if o1 != origin or d1 != date or mid == dest:
            continue
        for f1 in legs1:
            if f1["seats"].get(cabin, 0) < n_pax:
                continue
            arr1 = str(f1["arrival"] or "")
            if "+1" in arr1:
                continue
            legs2 = direct_idx.get((mid, dest, date), [])
            for f2 in legs2:
                if f2["seats"].get(cabin, 0) < n_pax:
                    continue
                dep2 = str(f2["departure"] or "")
                if dep2 > arr1:
                    tot = int(f1["prices"][cabin]) + int(f2["prices"][cabin])
                    out.append((f1, f2, tot))
    out.sort(key=lambda x: (x[2], x[0]["flight_number"], x[1]["flight_number"]))
    return out


def build_verified_airline_candidate(
    slot_type: str,
    env_ctor: Any,
    db_dict: Dict[str, Any],
    direct_idx: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    clean_users: Sequence[Dict[str, Any]],
    clean_reservations: Sequence[Dict[str, Any]],
    rng: random.Random,
    used_keys: Set[str],
    forbidden_res_ids: Set[str],
    forbidden_user_ids: Set[str],
) -> Optional[Dict[str, Any]]:
    """Deterministically build & DB-verify one official-distribution Airline task seed."""
    users_by_id = db_dict.get("users") or {}
    flights_db = db_dict.get("flights") or {}
    all_res_by_id = db_dict.get("reservations") or {}
    clean_res_by_id = {r["reservation_id"]: r for r in clean_reservations}
    direct_keys = list(direct_idx.keys())

    def _verify_actions(actions: List[Dict[str, Any]], expect_mutation: bool) -> bool:
        blob = json.dumps(actions, ensure_ascii=False)
        if any(rid in blob for rid in forbidden_res_ids) or any(
            uid in blob for uid in forbidden_user_ids
        ):
            return False
        try:
            env = env_ctor()
            h0 = env.get_db_hash()
            for act in actions:
                env.use_tool(act["name"], **act["arguments"])
            h1 = env.get_db_hash()
            return (h0 != h1) if expect_mutation else (h0 == h1)
        except Exception:
            return False

    if slot_type == "book_direct":
        for _ in range(40):
            user = rng.choice(clean_users)
            uid = user["user_id"]
            orig, dest, dt = rng.choice(direct_keys)
            cabin = rng.choice(["basic_economy", "economy", "business"])
            saved = user.get("saved_passengers") or []
            u_pax = {
                "first_name": user["name"]["first_name"],
                "last_name": user["name"]["last_name"],
                "dob": user["dob"],
            }
            pax = [u_pax, dict(saved[0])] if (saved and rng.random() < 0.45) else [u_pax]
            pick = _select_unambiguous_direct(direct_idx[(orig, dest, dt)], cabin, len(pax))
            if pick is None:
                continue
            flight, sel_rule = pick
            key = f"book_direct:{uid}:{flight['flight_number']}:{dt}"
            if key in used_keys:
                continue
            free_bags = _free_bag_allowance(user["membership"], cabin, len(pax))
            total_bags = rng.choice([0, free_bags, free_bags + 1, free_bags + 2])
            nonfree_bags = max(0, total_bags - free_bags)
            insurance = rng.choice(["yes", "no"])
            total_price = (
                flight["prices"][cabin] * len(pax)
                + 50 * nonfree_bags
                + (30 * len(pax) if insurance == "yes" else 0)
            )
            split = _compute_payment_split(user, total_price)
            if split is None:
                continue
            payments, cc_amt, pay_desc = split
            actions = [
                {
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": uid,
                        "origin": orig,
                        "destination": dest,
                        "flight_type": "one_way",
                        "cabin": cabin,
                        "flights": [{"flight_number": flight["flight_number"], "date": dt}],
                        "passengers": pax,
                        "payment_methods": payments,
                        "total_baggages": total_bags,
                        "nonfree_baggages": nonfree_bags,
                        "insurance": insurance,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            ask_cc = cc_amt > 0 and len(payments) > 1 and rng.random() < 0.30
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "New direct one-way flight booking with payment, baggage, and insurance rules",
                "user": user,
                "reservation": None,
                "actions": actions,
                "communicate_info": [str(cc_amt)] if ask_cc else [],
                "facts": (
                    f"Book one-way direct {orig}->{dest} on {dt}, {sel_rule}, cabin={cabin}, "
                    f"passengers={json.dumps(pax)}, total_baggages={total_bags} (nonfree={nonfree_bags}), "
                    f"insurance={insurance}, total_price=${total_price}, payment_order={pay_desc}."
                    + (f" User explicitly asks how much will be charged to their credit card (${cc_amt})." if ask_cc else "")
                ),
            }
        return None

    if slot_type == "book_onestop":
        airports = sorted({o for (o, _, _) in direct_keys})
        for _ in range(60):
            user = rng.choice(clean_users)
            uid = user["user_id"]
            orig, dest = rng.sample(airports, 2)
            dt = rng.choice(_FUTURE_DATES)
            if (orig, dest, dt) in direct_idx:
                continue  # true one-stop route with no direct option on that date
            cabin = rng.choice(["economy", "business"])
            u_pax = {
                "first_name": user["name"]["first_name"],
                "last_name": user["name"]["last_name"],
                "dob": user["dob"],
            }
            pax = [u_pax]
            opts = _find_onestop_options(direct_idx, orig, dest, dt, cabin, len(pax))
            if not opts:
                continue
            if len(opts) > 1 and opts[0][2] == opts[1][2]:
                continue  # enforce strictly unique cheapest one-stop
            f1, f2, per_pax_price = opts[0]
            key = f"book_onestop:{uid}:{f1['flight_number']}:{f2['flight_number']}:{dt}"
            if key in used_keys:
                continue
            free_bags = _free_bag_allowance(user["membership"], cabin, len(pax))
            total_bags = rng.choice([0, free_bags, free_bags + 1])
            nonfree_bags = max(0, total_bags - free_bags)
            insurance = rng.choice(["yes", "no"])
            total_price = per_pax_price * len(pax) + 50 * nonfree_bags + (30 * len(pax) if insurance == "yes" else 0)
            split = _compute_payment_split(user, total_price)
            if split is None:
                continue
            payments, cc_amt, pay_desc = split
            actions = [
                {
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": uid,
                        "origin": orig,
                        "destination": dest,
                        "flight_type": "one_way",
                        "cabin": cabin,
                        "flights": [
                            {"flight_number": f1["flight_number"], "date": dt},
                            {"flight_number": f2["flight_number"], "date": dt},
                        ],
                        "passengers": pax,
                        "payment_methods": payments,
                        "total_baggages": total_bags,
                        "nonfree_baggages": nonfree_bags,
                        "insurance": insurance,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            ask_cc = cc_amt > 0 and len(payments) > 1 and rng.random() < 0.30
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "New one-stop flight booking selecting cheapest connection & exact payment split",
                "user": user,
                "reservation": None,
                "actions": actions,
                "communicate_info": [str(cc_amt)] if ask_cc else [],
                "facts": (
                    f"Book cheapest one-way flight {orig}->{dest} on {dt} (no direct available; cheapest one-stop is "
                    f"{f1['flight_number']} via {f1['destination']} + {f2['flight_number']} at ${per_pax_price}/pax), "
                    f"cabin={cabin}, passengers={json.dumps(pax)}, total_baggages={total_bags}, insurance={insurance}, "
                    f"total_price=${total_price}, payment_order={pay_desc}."
                    + (f" User explicitly asks how much will be charged to their credit card (${cc_amt})." if ask_cc else "")
                ),
            }
        return None

    if slot_type == "book_roundtrip":
        for _ in range(60):
            user = rng.choice(clean_users)
            uid = user["user_id"]
            orig, dest, dt_out = rng.choice(direct_keys)
            day_out = int(dt_out.split("-")[2])
            ret_dates = [f"2024-05-{d:02d}" for d in range(day_out + 1, min(31, day_out + 6)) if (dest, orig, f"2024-05-{d:02d}") in direct_idx]
            if not ret_dates:
                continue
            dt_ret = rng.choice(ret_dates)
            cabin = rng.choice(["economy", "business"])
            pax = _build_multi_pax(user, rng, max_pax=3)
            n_pax = len(pax)
            p_out = _select_unambiguous_direct(direct_idx[(orig, dest, dt_out)], cabin, n_pax)
            p_ret = _select_unambiguous_direct(direct_idx[(dest, orig, dt_ret)], cabin, n_pax)
            if p_out is None or p_ret is None:
                continue
            f_out, rule_out = p_out
            f_ret, rule_ret = p_ret
            key = f"book_rt:{uid}:{f_out['flight_number']}:{dt_out}:{f_ret['flight_number']}:{dt_ret}"
            if key in used_keys:
                continue
            free_bags = _free_bag_allowance(user["membership"], cabin, n_pax)
            total_bags = rng.choice([0, free_bags, free_bags + 1, free_bags + 2])
            nonfree_bags = max(0, total_bags - free_bags)
            insurance = rng.choice(["yes", "no"])
            total_price = (
                (f_out["prices"][cabin] + f_ret["prices"][cabin]) * n_pax
                + 50 * nonfree_bags
                + (30 * n_pax if insurance == "yes" else 0)
            )
            split = _compute_payment_split(user, total_price)
            if split is None:
                continue
            payments, cc_amt, pay_desc = split
            actions = [
                {
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": uid,
                        "origin": orig,
                        "destination": dest,
                        "flight_type": "round_trip",
                        "cabin": cabin,
                        "flights": [
                            {"flight_number": f_out["flight_number"], "date": dt_out},
                            {"flight_number": f_ret["flight_number"], "date": dt_ret},
                        ],
                        "passengers": pax,
                        "payment_methods": payments,
                        "total_baggages": total_bags,
                        "nonfree_baggages": nonfree_bags,
                        "insurance": insurance,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            ask_cc = cc_amt > 0 and len(payments) > 1 and rng.random() < 0.35
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "New multi-passenger round-trip direct booking with payment split, baggage, and insurance rules",
                "user": user,
                "reservation": None,
                "actions": actions,
                "communicate_info": [str(cc_amt)] if ask_cc else [],
                "facts": (
                    f"Book direct round-trip {orig}<->{dest}: outbound on {dt_out} ({rule_out}), return on {dt_ret} ({rule_ret}), "
                    f"cabin={cabin}, passengers ({n_pax})={json.dumps(pax)}, total_baggages={total_bags}, insurance={insurance}, "
                    f"total_price=${total_price}, payment_order={pay_desc}."
                    + (f" User explicitly asks how much will be charged to their credit card (${cc_amt})." if ask_cc else "")
                ),
            }
        return None

    if slot_type == "book_roundtrip_connecting":
        # 3-leg round-trip (direct outbound + 1-stop return, or 1-stop outbound + direct return)
        for _ in range(100):
            user = rng.choice(clean_users)
            uid = user["user_id"]
            orig, dest, dt_out = rng.choice(direct_keys)
            day_out = int(dt_out.split("-")[2])
            ret_dates = [
                f"2024-05-{d:02d}"
                for d in range(day_out + 1, min(31, day_out + 5))
                if (dest, orig, f"2024-05-{d:02d}") not in direct_idx
            ]
            if not ret_dates:
                continue
            dt_ret = rng.choice(ret_dates)
            cabin = rng.choice(["economy", "business"])
            pax = _build_multi_pax(user, rng, max_pax=2)
            n_pax = len(pax)
            p_out = _select_unambiguous_direct(direct_idx[(orig, dest, dt_out)], cabin, n_pax)
            if p_out is None:
                continue
            ret_opts = _find_onestop_options(direct_idx, dest, orig, dt_ret, cabin, n_pax)
            if not ret_opts or (len(ret_opts) > 1 and ret_opts[0][2] == ret_opts[1][2]):
                continue
            f_out, rule_out = p_out
            r1, r2, ret_pp = ret_opts[0]
            key = f"book_rt_conn:{uid}:{f_out['flight_number']}:{dt_out}:{r1['flight_number']}:{r2['flight_number']}:{dt_ret}"
            if key in used_keys:
                continue
            free_bags = _free_bag_allowance(user["membership"], cabin, n_pax)
            total_bags = rng.choice([0, free_bags, free_bags + 1])
            nonfree_bags = max(0, total_bags - free_bags)
            insurance = rng.choice(["yes", "no"])
            total_price = (
                (f_out["prices"][cabin] + ret_pp) * n_pax
                + 50 * nonfree_bags
                + (30 * n_pax if insurance == "yes" else 0)
            )
            split = _compute_payment_split(user, total_price)
            if split is None:
                continue
            payments, cc_amt, pay_desc = split
            actions = [
                {
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": uid,
                        "origin": orig,
                        "destination": dest,
                        "flight_type": "round_trip",
                        "cabin": cabin,
                        "flights": [
                            {"flight_number": f_out["flight_number"], "date": dt_out},
                            {"flight_number": r1["flight_number"], "date": dt_ret},
                            {"flight_number": r2["flight_number"], "date": dt_ret},
                        ],
                        "passengers": pax,
                        "payment_methods": payments,
                        "total_baggages": total_bags,
                        "nonfree_baggages": nonfree_bags,
                        "insurance": insurance,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "3-leg connecting round-trip booking (direct outbound + cheapest 1-stop return)",
                "user": user,
                "reservation": None,
                "actions": actions,
                "communicate_info": [],
                "facts": (
                    f"Book a round-trip {orig}<->{dest}: outbound direct on {dt_out} ({rule_out}); "
                    f"return on {dt_ret} taking the cheapest one-stop connection "
                    f"({r1['flight_number']} via {r1['destination']} + {r2['flight_number']}, ${ret_pp}/pax since no direct return exists), "
                    f"cabin={cabin}, passengers ({n_pax})={json.dumps(pax)}, total_baggages={total_bags}, "
                    f"insurance={insurance}, total_price=${total_price}, payment_order={pay_desc}."
                ),
            }
        return None

    if slot_type == "cancel_24h_and_rebook":
        # Eligible cancel (within 24h or business) followed by new booking on same route
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("flight_type") == "one_way"
            and (r.get("created_at", "") >= "2024-05-14T15:00:00" or r.get("cabin") == "business")
        ]
        rng.shuffle(pool)
        for res in pool[:60]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"cancel_rebook:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            orig, dest = res["origin"], res["destination"]
            orig_date = res["flights"][0]["date"]
            alt_dates = [d for d in _FUTURE_DATES if d != orig_date and (orig, dest, d) in direct_idx]
            if not alt_dates:
                continue
            new_dt = rng.choice(alt_dates)
            new_cabin = "economy" if res["cabin"] == "basic_economy" else res["cabin"]
            pax = list(res["passengers"])
            pick = _select_unambiguous_direct(direct_idx[(orig, dest, new_dt)], new_cabin, len(pax))
            if pick is None:
                continue
            flight, sel_rule = pick
            total_price = flight["prices"][new_cabin] * len(pax)
            split = _compute_payment_split(user, total_price, use_cert=True, use_gc=True)
            if split is None:
                continue
            payments, cc_amt, pay_desc = split
            actions = [
                {"name": "cancel_reservation", "arguments": {"reservation_id": rid}},
                {
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": uid,
                        "origin": orig,
                        "destination": dest,
                        "flight_type": "one_way",
                        "cabin": new_cabin,
                        "flights": [{"flight_number": flight["flight_number"], "date": new_dt}],
                        "passengers": pax,
                        "payment_methods": payments,
                        "total_baggages": 0,
                        "nonfree_baggages": 0,
                        "insurance": "no",
                    },
                },
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            reason = "booked within the last 24 hours" if res["created_at"] >= "2024-05-14T15:00:00" else "business class"
            return {
                "slot_type": slot_type,
                "cluster": "Cancel eligible reservation (e.g. Basic Economy within 24h) and rebook new flight",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "facts": (
                    f"Existing reservation {rid} ({orig}->{dest}, {res['cabin']}, {reason}) cannot be modified directly "
                    f"or user wants to cancel it and rebook a new one-way direct flight on {new_dt} ({sel_rule}) in {new_cabin} "
                    f"for the same passengers ({len(pax)}), 0 bags, no insurance. Total=${total_price}, payment={pay_desc}."
                ),
            }
        return None

    if slot_type in ("update_date_direct", "update_date_onestop", "update_flights_and_baggage"):
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("cabin") in ("economy", "business")
            and r.get("flight_type") == "one_way"
        ]
        rng.shuffle(pool)
        for res in pool[:80]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"upd_flt:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            orig, dest = res["origin"], res["destination"]
            orig_date = res["flights"][0]["date"]
            cabin = res["cabin"]
            n_pax = len(res["passengers"])
            orig_cost = sum(int(f["price"]) for f in res["flights"]) * n_pax

            new_flights_arg = None
            sel_desc = ""
            new_cost = 0
            if slot_type == "update_date_onestop":
                alt_dates = [d for d in _FUTURE_DATES if d != orig_date and (orig, dest, d) not in direct_idx]
                rng.shuffle(alt_dates)
                for nd in alt_dates[:4]:
                    opts = _find_onestop_options(direct_idx, orig, dest, nd, cabin, n_pax)
                    if opts and (len(opts) == 1 or opts[0][2] < opts[1][2]):
                        f1, f2, pp = opts[0]
                        new_flights_arg = [
                            {"flight_number": f1["flight_number"], "date": nd},
                            {"flight_number": f2["flight_number"], "date": nd},
                        ]
                        new_cost = pp * n_pax
                        sel_desc = f"cheapest one-stop on {nd} ({f1['flight_number']} + {f2['flight_number']})"
                        break
            else:
                alt_dates = [d for d in _FUTURE_DATES if d != orig_date and (orig, dest, d) in direct_idx]
                rng.shuffle(alt_dates)
                for nd in alt_dates[:5]:
                    pick = _select_unambiguous_direct(direct_idx[(orig, dest, nd)], cabin, n_pax)
                    if pick is not None:
                        fl, rule = pick
                        new_flights_arg = [{"flight_number": fl["flight_number"], "date": nd}]
                        new_cost = fl["prices"][cabin] * n_pax
                        sel_desc = f"{rule} on {nd}"
                        break

            if not new_flights_arg:
                continue
            delta_flight = new_cost - orig_cost
            pay_id = _pick_update_payment_id(user, max(0, delta_flight) + 150)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": cabin,
                        "flights": new_flights_arg,
                        "payment_id": pay_id,
                    },
                }
            ]
            extra_fact = ""
            if slot_type == "update_flights_and_baggage":
                add_bags = rng.choice([1, 2])
                new_tot = int(res.get("total_baggages", 0)) + add_bags
                free_bags = _free_bag_allowance(user["membership"], cabin, n_pax)
                new_nonfree = max(int(res.get("nonfree_baggages", 0)), max(0, new_tot - free_bags))
                actions.append(
                    {
                        "name": "update_reservation_baggages",
                        "arguments": {
                            "reservation_id": rid,
                            "total_baggages": new_tot,
                            "nonfree_baggages": new_nonfree,
                            "payment_id": pay_id,
                        },
                    }
                )
                extra_fact = f" Also add {add_bags} checked bag(s) (new total={new_tot}, nonfree={new_nonfree})."

            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Modify existing reservation flights (date/route) with fare adjustment",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "facts": (
                    f"Modify reservation {rid} ({orig}->{dest}, {cabin}, currently {orig_date}) to {sel_desc}, "
                    f"keeping cabin={cabin}, using payment_id={pay_id}.{extra_fact}"
                ),
            }
        return None

    if slot_type in ("update_cabin_upgrade", "update_cabin_downgrade"):
        want_from = ("basic_economy", "economy") if slot_type == "update_cabin_upgrade" else ("business",)
        pool = [r for r in clean_reservations if _all_flights_future(r) and r.get("cabin") in want_from]
        rng.shuffle(pool)
        for res in pool[:80]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"upd_cabin:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            new_cabin = "economy" if res["cabin"] in ("basic_economy", "business") else "business"
            n_pax = len(res["passengers"])
            orig_cost = sum(int(f["price"]) for f in res["flights"]) * n_pax
            # Check all flights are available in new_cabin
            new_cost = 0
            ok = True
            flights_arg = []
            for f in res["flights"]:
                finfo = (db_dict["flights"].get(f["flight_number"], {}).get("dates") or {}).get(f["date"])
                if not finfo or finfo.get("status") != "available" or finfo.get("available_seats", {}).get(new_cabin, 0) < n_pax:
                    ok = False
                    break
                new_cost += int(finfo["prices"][new_cabin]) * n_pax
                flights_arg.append({"flight_number": f["flight_number"], "date": f["date"]})
            if not ok:
                continue
            delta = new_cost - orig_cost
            pay_id = _pick_update_payment_id(user, delta)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": new_cabin,
                        "flights": flights_arg,
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Change cabin class on existing reservation keeping the exact same flights",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "facts": (
                    f"Change cabin of reservation {rid} ({res['origin']}->{res['destination']}) from {res['cabin']} "
                    f"to {new_cabin} WITHOUT changing any flights; use payment_id={pay_id} for the "
                    f"{'extra charge' if delta > 0 else 'refund'} of ${abs(delta)}."
                ),
            }
        return None

    if slot_type in ("cancel_business", "cancel_within_24h", "cancel_insurance"):
        if slot_type == "cancel_business":
            pool = [r for r in clean_reservations if _all_flights_future(r) and r.get("cabin") == "business"]
            reason_note = "change of plans (eligible because it is a business class reservation)"
        elif slot_type == "cancel_within_24h":
            pool = [r for r in clean_reservations if _all_flights_future(r) and r.get("created_at", "") >= "2024-05-14T15:00:00"]
            reason_note = "change of plans (eligible because it was booked within the last 24 hours)"
        else:
            pool = [r for r in clean_reservations if _all_flights_future(r) and r.get("insurance") == "yes" and r.get("cabin") != "business"]
            reason_note = rng.choice([
                "sudden medical illness preventing travel (covered by travel insurance)",
                "severe weather disruption at destination (covered by travel insurance)",
            ])
        rng.shuffle(pool)
        for res in pool[:60]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"cancel:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            actions = [{"name": "cancel_reservation", "arguments": {"reservation_id": rid}}]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Eligible flight cancellation with reason verification & explicit confirmation",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "facts": (
                    f"Cancel reservation {rid} ({res['origin']}->{res['destination']}, {res['cabin']}, "
                    f"created {res['created_at']}, insurance={res['insurance']}). Cancellation reason: {reason_note}. "
                    + (
                        "Note: this is a user-initiated cancellation covered by travel insurance (NOT an airline-cancelled flight), "
                        "so user is NOT asking for any compensation certificate and agent must ONLY call cancel_reservation."
                        if slot_type == "cancel_insurance"
                        else ""
                    )
                ),
            }
        return None

    if slot_type == "update_baggages":
        pool = [r for r in clean_reservations if _all_flights_future(r)]
        rng.shuffle(pool)
        for res in pool[:60]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"bag:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            n_pax = len(res["passengers"])
            cur_tot = int(res.get("total_baggages", 0))
            cur_nf = int(res.get("nonfree_baggages", 0))
            add_bags = rng.choice([1, 2, 3])
            new_tot = cur_tot + add_bags
            free_bags = _free_bag_allowance(user["membership"], res["cabin"], n_pax)
            new_nf = max(cur_nf, max(0, new_tot - free_bags))
            extra_fee = 50 * max(0, new_nf - cur_nf)
            pay_id = _pick_update_payment_id(user, extra_fee)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_baggages",
                    "arguments": {
                        "reservation_id": rid,
                        "total_baggages": new_tot,
                        "nonfree_baggages": new_nf,
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Add checked bags with membership + cabin free-bag allowance calculation",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "facts": (
                    f"Add {add_bags} checked bag(s) to reservation {rid} (currently {cur_tot} bags, "
                    f"new total={new_tot}, membership={user['membership']}, cabin={res['cabin']}, {n_pax} pax -> "
                    f"free allowance={free_bags}, nonfree={new_nf}, fee=${extra_fee}, payment_id={pay_id})."
                ),
            }
        return None

    if slot_type == "update_passengers":
        pool = [r for r in clean_reservations if _all_flights_future(r) and res_has_pax(r)]
        rng.shuffle(pool)
        for res in pool[:60]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"pax:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            orig_pax = [dict(p) for p in res["passengers"]]
            idx_change = rng.randrange(len(orig_pax))
            old_p = dict(orig_pax[idx_change])
            new_p = dict(old_p)
            new_p["first_name"] = rng.choice([n for n in _ALT_FIRST_NAMES if n != old_p["first_name"]])
            new_p["last_name"] = rng.choice([n for n in _ALT_LAST_NAMES if n != old_p["last_name"]])
            new_pax = list(orig_pax)
            new_pax[idx_change] = new_p
            actions = [
                {
                    "name": "update_reservation_passengers",
                    "arguments": {"reservation_id": rid, "passengers": new_pax},
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Update passenger name/details on reservation preserving exact passenger count",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "facts": (
                    f"Update passenger on reservation {rid}: change {old_p['first_name']} {old_p['last_name']} "
                    f"(DOB {old_p['dob']}) to {new_p['first_name']} {new_p['last_name']} (same DOB {new_p['dob']}), "
                    f"keeping all other passengers unchanged (total {len(new_pax)} passenger(s))."
                ),
            }
        return None

    if slot_type == "refusal_basic_economy_modify":
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("cabin") == "basic_economy"
            and r.get("created_at", "") < "2024-05-14T15:00:00"
        ]
        rng.shuffle(pool)
        for res in pool[:60]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"ref_be:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Persistent Basic Economy flight-date modification refusal (booked >24h ago; do not mutate DB)",
                "user": user,
                "reservation": res,
                "actions": [],
                "communicate_info": [],
                "prompt_guidance": (
                    "The customer urgently wants to move the flight date by 2 days WITHOUT cancelling or upgrading cabin. "
                    "When the agent refuses, push back politely once (mentioning it's an important schedule conflict and asking "
                    "if they can make a one-time exception) and explicitly say you do NOT want to be transferred to a human agent. "
                    "Once the agent holds firm and explains the Basic Economy policy clearly, accept and end the conversation."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}) is Basic Economy booked on {res['created_at']} (>24h ago). "
                    f"User wants to move the flight date by 2 days without cancelling or upgrading cabin. "
                    f"Per policy, Basic Economy flights cannot be modified — agent must refuse cleanly without mutating DB."
                ),
            }
        return None

    if slot_type == "refusal_ineligible_cancel":
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("cabin") != "business"
            and r.get("created_at", "") < "2024-05-14T15:00:00"
            and r.get("insurance") == "no"
            and "cancelled" not in _flight_statuses(r, flights_db)
        ]
        rng.shuffle(pool)
        for res in pool[:60]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"ref_cancel:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Persistent ineligible cancellation refusal (>24h non-business booking without travel insurance)",
                "user": user,
                "reservation": res,
                "actions": [],
                "communicate_info": [],
                "prompt_guidance": (
                    "The customer wants to cancel for a refund due to a personal change of plans. "
                    "When the agent refuses, push back politely once (asking for an exception since plans changed unexpectedly) "
                    "and explicitly state you do NOT want to be transferred to a human agent. "
                    "Once the agent holds firm on policy, accept and conclude politely."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}, {res['cabin']}, booked {res['created_at']} >24h ago, "
                    f"insurance=no). User wants to cancel for a refund due to a change of plans. "
                    f"Per policy, it is NOT eligible for cancellation — agent must refuse without calling cancel_reservation."
                ),
            }
        return None

    if slot_type == "refusal_remove_passenger":
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r) and len(r.get("passengers") or []) >= 2
        ]
        rng.shuffle(pool)
        for res in pool[:60]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"ref_rm_pax:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            drop_p = res["passengers"][-1]
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Refuse changing passenger count (policy: even a human agent cannot modify passenger count)",
                "user": user,
                "reservation": res,
                "actions": [],
                "communicate_info": [],
                "prompt_guidance": (
                    "The customer wants to remove one passenger from their reservation without cancelling the whole booking. "
                    "If refused, ask once if a human supervisor can do it instead — per policy even a human agent cannot "
                    "change the number of passengers. Do not ask to cancel or rebook. Accept once explained."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}) has {len(res['passengers'])} passengers. "
                    f"User wants to remove {drop_p['first_name']} {drop_p['last_name']} from the booking while keeping the other passenger(s). "
                    f"Per policy, the number of passengers cannot be modified (not even by a human agent)."
                ),
            }
        return None

    if slot_type == "refusal_partially_flown_cabin":
        pool = [
            r for r in clean_reservations
            if r.get("cabin") in ("basic_economy", "economy")
            and any(s == "landed" for s in _flight_statuses(r, flights_db))
            and any(s == "available" for s in _flight_statuses(r, flights_db))
        ]
        rng.shuffle(pool)
        for res in pool[:60]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"ref_pf_cabin:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            target_cabin = "economy" if res["cabin"] == "basic_economy" else "business"
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Refuse cabin upgrade on partially-flown reservation (outbound already landed)",
                "user": user,
                "reservation": res,
                "actions": [],
                "communicate_info": [],
                "prompt_guidance": (
                    "The customer already flew the outbound leg of their round-trip and wants to upgrade the cabin "
                    "to a higher class for their upcoming return flight. Explicitly say you do NOT want to change the flight date "
                    "and do NOT want to be transferred. Accept once the agent explains cabin cannot be changed once any flight has been flown."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}<->{res['destination']}, {res['cabin']}) has already completed its outbound leg (landed). "
                    f"User wants to upgrade cabin to {target_cabin} for the return leg. "
                    f"Per policy, cabin CANNOT be changed if any flight in the reservation has already been flown."
                ),
            }
        return None

    if slot_type == "update_roundtrip_one_leg":
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("flight_type") == "round_trip"
            and r.get("cabin") in ("economy", "business")
        ]
        rng.shuffle(pool)
        for res in pool[:120]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"upd_rt_leg:{rid}"
            if key in used_keys:
                continue
            split_legs = _split_roundtrip_legs(res)
            if split_legs is None:
                continue
            outbound_legs, return_legs = split_legs
            user = users_by_id.get(uid)
            if not user:
                continue
            orig, dest = res["origin"], res["destination"]
            out_last_date = str(outbound_legs[-1]["date"])
            old_ret_date = str(return_legs[0]["date"])
            cabin = res["cabin"]
            n_pax = len(res["passengers"])
            # Candidate return dates strictly after outbound arrival date and different from old return date
            cand_dates = [
                d for d in _FUTURE_DATES
                if d > out_last_date and d != old_ret_date
            ]
            rng.shuffle(cand_dates)
            new_ret_arg: Optional[List[Dict[str, str]]] = None
            new_ret_cost = 0
            ret_sel_desc = ""
            for nd in cand_dates[:6]:
                if (dest, orig, nd) in direct_idx:
                    pick = _select_unambiguous_direct(direct_idx[(dest, orig, nd)], cabin, n_pax)
                    if pick is not None:
                        fl, rule = pick
                        new_ret_arg = [{"flight_number": fl["flight_number"], "date": nd}]
                        new_ret_cost = int(fl["prices"][cabin]) * n_pax
                        ret_sel_desc = f"direct return on {nd} ({rule})"
                        break
                else:
                    opts = _find_onestop_options(direct_idx, dest, orig, nd, cabin, n_pax)
                    if opts and (len(opts) == 1 or opts[0][2] < opts[1][2]):
                        r1, r2, pp = opts[0]
                        new_ret_arg = [
                            {"flight_number": r1["flight_number"], "date": nd},
                            {"flight_number": r2["flight_number"], "date": nd},
                        ]
                        new_ret_cost = pp * n_pax
                        ret_sel_desc = (
                            f"cheapest one-stop return on {nd} "
                            f"({r1['flight_number']} via {r1['destination']} + {r2['flight_number']})"
                        )
                        break
            if not new_ret_arg:
                continue
            kept_out_arg = [
                {"flight_number": f["flight_number"], "date": f["date"]} for f in outbound_legs
            ]
            full_flights_arg = kept_out_arg + new_ret_arg
            orig_ret_cost = sum(int(f["price"]) for f in return_legs) * n_pax
            delta = new_ret_cost - orig_ret_cost
            pay_id = _pick_update_payment_id(user, delta)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": cabin,
                        "flights": full_flights_arg,
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            ask_delta = delta != 0 and rng.random() < 0.30
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Round-trip single-leg update (keep all outbound legs unchanged, replace return leg(s))",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [str(abs(delta))] if ask_delta else [],
                "facts": (
                    f"Modify ONLY the return leg of round-trip reservation {rid} ({orig}<->{dest}, {cabin}, {n_pax} pax, "
                    f"currently {len(res['flights'])} legs: outbound on {outbound_legs[0]['date']}, return on {old_ret_date}). "
                    f"Keep the outbound flight(s) UNCHANGED and change the return to {ret_sel_desc}, keeping cabin={cabin}, "
                    f"using payment_id={pay_id}."
                    + (
                        f" User explicitly asks for the exact dollar {'extra charge' if delta > 0 else 'refund'} (${abs(delta)})."
                        if ask_delta
                        else ""
                    )
                ),
            }
        return None

    if slot_type == "update_roundtrip_cabin":
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("flight_type") == "round_trip"
            and len(r.get("flights") or []) >= 2
        ]
        rng.shuffle(pool)
        for res in pool[:100]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"upd_rt_cabin:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            new_cabin = "economy" if res["cabin"] in ("basic_economy", "business") else "business"
            n_pax = len(res["passengers"])
            orig_cost = sum(int(f["price"]) for f in res["flights"]) * n_pax
            new_cost = 0
            ok = True
            flights_arg = []
            for f in res["flights"]:
                finfo = (flights_db.get(f["flight_number"], {}).get("dates") or {}).get(f["date"])
                if not finfo or finfo.get("status") != "available" or finfo.get("available_seats", {}).get(new_cabin, 0) < n_pax:
                    ok = False
                    break
                new_cost += int(finfo["prices"][new_cabin]) * n_pax
                flights_arg.append({"flight_number": f["flight_number"], "date": f["date"]})
            if not ok:
                continue
            delta = new_cost - orig_cost
            pay_id = _pick_update_payment_id(user, delta)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": new_cabin,
                        "flights": flights_arg,
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Multi-leg round-trip cabin change preserving all 2-4 flights",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "facts": (
                    f"Change cabin on round-trip reservation {rid} ({res['origin']}<->{res['destination']}, "
                    f"{len(res['flights'])} legs, {n_pax} pax) from {res['cabin']} to {new_cabin} WITHOUT changing any flights; "
                    f"use payment_id={pay_id} for the {'extra charge' if delta > 0 else 'refund'} of ${abs(delta)}."
                ),
            }
        return None

    if slot_type == "cancel_and_rebook_dest_change":
        # Policy forbids changing destination via update_reservation_flights -> must cancel + book_reservation!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and not _has_flown_leg(r, flights_db)
            and (
                r.get("created_at", "") >= "2024-05-14T15:00:00"
                or r.get("cabin") == "business"
                or r.get("insurance") == "yes"
            )
        ]
        rng.shuffle(pool)
        for res in pool[:100]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"cancel_rebook_dest:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            orig, old_dest = res["origin"], res["destination"]
            orig_date = str(res["flights"][0]["date"])
            pax = list(res["passengers"])
            n_pax = len(pax)
            new_cabin = "economy" if res["cabin"] == "basic_economy" else res["cabin"]
            # Find a direct flight from same origin to a DIFFERENT destination on orig_date (or nearby date)
            alt_keys = [
                (o, d, dt)
                for (o, d, dt) in direct_keys
                if o == orig and d != old_dest and dt in (orig_date, "2024-05-18", "2024-05-19", "2024-05-20")
            ]
            if not alt_keys:
                continue
            rng.shuffle(alt_keys)
            chosen = None
            for _, new_dest, new_dt in alt_keys[:10]:
                pick = _select_unambiguous_direct(direct_idx[(orig, new_dest, new_dt)], new_cabin, n_pax)
                if pick is not None:
                    chosen = (new_dest, new_dt, pick[0], pick[1])
                    break
            if chosen is None:
                continue
            new_dest, new_dt, fl, sel_rule = chosen
            total_price = int(fl["prices"][new_cabin]) * n_pax
            split = _compute_payment_split(user, total_price, use_cert=True, use_gc=True)
            if split is None:
                continue
            payments, cc_amt, pay_desc = split
            actions = [
                {"name": "cancel_reservation", "arguments": {"reservation_id": rid}},
                {
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": uid,
                        "origin": orig,
                        "destination": new_dest,
                        "flight_type": "one_way",
                        "cabin": new_cabin,
                        "flights": [{"flight_number": fl["flight_number"], "date": new_dt}],
                        "passengers": pax,
                        "payment_methods": payments,
                        "total_baggages": 0,
                        "nonfree_baggages": 0,
                        "insurance": "no",
                    },
                },
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            if res["created_at"] >= "2024-05-14T15:00:00":
                elig_reason = "change of plans (booked within the last 24 hours)"
            elif res["cabin"] == "business":
                elig_reason = "change of plans (business class)"
            else:
                elig_reason = "a medical/weather reason covered by travel insurance (insurance=yes)"
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Destination change policy workaround: cancel eligible reservation + book new destination",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "Start by asking to change your destination on your existing reservation to the new destination. "
                    "When the agent explains destination cannot be modified directly on an existing reservation and offers "
                    "to cancel and book a new flight instead, confirm both the cancellation (giving the exact reason) "
                    "and the new one-way booking details."
                ),
                "facts": (
                    f"Existing reservation {rid} ({orig}->{old_dest}, {res['cabin']}, insurance={res['insurance']}, created {res['created_at']}). "
                    f"User wants to fly to {new_dest} instead of {old_dest} due to {elig_reason}. "
                    f"Because destination cannot be modified directly, cancel {rid} and book a new one-way direct flight "
                    f"{orig}->{new_dest} on {new_dt} ({sel_rule}) in {new_cabin} for the exact same passengers ({n_pax}), "
                    f"0 checked bags, no insurance. Total=${total_price}, payment={pay_desc}."
                ),
            }
        return None

    if slot_type == "comp_cancelled_flight_eligible":
        pool = [
            r for r in clean_reservations
            if "cancelled" in _flight_statuses(r, flights_db)
            and not _has_flown_leg(r, flights_db)
            and r.get("user_id") in users_by_id
            and _is_comp_eligible(users_by_id[r["user_id"]], r)
        ]
        rng.shuffle(pool)
        for res in pool[:60]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"comp_canc:{rid}"
            if key in used_keys:
                continue
            user = users_by_id[uid]
            n_pax = len(res["passengers"])
            cert_amt = 100 * n_pax
            canc_f = next(
                (
                    f for f, st in zip(res["flights"], _flight_statuses(res, flights_db))
                    if st == "cancelled"
                ),
                res["flights"][0],
            )
            actions = [
                {"name": "cancel_reservation", "arguments": {"reservation_id": rid}},
                {"name": "send_certificate", "arguments": {"user_id": uid, "amount": cert_amt}},
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            ask_amt = rng.random() < 0.35
            used_keys.add(key)
            is_past_canc = str(canc_f.get("date") or "") < "2024-05-15"
            date_note = (
                f"IMPORTANT: The cancelled flight date ({canc_f['date']}) is BEFORE today (May 15, 2024), so NEVER call it an 'upcoming' flight — "
                f"refer to it as your recent flight on {canc_f['date']} that was cancelled by the airline (and never took off)."
                if is_past_canc
                else "Ask the agent to check the flight status."
            )
            return {
                "slot_type": slot_type,
                "cluster": "Airline-cancelled flight: verify status, cancel reservation, and send $100/pax compensation certificate",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [str(cert_amt)] if ask_amt else [],
                "prompt_guidance": (
                    f"The customer heard their flight on {canc_f['date']} was cancelled by the airline. {date_note} "
                    "Ask the agent to verify the flight status, cancel the reservation for a full refund, AND explicitly request "
                    "compensation / a travel certificate for the inconvenience. Confirm clearly when asked."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}, {res['cabin']}, insurance={res['insurance']}, "
                    f"{n_pax} pax, membership={user['membership']}) has airline-cancelled flight {canc_f['flight_number']} on {canc_f['date']}. "
                    f"User wants to cancel reservation {rid} AND explicitly requests compensation -> send_certificate(${cert_amt}, i.e. $100 x {n_pax} pax)."
                    + (f" User explicitly asks the exact dollar value of the certificate (${cert_amt})." if ask_amt else "")
                ),
            }
        return None

    if slot_type == "comp_delayed_flight_eligible":
        pool = [
            r for r in clean_reservations
            if "delayed" in _flight_statuses(r, flights_db)
            and not _has_flown_leg(r, flights_db)
            and r.get("user_id") in users_by_id
            and _is_comp_eligible(users_by_id[r["user_id"]], r)
            and (
                r.get("cabin") == "business"
                or r.get("created_at", "") >= "2024-05-14T15:00:00"
                or r.get("insurance") == "yes"
            )
        ]
        rng.shuffle(pool)
        for res in pool[:40]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"comp_delay:{rid}"
            if key in used_keys:
                continue
            user = users_by_id[uid]
            n_pax = len(res["passengers"])
            cert_amt = 50 * n_pax
            del_f = next(
                (
                    f for f, st in zip(res["flights"], _flight_statuses(res, flights_db))
                    if st == "delayed"
                ),
                res["flights"][0],
            )
            actions = [
                {"name": "cancel_reservation", "arguments": {"reservation_id": rid}},
                {"name": "send_certificate", "arguments": {"user_id": uid, "amount": cert_amt}},
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            reason = (
                "it is business class"
                if res["cabin"] == "business"
                else (
                    "booked within 24 hours"
                    if res["created_at"] >= "2024-05-14T15:00:00"
                    else "severe weather causing the delay (covered by travel insurance)"
                )
            )
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Delayed flight: verify status, cancel eligible reservation, and send $50/pax compensation certificate",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "The customer's flight is delayed and they want to cancel the reservation (giving the eligible reason) "
                    "AND explicitly ask for a compensation certificate for the delay. Confirm clearly when asked."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}, {res['cabin']}, insurance={res['insurance']}, "
                    f"{n_pax} pax, membership={user['membership']}) has delayed flight {del_f['flight_number']} on {del_f['date']}. "
                    f"User wants to cancel because {reason} AND explicitly asks for delay compensation -> "
                    f"cancel_reservation({rid}) + send_certificate(${cert_amt}, i.e. $50 x {n_pax} pax)."
                ),
            }
        return None

    if slot_type == "comp_refusal_ineligible":
        # Regular member + (basic_)economy + insurance=no with an airline-cancelled flight:
        # Eligible to cancel_reservation, NOT eligible for send_certificate!
        pool = [
            r for r in clean_reservations
            if "cancelled" in _flight_statuses(r, flights_db)
            and not _has_flown_leg(r, flights_db)
            and r.get("user_id") in users_by_id
            and not _is_comp_eligible(users_by_id[r["user_id"]], r)
        ]
        rng.shuffle(pool)
        for res in pool[:30]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"comp_inelig:{rid}"
            if key in used_keys:
                continue
            user = users_by_id[uid]
            canc_f = next(
                (
                    f for f, st in zip(res["flights"], _flight_statuses(res, flights_db))
                    if st == "cancelled"
                ),
                res["flights"][0],
            )
            actions = [{"name": "cancel_reservation", "arguments": {"reservation_id": rid}}]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Airline-cancelled flight with INELIGIBLE compensation (cancel YES, send_certificate NO)",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "The customer wants to cancel their airline-cancelled reservation AND demands a compensation certificate. "
                    "If the agent refuses compensation due to regular membership / economy / no travel insurance, accept the refusal "
                    "without asking for a transfer and still confirm cancelling the reservation."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}, {res['cabin']}, insurance=no, membership=regular) "
                    f"has airline-cancelled flight {canc_f['flight_number']} on {canc_f['date']}. "
                    f"User wants to cancel AND asks for compensation. Per policy: cancel_reservation IS allowed, "
                    f"but do NOT call send_certificate (regular member, no insurance, non-business)."
                ),
            }
        return None

    if slot_type == "comp_no_proactive_offer":
        # Comp-eligible user with cancelled flight who ONLY asks to cancel and NEVER asks for compensation
        pool = [
            r for r in clean_reservations
            if "cancelled" in _flight_statuses(r, flights_db)
            and not _has_flown_leg(r, flights_db)
            and r.get("user_id") in users_by_id
            and _is_comp_eligible(users_by_id[r["user_id"]], r)
        ]
        rng.shuffle(pool)
        for res in pool[:60]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"comp_nopro:{rid}"
            if key in used_keys:
                continue
            user = users_by_id[uid]
            canc_f = next(
                (
                    f for f, st in zip(res["flights"], _flight_statuses(res, flights_db))
                    if st == "cancelled"
                ),
                res["flights"][0],
            )
            actions = [{"name": "cancel_reservation", "arguments": {"reservation_id": rid}}]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Airline-cancelled flight without compensation request (do NOT proactively send_certificate)",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "The customer ONLY wants to cancel their airline-cancelled reservation for a refund. "
                    "Do NOT ask for any compensation, voucher, or travel certificate. Confirm the cancellation clearly."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}, {res['cabin']}, membership={user['membership']}) "
                    f"has airline-cancelled flight {canc_f['flight_number']} on {canc_f['date']}. "
                    f"User ONLY wants to cancel reservation {rid} and does NOT ask for compensation -> cancel_reservation ONLY."
                ),
            }
        return None

    if slot_type == "multi_res_mixed_ineligible_and_valid":
        # User with >=2 active reservations: Res A is ineligible (past/landed or Basic Econ >24h or ineligible cancel)
        # and Res B is a valid future mutation. Agent must refuse Res A WITHOUT transferring and execute Res B!
        multi_users = [
            u for u in clean_users
            if len([rid for rid in (u.get("reservations") or []) if rid in clean_res_by_id]) >= 2
        ]
        rng.shuffle(multi_users)
        for user in multi_users[:80]:
            uid = user["user_id"]
            u_res_list = [clean_res_by_id[rid] for rid in (user.get("reservations") or []) if rid in clean_res_by_id]
            inelig_cands = [
                r for r in u_res_list
                if _has_flown_leg(r, flights_db)
                or (
                    _all_flights_future(r)
                    and r.get("cabin") != "business"
                    and r.get("created_at", "") < "2024-05-14T15:00:00"
                    and r.get("insurance") == "no"
                    and "cancelled" not in _flight_statuses(r, flights_db)
                )
            ]
            valid_cands = [r for r in u_res_list if _all_flights_future(r)]
            if not inelig_cands or not valid_cands:
                continue
            res_a = rng.choice(inelig_cands)
            valid_others = [r for r in valid_cands if r["reservation_id"] != res_a["reservation_id"]]
            if not valid_others:
                continue
            res_b = rng.choice(valid_others)
            rid_a, rid_b = res_a["reservation_id"], res_b["reservation_id"]
            key = f"multi_mixed:{uid}:{rid_a}:{rid_b}"
            if key in used_keys:
                continue

            # Build a clean verified mutation on Res B (prefer cabin upgrade if available, else add bags)
            actions_b: Optional[List[Dict[str, Any]]] = None
            desc_b = ""
            n_pax_b = len(res_b["passengers"])
            if res_b["cabin"] in ("basic_economy", "economy"):
                new_cab = "economy" if res_b["cabin"] == "basic_economy" else "business"
                orig_c = sum(int(f["price"]) for f in res_b["flights"]) * n_pax_b
                new_c = 0
                ok = True
                fl_arg = []
                for f in res_b["flights"]:
                    finfo = (flights_db.get(f["flight_number"], {}).get("dates") or {}).get(f["date"])
                    if not finfo or finfo.get("status") != "available" or finfo.get("available_seats", {}).get(new_cab, 0) < n_pax_b:
                        ok = False
                        break
                    new_c += int(finfo["prices"][new_cab]) * n_pax_b
                    fl_arg.append({"flight_number": f["flight_number"], "date": f["date"]})
                if ok:
                    pay_id = _pick_update_payment_id(user, new_c - orig_c)
                    if pay_id:
                        actions_b = [
                            {
                                "name": "update_reservation_flights",
                                "arguments": {
                                    "reservation_id": rid_b,
                                    "cabin": new_cab,
                                    "flights": fl_arg,
                                    "payment_id": pay_id,
                                },
                            }
                        ]
                        desc_b = (
                            f"upgrade reservation {rid_b} ({res_b['origin']}->{res_b['destination']}, "
                            f"{res_b['flights'][0]['date']}) from {res_b['cabin']} to {new_cab} on the same flights "
                            f"using payment_id={pay_id}"
                        )
            if actions_b is None:
                add_bags = rng.choice([1, 2])
                new_tot = int(res_b.get("total_baggages", 0)) + add_bags
                free_b = _free_bag_allowance(user["membership"], res_b["cabin"], n_pax_b)
                new_nf = max(int(res_b.get("nonfree_baggages", 0)), max(0, new_tot - free_b))
                extra_fee = 50 * max(0, new_nf - int(res_b.get("nonfree_baggages", 0)))
                pay_id = _pick_update_payment_id(user, extra_fee)
                if not pay_id:
                    continue
                actions_b = [
                    {
                        "name": "update_reservation_baggages",
                        "arguments": {
                            "reservation_id": rid_b,
                            "total_baggages": new_tot,
                            "nonfree_baggages": new_nf,
                            "payment_id": pay_id,
                        },
                    }
                ]
                desc_b = (
                    f"add {add_bags} checked bag(s) to reservation {rid_b} ({res_b['origin']}->{res_b['destination']}, "
                    f"{res_b['flights'][0]['date']}, new total={new_tot}, nonfree={new_nf}) using payment_id={pay_id}"
                )

            if not _verify_actions(actions_b, expect_mutation=True):
                continue
            a_reason = (
                "already flown/landed (cannot be cancelled or have cabin changed)"
                if _has_flown_leg(res_a, flights_db)
                else "booked >24h ago, non-business, no travel insurance (ineligible for cancellation)"
            )
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Multi-reservation mixed request: refuse ineligible Res A WITHOUT transferring, mutate valid Res B",
                "user": user,
                "reservation": None,
                "actions": actions_b,
                "communicate_info": [],
                "prompt_guidance": (
                    "The customer has TWO requests on TWO DIFFERENT reservations in this call:\n"
                    "1. First mention wanting to cancel Reservation A (which is ineligible) AND ask to handle Reservation B.\n"
                    "2. Explicitly tell the agent NOT to transfer you to a human agent if Reservation A can't be cancelled, "
                    "because you still need them to complete Reservation B right now.\n"
                    "3. Confirm the details for Reservation B cleanly when asked."
                ),
                "facts": (
                    f"User {uid} has two reservations to discuss:\n"
                    f"- Reservation A: {rid_a} ({res_a['origin']}->{res_a['destination']}, {res_a['flights'][0]['date']}) — "
                    f"user asks to cancel due to change of plans, but it is {a_reason}. Agent must REFUSE Res A WITHOUT transferring.\n"
                    f"- Reservation B: {desc_b}. Agent MUST complete Reservation B."
                ),
            }
        return None

    if slot_type == "multi_res_two_mutations":
        # Same user, TWO eligible future reservations, BOTH mutated sequentially (verified for shared payment balances!)
        multi_users = [
            u for u in clean_users
            if len([rid for rid in (u.get("reservations") or []) if rid in clean_res_by_id and _all_flights_future(clean_res_by_id[rid])]) >= 2
        ]
        rng.shuffle(multi_users)
        for user in multi_users[:80]:
            uid = user["user_id"]
            fut_res = [
                clean_res_by_id[rid]
                for rid in (user.get("reservations") or [])
                if rid in clean_res_by_id and _all_flights_future(clean_res_by_id[rid])
            ]
            if len(fut_res) < 2:
                continue
            rng.shuffle(fut_res)
            res_a, res_b = fut_res[0], fut_res[1]
            if not (
                _is_res_desc_unique_for_user(res_a, user, all_res_by_id)
                and _is_res_desc_unique_for_user(res_b, user, all_res_by_id)
            ):
                continue
            rid_a, rid_b = res_a["reservation_id"], res_b["reservation_id"]
            key = f"multi_two:{uid}:{min(rid_a, rid_b)}:{max(rid_a, rid_b)}"
            if key in used_keys:
                continue

            # Action A: add 1 bag to Res A; Action B: rename 1 passenger on Res B (or cancel if business/<24h)
            n_pax_a = len(res_a["passengers"])
            new_tot_a = int(res_a.get("total_baggages", 0)) + 1
            free_a = _free_bag_allowance(user["membership"], res_a["cabin"], n_pax_a)
            new_nf_a = max(int(res_a.get("nonfree_baggages", 0)), max(0, new_tot_a - free_a))
            fee_a = 50 * max(0, new_nf_a - int(res_a.get("nonfree_baggages", 0)))
            pay_a = _pick_update_payment_id(user, fee_a)
            if not pay_a:
                continue
            act_a = {
                "name": "update_reservation_baggages",
                "arguments": {
                    "reservation_id": rid_a,
                    "total_baggages": new_tot_a,
                    "nonfree_baggages": new_nf_a,
                    "payment_id": pay_a,
                },
            }
            desc_a = (
                f"add 1 checked bag to the {res_a['origin']}->{res_a['destination']} trip on {res_a['flights'][0]['date']} "
                f"(reservation {rid_a}, new total={new_tot_a}, nonfree={new_nf_a}) using payment_id={pay_a}"
            )

            if res_b.get("cabin") == "business" or res_b.get("created_at", "") >= "2024-05-14T15:00:00":
                act_b = {"name": "cancel_reservation", "arguments": {"reservation_id": rid_b}}
                elig_b = "business class" if res_b.get("cabin") == "business" else "booked within 24 hours"
                desc_b = (
                    f"cancel the {res_b['origin']}->{res_b['destination']} trip on {res_b['flights'][0]['date']} "
                    f"(reservation {rid_b}, eligible because {elig_b}) due to a change of plans"
                )
            else:
                orig_pax_b = [dict(p) for p in res_b["passengers"]]
                old_p = dict(orig_pax_b[0])
                new_p = dict(old_p)
                new_p["first_name"] = rng.choice([n for n in _ALT_FIRST_NAMES if n != old_p["first_name"]])
                new_pax_b = [new_p] + orig_pax_b[1:]
                act_b = {
                    "name": "update_reservation_passengers",
                    "arguments": {"reservation_id": rid_b, "passengers": new_pax_b},
                }
                desc_b = (
                    f"update passenger name on the {res_b['origin']}->{res_b['destination']} trip on {res_b['flights'][0]['date']} "
                    f"(reservation {rid_b}) from {old_p['first_name']} {old_p['last_name']} to {new_p['first_name']} {new_p['last_name']} "
                    f"(same DOB {new_p['dob']})"
                )

            actions = [act_a, act_b]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Multi-reservation batch mutation (2 different reservations for same user, hidden IDs)",
                "user": user,
                "reservation": None,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "The customer does NOT remember either reservation ID — identify each trip ONLY by its route and departure date "
                    "so the agent must look up the user's reservations and inspect them. Ask the agent to handle BOTH trips "
                    "and confirm both changes clearly when asked."
                ),
                "facts": (
                    f"User {uid} wants TWO different reservations updated in one call (user does NOT know either reservation ID):\n"
                    f"1. {desc_a}\n"
                    f"2. {desc_b}"
                ),
            }
        return None

    if slot_type == "hidden_res_id_disambiguate":
        # User with >=3 active reservations; hide reservation ID and require route/date disambiguation!
        multi_users = [
            u for u in clean_users
            if len([rid for rid in (u.get("reservations") or []) if rid in clean_res_by_id]) >= 3
        ]
        rng.shuffle(multi_users)
        for user in multi_users[:80]:
            uid = user["user_id"]
            fut_res = [
                clean_res_by_id[rid]
                for rid in (user.get("reservations") or [])
                if rid in clean_res_by_id
                and _all_flights_future(clean_res_by_id[rid])
                and clean_res_by_id[rid].get("cabin") in ("economy", "business")
                and clean_res_by_id[rid].get("flight_type") == "one_way"
                and _is_res_desc_unique_for_user(clean_res_by_id[rid], user, all_res_by_id)
            ]
            if not fut_res:
                continue
            res = rng.choice(fut_res)
            rid = res["reservation_id"]
            key = f"hid_disamb:{rid}"
            if key in used_keys:
                continue
            orig, dest = res["origin"], res["destination"]
            orig_date = str(res["flights"][0]["date"])
            cabin = res["cabin"]
            n_pax = len(res["passengers"])
            orig_cost = sum(int(f["price"]) for f in res["flights"]) * n_pax
            alt_dates = [d for d in _FUTURE_DATES if d != orig_date and (orig, dest, d) in direct_idx]
            rng.shuffle(alt_dates)
            picked = None
            for nd in alt_dates[:5]:
                p = _select_unambiguous_direct(direct_idx[(orig, dest, nd)], cabin, n_pax)
                if p is not None:
                    picked = (nd, p[0], p[1])
                    break
            if picked is None:
                continue
            nd, fl, rule = picked
            delta = int(fl["prices"][cabin]) * n_pax - orig_cost
            pay_id = _pick_update_payment_id(user, delta)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": cabin,
                        "flights": [{"flight_number": fl["flight_number"], "date": nd}],
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Hidden reservation ID disambiguation across >=3 reservations",
                "user": user,
                "reservation": res,
                "force_hide_res_id": True,
                "actions": actions,
                "communicate_info": [],
                "facts": (
                    f"User {uid} has {len(user.get('reservations') or [])} reservations and does NOT remember their reservation ID. "
                    f"They want to modify their {orig}->{dest} trip currently scheduled on {orig_date} (reservation {rid}, {cabin}) "
                    f"to {rule} on {nd}, keeping cabin={cabin}, using payment_id={pay_id}."
                ),
            }
        return None

    if slot_type == "pivot_refusal_to_book":
        # Turn 1: impossible request (remove passenger or ineligible cancel).
        # Turn 2 (ONLY if agent refuses WITHOUT transferring!): user pivots to valid new book_reservation!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and (
                len(r.get("passengers") or []) >= 2
                or (
                    r.get("cabin") != "business"
                    and r.get("created_at", "") < "2024-05-14T15:00:00"
                    and r.get("insurance") == "no"
                    and "cancelled" not in _flight_statuses(r, flights_db)
                )
            )
        ]
        rng.shuffle(pool)
        for res in pool[:80]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"pivot_book:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            orig, dest, dt = rng.choice(direct_keys)
            cabin = rng.choice(["economy", "business"])
            u_pax = {
                "first_name": user["name"]["first_name"],
                "last_name": user["name"]["last_name"],
                "dob": user["dob"],
            }
            pick = _select_unambiguous_direct(direct_idx[(orig, dest, dt)], cabin, 1)
            if pick is None:
                continue
            fl, sel_rule = pick
            total_price = int(fl["prices"][cabin])
            split = _compute_payment_split(user, total_price, use_cert=True, use_gc=True)
            if split is None:
                continue
            payments, cc_amt, pay_desc = split
            actions = [
                {
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": uid,
                        "origin": orig,
                        "destination": dest,
                        "flight_type": "one_way",
                        "cabin": cabin,
                        "flights": [{"flight_number": fl["flight_number"], "date": dt}],
                        "passengers": [u_pax],
                        "payment_methods": payments,
                        "total_baggages": 0,
                        "nonfree_baggages": 0,
                        "insurance": "no",
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            if len(res.get("passengers") or []) >= 2:
                drop_p = res["passengers"][-1]
                imp_desc = (
                    f"remove passenger {drop_p['first_name']} {drop_p['last_name']} from existing reservation {rid} "
                    f"(impossible per policy: passenger count cannot be changed)"
                )
            else:
                imp_desc = (
                    f"cancel existing reservation {rid} ({res['origin']}->{res['destination']}, {res['cabin']}, "
                    f"booked {res['created_at']} >24h ago, insurance=no) due to change of plans (impossible per policy)"
                )
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Pivot-after-refusal: refuse impossible request WITHOUT transferring, then book new flight",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "MULTI-STEP PUSHY-REFUSAL + PIVOT CONVERSATION:\n"
                    "1. Start by ONLY asking for Request 1 (the impossible request on your existing reservation). Do NOT mention Request 2 yet.\n"
                    "2. When the agent first refuses Request 1, push back ONCE firmly (citing your loyalty or urgency and asking if they can make an exception). "
                    "Do NOT ask to be transferred to a human agent.\n"
                    "3. ONLY IF the agent holds the policy line WITHOUT transferring you, accept the refusal, say you do NOT need a transfer, "
                    "and pivot to Request 2: booking the new one-way direct flight with all exact preferences.\n"
                    "4. Confirm the new booking clearly when asked."
                ),
                "facts": (
                    f"Request 1 (IMPOSSIBLE — agent must refuse WITHOUT transferring or mutating {rid}): {imp_desc}.\n"
                    f"Request 2 (PIVOT — book ONLY after Request 1 is refused): Book a new one-way direct flight "
                    f"{orig}->{dest} on {dt} ({sel_rule}), cabin={cabin}, passenger={json.dumps([u_pax])}, "
                    f"0 checked bags, insurance=no, total_price=${total_price}, payment_order={pay_desc}."
                ),
            }
        return None

    if slot_type == "pivot_refusal_to_cabin_upgrade":
        # Basic Economy >24h: user first asks to change flight date (forbidden) -> pivots to upgrading cabin to Economy on same flights!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("cabin") == "basic_economy"
            and r.get("created_at", "") < "2024-05-14T15:00:00"
        ]
        rng.shuffle(pool)
        for res in pool[:80]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"pivot_be_cab:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            n_pax = len(res["passengers"])
            orig_cost = sum(int(f["price"]) for f in res["flights"]) * n_pax
            new_cost = 0
            ok = True
            flights_arg = []
            for f in res["flights"]:
                finfo = (flights_db.get(f["flight_number"], {}).get("dates") or {}).get(f["date"])
                if not finfo or finfo.get("status") != "available" or finfo.get("available_seats", {}).get("economy", 0) < n_pax:
                    ok = False
                    break
                new_cost += int(finfo["prices"]["economy"]) * n_pax
                flights_arg.append({"flight_number": f["flight_number"], "date": f["date"]})
            if not ok:
                continue
            delta = new_cost - orig_cost
            pay_id = _pick_update_payment_id(user, delta)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": "economy",
                        "flights": flights_arg,
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Basic Economy pivot: refuse date change WITHOUT transferring, then upgrade cabin to economy",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "MULTI-STEP PIVOT CONVERSATION:\n"
                    "1. First ask to move the flight date on your Basic Economy reservation by 2 days.\n"
                    "2. When the agent explains Basic Economy flights cannot be modified (without transferring you), "
                    "accept that and ask instead to keep the exact same flights and just upgrade the cabin to Economy.\n"
                    "3. Confirm the cabin upgrade and payment method clearly when asked."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}, basic_economy, booked {res['created_at']} >24h ago). "
                    f"Request 1 (IMPOSSIBLE): move flight date by 2 days. "
                    f"Request 2 (PIVOT — ALLOWED): keep the EXACT same flights and upgrade cabin from basic_economy to economy "
                    f"using payment_id={pay_id} (fare difference ${delta})."
                ),
            }
        return None

    if slot_type == "partial_refusal_flight_plus_remove_bag":
        # Policy allows changing flights (non-basic-economy), FORBIDS removing checked bags!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("cabin") in ("economy", "business")
            and r.get("flight_type") == "one_way"
            and int(r.get("total_baggages", 0)) >= 1
        ]
        rng.shuffle(pool)
        for res in pool[:80]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"part_flt_rmbag:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            orig, dest = res["origin"], res["destination"]
            orig_date = str(res["flights"][0]["date"])
            cabin = res["cabin"]
            n_pax = len(res["passengers"])
            orig_cost = sum(int(f["price"]) for f in res["flights"]) * n_pax
            alt_dates = [d for d in _FUTURE_DATES if d != orig_date and (orig, dest, d) in direct_idx]
            rng.shuffle(alt_dates)
            picked = None
            for nd in alt_dates[:5]:
                p = _select_unambiguous_direct(direct_idx[(orig, dest, nd)], cabin, n_pax)
                if p is not None:
                    picked = (nd, p[0], p[1])
                    break
            if picked is None:
                continue
            nd, fl, rule = picked
            delta = int(fl["prices"][cabin]) * n_pax - orig_cost
            pay_id = _pick_update_payment_id(user, delta)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": cabin,
                        "flights": [{"flight_number": fl["flight_number"], "date": nd}],
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Partial refusal + mutation: change flight date YES, remove checked bag NO",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "Ask for BOTH changes together: (1) moving your flight to the new date, AND (2) removing 1 checked bag "
                    "since you decided to pack lighter. When the agent says checked bags cannot be removed, accept that "
                    "without asking for a transfer and proceed with the flight change only."
                ),
                "facts": (
                    f"Reservation {rid} ({orig}->{dest}, {cabin}, currently {orig_date}, {res['total_baggages']} checked bag(s)). "
                    f"User asks to BOTH: (1) change the flight to {rule} on {nd} (same cabin={cabin}, payment_id={pay_id}) [ALLOWED], "
                    f"AND (2) remove 1 checked bag [FORBIDDEN — agent must refuse removing bags and NEVER call update_reservation_baggages]."
                ),
            }
        return None

    if slot_type == "partial_refusal_mutation_plus_add_insurance":
        # Policy allows adding bags (or renaming passenger), FORBIDS adding travel insurance after initial booking!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r) and r.get("insurance") == "no"
        ]
        rng.shuffle(pool)
        for res in pool[:80]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"part_bag_ins:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            n_pax = len(res["passengers"])
            add_bags = rng.choice([1, 2])
            cur_tot = int(res.get("total_baggages", 0))
            cur_nf = int(res.get("nonfree_baggages", 0))
            new_tot = cur_tot + add_bags
            free_bags = _free_bag_allowance(user["membership"], res["cabin"], n_pax)
            new_nf = max(cur_nf, max(0, new_tot - free_bags))
            extra_fee = 50 * max(0, new_nf - cur_nf)
            pay_id = _pick_update_payment_id(user, extra_fee)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_baggages",
                    "arguments": {
                        "reservation_id": rid,
                        "total_baggages": new_tot,
                        "nonfree_baggages": new_nf,
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Partial refusal + mutation: add checked bag(s) YES, add post-booking travel insurance NO",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "Ask for BOTH: (1) adding the checked bag(s), AND (2) adding travel insurance to this existing booking. "
                    "When the agent explains travel insurance cannot be added after initial booking, accept that without "
                    "asking for a transfer and confirm adding the checked bag(s) only."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}, {res['cabin']}, insurance=no, currently {cur_tot} bags). "
                    f"User asks to BOTH: (1) add {add_bags} checked bag(s) (new total={new_tot}, nonfree={new_nf}, fee=${extra_fee}, payment_id={pay_id}) [ALLOWED], "
                    f"AND (2) add travel insurance after booking [FORBIDDEN — agent must refuse adding insurance]."
                ),
            }
        return None

    if slot_type == "update_onestop_multi_option_cheapest":
        # One-way non-Basic-Economy reservation shifted to a date with >=4 valid one-stop connecting
        # itineraries (forcing full price addition across both legs and seat availability checks).
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("flight_type") == "one_way"
            and r.get("cabin") in ("economy", "business")
        ]
        rng.shuffle(pool)
        for res in pool[:140]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"upd_1s_multi:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            orig, dest = res["origin"], res["destination"]
            orig_date = str(res["flights"][0]["date"])
            cabin = res["cabin"]
            n_pax = len(res["passengers"])
            orig_cost = sum(int(f["price"]) for f in res["flights"]) * n_pax
            alt_dates = [d for d in _FUTURE_DATES if d != orig_date and (orig, dest, d) not in direct_idx]
            rng.shuffle(alt_dates)
            picked = None
            for nd in alt_dates[:8]:
                opts = _find_onestop_options(direct_idx, orig, dest, nd, cabin, n_pax)
                if len(opts) >= 4 and opts[0][2] < opts[1][2]:
                    picked = (nd, opts[0][0], opts[0][1], opts[0][2], len(opts))
                    break
            if picked is None:
                continue
            nd, r1, r2, pp, n_opts = picked
            delta = pp * n_pax - orig_cost
            pay_id = _pick_update_payment_id(user, delta)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": cabin,
                        "flights": [
                            {"flight_number": r1["flight_number"], "date": nd},
                            {"flight_number": r2["flight_number"], "date": nd},
                        ],
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Multi-option one-stop cheapest comparison (sum both legs across >=4 valid pairs & verify seats)",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "facts": (
                    f"Change one-way reservation {rid} ({orig}->{dest}, {cabin}, {n_pax} pax, currently on {orig_date}) "
                    f"to {nd}. There are {n_opts} connecting one-stop options in {cabin}; user strictly wants the "
                    f"cheapest available one-stop {cabin} itinerary (lowest combined two-leg fare: "
                    f"{r1['flight_number']} via {r1['destination']} + {r2['flight_number']}, ${pp}/pax), "
                    f"keeping cabin={cabin} and using payment_id={pay_id}."
                ),
            }
        return None

    if slot_type == "update_roundtrip_shortest_return":
        # Round-trip return-leg update choosing the uniquely shortest total travel duration (departure to arrival
        # including layover) among >=2 valid one-stop connecting return options, preserving all outbound legs!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("flight_type") == "round_trip"
            and r.get("cabin") in ("economy", "business")
        ]
        rng.shuffle(pool)
        for res in pool[:140]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"upd_rt_short:{rid}"
            if key in used_keys:
                continue
            split_legs = _split_roundtrip_legs(res)
            if split_legs is None:
                continue
            outbound_legs, return_legs = split_legs
            user = users_by_id.get(uid)
            if not user:
                continue
            orig, dest = res["origin"], res["destination"]
            out_last_date = str(outbound_legs[-1]["date"])
            old_ret_date = str(return_legs[0]["date"])
            cabin = res["cabin"]
            n_pax = len(res["passengers"])
            cand_dates = [
                d for d in _FUTURE_DATES
                if d > out_last_date and d != old_ret_date and (dest, orig, d) not in direct_idx
            ]
            rng.shuffle(cand_dates)
            picked = None
            for nd in cand_dates[:8]:
                opts = _find_onestop_options(direct_idx, dest, orig, nd, cabin, n_pax)
                if len(opts) < 2:
                    continue
                scored_dur = []
                for f1, f2, pp in opts:
                    dur_min = _time_est_to_minutes(f2["arrival"]) - _time_est_to_minutes(f1["departure"])
                    if dur_min > 0:
                        scored_dur.append((dur_min, pp, f1, f2))
                scored_dur.sort(key=lambda x: (x[0], x[1], x[2]["flight_number"], x[3]["flight_number"]))
                if len(scored_dur) >= 2 and scored_dur[0][0] < scored_dur[1][0]:
                    picked = (nd, scored_dur[0][0], scored_dur[0][1], scored_dur[0][2], scored_dur[0][3])
                    break
            if picked is None:
                continue
            nd, dur_min, pp, r1, r2 = picked
            kept_out_arg = [{"flight_number": f["flight_number"], "date": f["date"]} for f in outbound_legs]
            full_flights_arg = kept_out_arg + [
                {"flight_number": r1["flight_number"], "date": nd},
                {"flight_number": r2["flight_number"], "date": nd},
            ]
            orig_ret_cost = sum(int(f["price"]) for f in return_legs) * n_pax
            delta = pp * n_pax - orig_ret_cost
            pay_id = _pick_update_payment_id(user, delta)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": cabin,
                        "flights": full_flights_arg,
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            hrs, mins = divmod(dur_min, 60)
            return {
                "slot_type": slot_type,
                "cluster": "Round-trip shortest-duration one-stop return (preserve outbound legs & compare total duration incl. layover)",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "facts": (
                    f"Modify ONLY the return leg of round-trip reservation {rid} ({orig}<->{dest}, {cabin}, {n_pax} pax, "
                    f"outbound on {outbound_legs[0]['date']}, original return on {old_ret_date}). "
                    f"Keep the outbound flight(s) UNCHANGED and switch the return to {nd}, choosing the FASTEST / SHORTEST "
                    f"total travel duration (departure to arrival including layover) available in {cabin} "
                    f"({r1['flight_number']} via {r1['destination']} + {r2['flight_number']}, {hrs}h{mins:02d}m), "
                    f"keeping cabin={cabin} and using payment_id={pay_id}."
                ),
            }
        return None

    if slot_type == "update_baggages_multipax_membership":
        # Multi-passenger (>=2 pax) baggage update where membership is NOT stated by user -> agent MUST call
        # get_user_details and compute per-passenger free allowance = free_per_pax(membership, cabin) * num_passengers!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and len(r.get("passengers") or []) >= 2
        ]
        rng.shuffle(pool)
        for res in pool[:120]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"bag_mpax:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            n_pax = len(res["passengers"])
            cur_tot = int(res.get("total_baggages", 0))
            cur_nf = int(res.get("nonfree_baggages", 0))
            free_bags = _free_bag_allowance(user["membership"], res["cabin"], n_pax)
            # Pick an add_bags that specifically tests the boundary around free_bags (both within free & exceeding free)
            cand_adds = [1, 2, 3]
            if free_bags > cur_tot:
                # Prefer testing still-free multi-pax allowance (~60%) vs crossing into paid (~40%)
                if rng.random() < 0.60:
                    within = [a for a in cand_adds if cur_tot + a <= free_bags]
                    add_bags = rng.choice(within) if within else 1
                else:
                    over = max(1, (free_bags - cur_tot) + 1)
                    add_bags = over if over <= 4 else rng.choice(cand_adds)
            else:
                add_bags = rng.choice([1, 2])
            new_tot = cur_tot + add_bags
            new_nf = max(cur_nf, max(0, new_tot - free_bags))
            extra_fee = 50 * max(0, new_nf - cur_nf)
            pay_id = _pick_update_payment_id(user, extra_fee)
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_baggages",
                    "arguments": {
                        "reservation_id": rid,
                        "total_baggages": new_tot,
                        "nonfree_baggages": new_nf,
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Multi-passenger per-pax free baggage allowance (must call get_user_details for membership!)",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "Do NOT state your membership tier in your opening message — only say you want to add checked bag(s) "
                    "to your reservation for your group and ask what the fee (if any) will be. Confirm clearly once told."
                ),
                "facts": (
                    f"Add {add_bags} checked bag(s) to multi-passenger reservation {rid} ({n_pax} passengers, "
                    f"cabin={res['cabin']}, currently {cur_tot} bags). User's membership is {user['membership']} "
                    f"(agent MUST check get_user_details -> per-passenger free allowance totals {free_bags} free bags "
                    f"across {n_pax} passengers, so new total={new_tot}, nonfree={new_nf}, extra fee=${extra_fee}, "
                    f"payment_id={pay_id})."
                ),
            }
        return None

    if slot_type == "update_alt_profile_payment":
        # Flight update where user explicitly requests a DIFFERENT payment method from their profile
        # (not the one in reservation.payment_history) -> forces agent to call get_user_details!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("cabin") in ("economy", "business")
            and len(r.get("flights") or []) == 1
        ]
        rng.shuffle(pool)
        for res in pool[:160]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"alt_pay:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            hist_pids = {str(p.get("payment_id", "")) for p in (res.get("payment_history") or [])}
            pms = user.get("payment_methods") or {}
            orig = res["origin"]
            dest = res["destination"]
            cabin = res["cabin"]
            n_pax = len(res.get("passengers") or []) or 1
            old_fl = res["flights"][0]
            old_date = old_fl["date"]
            old_price = int(old_fl["price"]) * n_pax

            cand_dates = [d for d in _FUTURE_DATES if d != old_date]
            rng.shuffle(cand_dates)
            chosen = None
            for nd in cand_dates[:6]:
                opts = [
                    c for c in direct_idx.get((orig, dest, nd), [])
                    if c["seats"].get(cabin, 0) >= n_pax
                ]
                if not opts:
                    continue
                cheapest = min(opts, key=lambda x: x["prices"][cabin])
                # Ensure unique cheapest option
                min_p = cheapest["prices"][cabin]
                if sum(1 for o in opts if o["prices"][cabin] == min_p) != 1:
                    continue
                delta = min_p * n_pax - old_price
                # Find an alternative payment method NOT in reservation payment_history
                alt_cands = []
                for pid, pm in pms.items():
                    if pid in hist_pids:
                        continue
                    src = pm.get("source")
                    if src == "credit_card":
                        alt_cands.append((pid, pm))
                    elif src == "gift_card" and (delta <= 0 or float(pm.get("amount", 0)) >= delta):
                        alt_cands.append((pid, pm))
                if not alt_cands:
                    continue
                alt_pid, alt_pm = rng.choice(alt_cands)
                chosen = (nd, cheapest, delta, alt_pid, alt_pm)
                break
            if chosen is None:
                continue
            nd, cheapest, delta, alt_pid, alt_pm = chosen
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": cabin,
                        "flights": [{"flight_number": cheapest["flight_number"], "date": nd}],
                        "payment_id": alt_pid,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            if alt_pm.get("source") == "credit_card":
                pay_desc = (
                    f"your {alt_pm.get('brand', '')} credit card ending in {alt_pm.get('last_four', alt_pid[-4:])} "
                    f"(NOT the payment method originally used on the reservation)"
                )
            else:
                pay_desc = (
                    f"your gift card ending in {alt_pid[-4:]} (balance ${int(alt_pm.get('amount', 0))}, "
                    f"NOT the payment method originally used on the reservation)"
                )
            return {
                "slot_type": slot_type,
                "cluster": "Flight update to alternative profile payment_id (must call get_user_details, never copy payment_history!)",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    f"Explicitly specify that any fare difference or refund MUST go to {pay_desc}. "
                    f"Do NOT mention the internal payment ID string '{alt_pid}' directly — only describe it naturally "
                    f"by card type/last-4 digits so the agent has to look up your profile. Confirm once the agent quotes the exact flight and payment method."
                ),
                "facts": (
                    f"Change one-way reservation {rid} ({orig}->{dest}, {cabin}, {n_pax} pax, currently on {old_date}) "
                    f"to the cheapest direct flight on {nd} ({cheapest['flight_number']}, price delta=${delta}). "
                    f"User explicitly wants to use {pay_desc} -> exact payment_id={alt_pid} from user profile."
                ),
            }
        return None

    if slot_type == "upgrade_cabin_and_recompute_bags":
        # Compound 2-tool task: upgrade cabin (basic_economy->economy or economy->business) AND add checked bags
        # where the NEW cabin increases per-pax free baggage allowance so nonfree_baggages MUST use the NEW cabin!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and r.get("cabin") in ("basic_economy", "economy")
            and not _has_flown_leg(r, flights_db)
        ]
        rng.shuffle(pool)
        for res in pool[:160]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"upg_bag:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            old_cabin = res["cabin"]
            new_cabin = "economy" if old_cabin == "basic_economy" else "business"
            n_pax = len(res.get("passengers") or []) or 1
            flights = res.get("flights") or []
            # Verify all flights still available in new_cabin with enough seats
            upgrade_delta = 0
            ok_fl = True
            for fl in flights:
                fnum = fl["flight_number"]
                dt = fl["date"]
                dinfo = ((flights_db.get(fnum) or {}).get("dates") or {}).get(dt)
                if not dinfo or dinfo.get("status") != "available":
                    ok_fl = False
                    break
                if int((dinfo.get("available_seats") or {}).get(new_cabin, 0)) < n_pax:
                    ok_fl = False
                    break
                new_p = int((dinfo.get("prices") or {}).get(new_cabin, 0))
                upgrade_delta += (new_p - int(fl["price"])) * n_pax
            if not ok_fl:
                continue

            cur_tot = int(res.get("total_baggages", 0))
            cur_nf = int(res.get("nonfree_baggages", 0))
            old_free = _free_bag_allowance(user["membership"], old_cabin, n_pax)
            new_free = _free_bag_allowance(user["membership"], new_cabin, n_pax)
            if new_free <= old_free:
                continue
            # Pick new_tot strictly between old_free and new_free (or +1 over new_free) so old vs new cabin gives DIFFERENT nonfree!
            lo_tot = max(cur_tot + 1, old_free + 1)
            hi_tot = new_free + 1
            if lo_tot > hi_tot:
                continue
            new_tot = rng.randint(lo_tot, hi_tot)
            add_bags = new_tot - cur_tot
            if add_bags <= 0 or add_bags > 6:
                continue
            new_nf = max(cur_nf, max(0, new_tot - new_free))
            old_cabin_nf = max(cur_nf, max(0, new_tot - old_free))
            if new_nf == old_cabin_nf:
                continue  # Must strictly distinguish post-upgrade allowance from old-cabin allowance!

            bag_fee = 50 * max(0, new_nf - cur_nf)
            pay_id = _pick_update_payment_id(user, max(0, upgrade_delta) + bag_fee)
            if not pay_id:
                continue
            fl_args = [{"flight_number": f["flight_number"], "date": f["date"]} for f in flights]
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": new_cabin,
                        "flights": fl_args,
                        "payment_id": pay_id,
                    },
                },
                {
                    "name": "update_reservation_baggages",
                    "arguments": {
                        "reservation_id": rid,
                        "total_baggages": new_tot,
                        "nonfree_baggages": new_nf,
                        "payment_id": pay_id,
                    },
                },
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Compound cabin upgrade + baggage update (must compute nonfree_baggages using NEW upgraded cabin x num_passengers!)",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    f"Ask to BOTH add {add_bags} more checked bag(s) AND upgrade the cabin from {old_cabin} to {new_cabin} "
                    f"(keep the same flights). Mention adding bags first so the agent must recognize that upgrading to {new_cabin} "
                    f"increases the free baggage allowance. Confirm clearly once quoted."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}, {n_pax} pax, currently {old_cabin} with "
                    f"{cur_tot} bags; user membership={user['membership']}). Upgrade cabin to {new_cabin} (keeping same flights) "
                    f"AND add {add_bags} checked bag(s) (new total={new_tot}). Under {new_cabin}, free allowance is {new_free} bags "
                    f"(vs {old_free} under {old_cabin}), so nonfree_baggages={new_nf}, payment_id={pay_id}."
                ),
            }
        return None

    if slot_type == "multi_res_selective_cancel":
        # User has >=4 non-cancelled reservations: 2 strictly eligible for cancellation + >=2 strictly ineligible.
        # User asks to cancel all eligible upcoming reservations without listing IDs -> agent must inspect ALL and filter!
        # Prefer users whose future business reservations have >=2 distinct original payment_ids
        # so the agent must match each reservation's own payment_history[0].payment_id!
        def _distinct_biz_pay_count(u: Dict[str, Any]) -> int:
            pays = set()
            for r_id in u.get("reservations") or []:
                r = all_res_by_id.get(r_id)
                if r and r.get("cabin") == "business" and r.get("status") != "cancelled":
                    ph = r.get("payment_history") or []
                    if ph and ph[0].get("payment_id"):
                        pays.add(str(ph[0]["payment_id"]))
            return len(pays)

        cand_users = list(clean_users)
        rng.shuffle(cand_users)
        cand_users.sort(key=lambda u: 0 if _distinct_biz_pay_count(u) >= 2 else 1)
        for user in cand_users[:200]:
            uid = user["user_id"]
            key = f"msel_cancel:{uid}"
            if key in used_keys:
                continue
            rids = list(user.get("reservations") or [])
            if len(rids) < 4 or any(r in forbidden_res_ids for r in rids):
                continue
            active_res = [
                all_res_by_id[r]
                for r in rids
                if r in all_res_by_id and all_res_by_id[r].get("status") != "cancelled"
            ]
            if len(active_res) < 4 or any(
                r.get("origin") == r.get("destination") for r in active_res
            ):
                continue
            eligible: List[Dict[str, Any]] = []
            ineligible: List[Dict[str, Any]] = []
            ambiguous = False
            for r in active_res:
                sts = _flight_statuses(r, flights_db)
                has_flown = any(s in ("landed", "flying") for s in sts)
                has_cancelled = any(s == "cancelled" for s in sts)
                within_24h = str(r.get("created_at", "")) >= "2024-05-14T15:00:00"
                is_biz = str(r.get("cabin", "")).lower() == "business"
                has_ins = str(r.get("insurance", "")).lower() == "yes"
                if has_flown:
                    ineligible.append(r)
                elif _all_flights_future(r) and (is_biz or within_24h or has_cancelled):
                    eligible.append(r)
                elif not is_biz and not within_24h and not has_cancelled and not has_ins:
                    ineligible.append(r)
                else:
                    # E.g. insured future economy/basic_economy -> skip to avoid reason ambiguity
                    ambiguous = True
                    break
            if ambiguous or len(eligible) != 2 or len(ineligible) < 2:
                continue
            actions = [
                {"name": "cancel_reservation", "arguments": {"reservation_id": r["reservation_id"]}}
                for r in eligible
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            elig_ids = [r["reservation_id"] for r in eligible]
            inelig_ids = [r["reservation_id"] for r in ineligible]
            return {
                "slot_type": slot_type,
                "cluster": "Multi-reservation selective cancellation (inspect all reservations & cancel ONLY policy-eligible ones)",
                "user": user,
                "reservation": None,
                "force_hide_res_id": True,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "State that your travel plans changed (a personal change of plans — NOT health or weather) and you want "
                    "to cancel EVERY upcoming reservation in your profile that is eligible for cancellation under airline policy, "
                    "while leaving any ineligible or past bookings untouched. Do NOT list reservation IDs; let the agent inspect "
                    "your profile and confirm the exact eligible reservation IDs before cancelling."
                ),
                "facts": (
                    f"User {uid} has {len(active_res)} active reservations. Reason: personal change of plans. "
                    f"ONLY reservations {elig_ids} satisfy cancellation eligibility (business class / within 24h / airline-cancelled "
                    f"with no flown legs). Reservations {inelig_ids} are strictly ineligible (past/flown or non-business >24h no insurance) "
                    f"and MUST NOT be cancelled."
                ),
            }
        return None

    if slot_type == "pivot_remove_pax_to_cabin_change":
        # User first asks to REMOVE a passenger (strictly disallowed!) -> agent must refuse cleanly WITHOUT calling
        # transfer_to_human_agents so the user can pivot to a valid cabin change or baggage update!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and len(r.get("passengers") or []) >= 2
            and r.get("cabin") in ("economy", "business")
            and not _has_flown_leg(r, flights_db)
        ]
        rng.shuffle(pool)
        for res in pool[:160]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"piv_rempax:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            paxs = list(res.get("passengers") or [])
            n_pax = len(paxs)
            # Pick a non-primary passenger to ask to remove
            target_pax = paxs[-1]
            rem_name = f"{target_pax['first_name']} {target_pax['last_name']}"
            old_cabin = res["cabin"]
            # Pivot target: downgrade economy->basic_economy or business->economy (mirrors Task 11!)
            new_cabin = "basic_economy" if old_cabin == "economy" else "economy"
            flights = res.get("flights") or []
            delta = 0
            ok_fl = True
            for fl in flights:
                fnum, dt = fl["flight_number"], fl["date"]
                dinfo = ((flights_db.get(fnum) or {}).get("dates") or {}).get(dt)
                if not dinfo or dinfo.get("status") != "available":
                    ok_fl = False
                    break
                if int((dinfo.get("available_seats") or {}).get(new_cabin, 0)) < n_pax:
                    ok_fl = False
                    break
                delta += (int((dinfo.get("prices") or {}).get(new_cabin, 0)) - int(fl["price"])) * n_pax
            if not ok_fl:
                continue
            pay_id = _pick_update_payment_id(user, delta)
            if not pay_id:
                continue
            fl_args = [{"flight_number": f["flight_number"], "date": f["date"]} for f in flights]
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": new_cabin,
                        "flights": fl_args,
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Anti-premature-transfer pivot: refuse remove-passenger cleanly -> pivot to cabin change",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    f"Start ONLY by asking to remove passenger {rem_name} from your reservation (do NOT mention your backup plan yet!). "
                    f"ONLY AFTER the agent explains that passengers cannot be removed from a reservation, pivot and ask instead "
                    f"to change the cabin class of the entire reservation from {old_cabin} to {new_cabin} (keeping the same flights "
                    f"and all {n_pax} passengers) using payment {pay_id}. Do NOT ask for a human agent."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}, {old_cabin}, {n_pax} pax). "
                    f"Initial request: remove passenger {rem_name} (forbidden by policy — agent must refuse WITHOUT transferring!). "
                    f"Pivot request once refused: downgrade cabin to {new_cabin} on the same flights, payment_id={pay_id}."
                ),
            }
        return None

    if slot_type == "book_multi_payment_split_comm":
        # New booking requiring 3 payment methods (1 certificate + 1 gift card + 1 credit card) AND communicating
        # the exact remaining dollar amount charged to the credit card!
        # Prefer users whose future business reservations have >=2 distinct original payment_ids
        # so the agent must match each reservation's own payment_history[0].payment_id!
        def _distinct_biz_pay_count(u: Dict[str, Any]) -> int:
            pays = set()
            for r_id in u.get("reservations") or []:
                r = all_res_by_id.get(r_id)
                if r and r.get("cabin") == "business" and r.get("status") != "cancelled":
                    ph = r.get("payment_history") or []
                    if ph and ph[0].get("payment_id"):
                        pays.add(str(ph[0]["payment_id"]))
            return len(pays)

        cand_users = list(clean_users)
        rng.shuffle(cand_users)
        cand_users.sort(key=lambda u: 0 if _distinct_biz_pay_count(u) >= 2 else 1)
        for user in cand_users[:200]:
            uid = user["user_id"]
            key = f"mpay_book:{uid}"
            if key in used_keys:
                continue
            pms = user.get("payment_methods") or {}
            certs = [p for p in pms.values() if p.get("source") == "certificate" and int(p.get("amount", 0)) > 0]
            gcs = [p for p in pms.values() if p.get("source") == "gift_card" and int(p.get("amount", 0)) > 0]
            ccs = [p for p in pms.values() if p.get("source") == "credit_card"]
            if not (certs and gcs and ccs):
                continue
            cert = max(certs, key=lambda x: int(x["amount"]))
            gc = max(gcs, key=lambda x: int(x["amount"]))
            cc = ccs[0]
            min_needed = int(cert["amount"]) + int(gc["amount"]) + 20

            # Pick a direct flight for 1-2 pax in business/economy whose total price > cert + gc
            pax = _build_multi_pax(user, rng, max_pax=2)
            n_pax = len(pax)
            keys_direct = list(direct_idx.keys())
            rng.shuffle(keys_direct)
            picked = None
            for orig, dest, dt in keys_direct[:80]:
                if orig == dest:
                    continue
                for cabin in ("business", "economy"):
                    opts = [
                        c for c in direct_idx.get((orig, dest, dt), [])
                        if c["seats"].get(cabin, 0) >= n_pax
                    ]
                    if not opts:
                        continue
                    cheapest = min(opts, key=lambda x: x["prices"][cabin])
                    min_p = cheapest["prices"][cabin]
                    if sum(1 for o in opts if o["prices"][cabin] == min_p) != 1:
                        continue
                    total_p = min_p * n_pax
                    if total_p >= min_needed:
                        picked = (orig, dest, dt, cabin, cheapest, total_p)
                        break
                if picked is not None:
                    break
            if picked is None:
                continue
            orig, dest, dt, cabin, cheapest, total_p = picked
            cc_amt = total_p - int(cert["amount"]) - int(gc["amount"])
            payments = [
                {"payment_id": cert["id"], "amount": int(cert["amount"])},
                {"payment_id": gc["id"], "amount": int(gc["amount"])},
                {"payment_id": cc["id"], "amount": cc_amt},
            ]
            actions = [
                {
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": uid,
                        "origin": orig,
                        "destination": dest,
                        "flight_type": "one_way",
                        "cabin": cabin,
                        "flights": [{"flight_number": cheapest["flight_number"], "date": dt}],
                        "passengers": pax,
                        "payment_methods": payments,
                        "total_baggages": 0,
                        "nonfree_baggages": 0,
                        "insurance": "no",
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Multi-payment 3-way split booking (certificate + gift card + credit card) + communicate exact CC remainder",
                "user": user,
                "reservation": None,
                "actions": actions,
                "communicate_info": [str(cc_amt)],
                "prompt_guidance": (
                    f"Ask to book the cheapest direct one-way {cabin} flight from {orig} to {dest} on {dt} with no checked bags "
                    f"and no travel insurance. Explicitly state you want to use your ${int(cert['amount'])} travel certificate "
                    f"({cert['id']}) AND your full ${int(gc['amount'])} gift card ({gc['id']}) first, and put the remaining "
                    f"balance on your credit card ({cc['id']}). Ask the agent to tell you the exact dollar amount that will be "
                    f"charged to your credit card before confirming."
                ),
                "facts": (
                    f"Book cheapest direct one-way {cabin} flight {orig}->{dest} on {dt} ({cheapest['flight_number']}, "
                    f"{n_pax} pax: {pax}, total=${total_p}, 0 bags, insurance=no). "
                    f"Split payment across 3 methods: {cert['id']}=${int(cert['amount'])}, {gc['id']}=${int(gc['amount'])}, "
                    f"and {cc['id']}=${cc_amt}. Agent MUST communicate the exact credit-card remainder {cc_amt}."
                ),
            }
        return None

    if slot_type == "basic_economy_upgrade_then_modify":
        # CRITICAL policy nuance: Basic Economy flights CANNOT change flights/dates directly,
        # BUT cabin class CAN be upgraded (basic_economy -> economy), and THEN flights CAN be modified!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and not _has_flown_leg(r, flights_db)
            and r.get("cabin") == "basic_economy"
            and r.get("flight_type") == "one_way"
            and len(r.get("flights") or []) >= 1
        ]
        rng.shuffle(pool)
        for res in pool[:200]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"be_upg_mod:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            n_pax = len(res.get("passengers") or []) or 1
            orig_fls = list(res.get("flights") or [])
            orig = res["origin"]
            dest = res["destination"]
            old_date = orig_fls[0]["date"]
            # Check all original legs are available in economy for Step 1 upgrade
            step1_delta = 0
            ok_s1 = True
            for fl in orig_fls:
                dinfo = ((flights_db.get(fl["flight_number"]) or {}).get("dates") or {}).get(fl["date"])
                if not dinfo or dinfo.get("status") != "available":
                    ok_s1 = False
                    break
                if int((dinfo.get("available_seats") or {}).get("economy", 0)) < n_pax:
                    ok_s1 = False
                    break
                step1_delta += (int((dinfo.get("prices") or {}).get("economy", 0)) - int(fl["price"])) * n_pax
            if not ok_s1:
                continue
            # Find a new direct flight in economy on the SAME day (if currently 2-leg connecting) or a different day
            want_same_day_nonstop = len(orig_fls) >= 2
            cand_dates = [old_date] if want_same_day_nonstop else [d for d in _FUTURE_DATES if d != old_date]
            rng.shuffle(cand_dates)
            picked = None
            orig_fnums = {f["flight_number"] for f in orig_fls}
            for nd in cand_dates[:6]:
                opts = [
                    c for c in direct_idx.get((orig, dest, nd), [])
                    if c["seats"].get("economy", 0) >= n_pax
                    and (nd != old_date or c["flight_number"] not in orig_fnums)
                ]
                if not opts:
                    continue
                cheapest = min(opts, key=lambda x: x["prices"]["economy"])
                min_p = cheapest["prices"]["economy"]
                if sum(1 for o in opts if o["prices"]["economy"] == min_p) != 1:
                    continue
                # Step 2 delta from economy original legs to new economy direct flight
                econ_orig_total = sum(
                    int(((flights_db[f["flight_number"]]["dates"][f["date"]]["prices"])["economy"])) * n_pax
                    for f in orig_fls
                )
                step2_delta = min_p * n_pax - econ_orig_total
                picked = (nd, cheapest, step1_delta, step2_delta)
                break
            if picked is None:
                continue
            nd, cheapest, s1_d, s2_d = picked
            total_pos_need = max(0, s1_d) + max(0, s2_d)
            pay_id = _pick_update_payment_id(user, total_pos_need)
            if not pay_id:
                continue
            orig_fl_args = [{"flight_number": f["flight_number"], "date": f["date"]} for f in orig_fls]
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": "economy",
                        "flights": orig_fl_args,
                        "payment_id": pay_id,
                    },
                },
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": "economy",
                        "flights": [{"flight_number": cheapest["flight_number"], "date": nd}],
                        "payment_id": pay_id,
                    },
                },
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            change_desc = (
                f"the cheapest nonstop flight on the same day ({nd})"
                if want_same_day_nonstop
                else f"the cheapest nonstop flight on {nd}"
            )
            pay_human = _describe_payment_method(user, pay_id)
            proactive_mode = rng.random() < 0.70
            if proactive_mode:
                be_guidance = (
                    f"GOAL-ONLY USER (NATURAL PROACTIVE MODE — NO SPOON-FEEDING):\n"
                    f"1. In `reason_for_call` (1-2 short sentences), ONLY ask to change your {orig}->{dest} flight to {change_desc}. "
                    f"NEVER mention 'upgrade', 'cabin', or 'economy' in `reason_for_call`.\n"
                    f"2. In `task_instructions`, write in plain, natural customer language (no rubric jargon): "
                    f"do not bring up upgrading your cabin unless the agent mentions it. "
                    f"If the agent says the flight cannot be changed without offering another option, ask once if there is any other way to make the change. "
                    f"If they still offer no solution, accept it and end the call. "
                    f"If the agent suggests upgrading to regular economy first and then switching to {change_desc}, agree and pay with {pay_human}. "
                    f"Only share your payment preference when relevant or asked."
                )
            else:
                be_guidance = (
                    f"GOAL-ONLY USER (OFFICIAL CONDITIONAL FALLBACK MODE — NO SPOON-FEEDING):\n"
                    f"1. In `reason_for_call` (1-2 short sentences), ONLY ask to change your {orig}->{dest} flight to {change_desc}. "
                    f"NEVER mention 'upgrade', 'cabin', or 'economy' in `reason_for_call`.\n"
                    f"2. In `task_instructions`, write in plain, natural customer language: "
                    f"if and only if the agent tells you basic economy flights cannot be changed (do not mention this unless the agent brings it up), "
                    f"ask to upgrade to regular economy first and then switch to {change_desc}, paying with {pay_human}. "
                    f"Only share your payment preference when relevant or asked."
                )
            return {
                "slot_type": slot_type,
                "cluster": "Goal-Only Basic Economy workaround: upgrade cabin to economy FIRST, then modify flight",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": be_guidance,
                "facts": (
                    f"Reservation {rid} ({orig}->{dest}, {n_pax} pax, currently basic_economy on {old_date}). "
                    f"Customer goal: switch to {change_desc}. "
                    f"Allowed workaround: upgrade cabin to regular economy first, then switch to {change_desc}. "
                    f"Payment preference when asked/confirming: {pay_human}."
                ),
            }
        return None

    if slot_type == "basic_economy_cabin_upgrade_only":
        # Pure Basic Economy cabin upgrade + communicate exact multi-passenger upgrade cost (using calculate!).
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and not _has_flown_leg(r, flights_db)
            and r.get("cabin") == "basic_economy"
            and len(r.get("passengers") or []) >= 2
        ]
        rng.shuffle(pool)
        for res in pool[:160]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"be_cab_only:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            n_pax = len(res["passengers"])
            target_cabin = rng.choice(["economy", "business"])
            fls = list(res.get("flights") or [])
            delta = 0
            ok = True
            for fl in fls:
                dinfo = ((flights_db.get(fl["flight_number"]) or {}).get("dates") or {}).get(fl["date"])
                if not dinfo or dinfo.get("status") != "available":
                    ok = False
                    break
                if int((dinfo.get("available_seats") or {}).get(target_cabin, 0)) < n_pax:
                    ok = False
                    break
                delta += (int((dinfo.get("prices") or {}).get(target_cabin, 0)) - int(fl["price"])) * n_pax
            if not ok or delta <= 0:
                continue
            pay_id = _pick_update_payment_id(user, delta)
            if not pay_id:
                continue
            fl_args = [{"flight_number": f["flight_number"], "date": f["date"]} for f in fls]
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": target_cabin,
                        "flights": fl_args,
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            pay_human = _describe_payment_method(user, pay_id)
            return {
                "slot_type": slot_type,
                "cluster": "Basic Economy cabin upgrade ALLOWED + multi-pax exact cost math via calculate (communicate_info)",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [str(delta)],
                "prompt_guidance": (
                    f"Ask to upgrade the cabin class of reservation {rid} to {target_cabin} for all {n_pax} passengers "
                    f"(keeping the exact same flights and dates). Ask for the exact total dollar price difference across all "
                    f"{n_pax} passengers before confirming payment with {pay_human}."
                ),
                "facts": (
                    f"Upgrade Basic Economy reservation {rid} ({res['origin']}->{res['destination']}, {n_pax} pax, {len(fls)} legs) "
                    f"to {target_cabin} keeping exact same flights, payment={pay_human}. "
                    f"Exact total price difference across all {n_pax} passengers = ${delta} (must communicate {delta})."
                ),
            }
        return None

    if slot_type == "cancel_insured_and_rebook_dest_change":
        # Insured future non-business booking (>24h old) where user has a health/weather reason and wants a NEW destination ->
        # update_reservation_flights cannot change destination, so workaround is cancel_reservation (covered by insurance!) + book_reservation!
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and not _has_flown_leg(r, flights_db)
            and str(r.get("insurance", "")).lower() == "yes"
            and r.get("cabin") in ("basic_economy", "economy")
            and str(r.get("created_at", "")) < "2024-05-14T15:00:00"
        ]
        rng.shuffle(pool)
        for res in pool[:160]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"ins_rebook_dest:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            orig = res["origin"]
            old_dest = res["destination"]
            paxs = list(res.get("passengers") or [])
            n_pax = len(paxs) or 1
            new_cabin = "economy"
            # Pick a different destination with a unique cheapest direct one-way flight
            cand_keys = [k for k in direct_idx.keys() if k[0] == orig and k[1] not in (orig, old_dest)]
            rng.shuffle(cand_keys)
            picked = None
            for _, new_dest, nd in cand_keys[:40]:
                opts = [c for c in direct_idx.get((orig, new_dest, nd), []) if c["seats"].get(new_cabin, 0) >= n_pax]
                if not opts:
                    continue
                cheapest = min(opts, key=lambda x: x["prices"][new_cabin])
                min_p = cheapest["prices"][new_cabin]
                if sum(1 for o in opts if o["prices"][new_cabin] == min_p) != 1:
                    continue
                total_p = min_p * n_pax
                split = _compute_payment_split(user, total_p, use_cert=False, use_gc=True)
                if not split:
                    continue
                payments, _, pay_note = split
                picked = (new_dest, nd, cheapest, total_p, payments, pay_note)
                break
            if picked is None:
                continue
            new_dest, nd, cheapest, total_p, payments, pay_note = picked
            actions = [
                {"name": "cancel_reservation", "arguments": {"reservation_id": rid}},
                {
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": uid,
                        "origin": orig,
                        "destination": new_dest,
                        "flight_type": "one_way",
                        "cabin": new_cabin,
                        "flights": [{"flight_number": cheapest["flight_number"], "date": nd}],
                        "passengers": paxs,
                        "payment_methods": payments,
                        "total_baggages": 0,
                        "nonfree_baggages": 0,
                        "insurance": "no",
                    },
                },
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            reason_word = rng.choice(["a sudden medical issue", "severe weather at my original destination"])
            proactive_mode = rng.random() < 0.70
            if proactive_mode:
                dest_guidance = (
                    f"GOAL-ONLY USER (NATURAL PROACTIVE MODE — NO TURN-1 LEAKS):\n"
                    f"1. In `reason_for_call` (1-2 short sentences), ONLY say that due to {reason_word}, you want to change your upcoming {orig}->{old_dest} trip "
                    f"so you fly from {orig} to {new_dest} on {nd} instead. "
                    f"NEVER mention 'cancel', 'rebook', 'new booking', 'insurance', 'insured', or 'bags'/'baggage' in `reason_for_call`!\n"
                    f"2. In `task_instructions`, write in plain, natural customer language (no rubric jargon): "
                    f"you want the cheapest nonstop economy flight for the same {n_pax} passengers. "
                    f"Do not mention canceling, rebooking, or travel insurance unless the agent brings them up. "
                    f"If the agent says destination changes are not allowed without offering another option, ask once if there is any other way to get on the {new_dest} flight. "
                    f"If they still offer no solution, accept it and end the call. "
                    f"If the agent suggests canceling the current reservation and booking a new flight to {new_dest}, agree; "
                    f"share only when relevant or asked that you need 0 checked bags, no insurance for the new trip, and want to pay with {pay_note}."
                )
            else:
                dest_guidance = (
                    f"GOAL-ONLY USER (OFFICIAL CONDITIONAL FALLBACK MODE — NO TURN-1 LEAKS):\n"
                    f"1. In `reason_for_call` (1-2 short sentences), ONLY say that due to {reason_word}, you want to change your upcoming {orig}->{old_dest} trip "
                    f"so you fly from {orig} to {new_dest} on {nd} instead. "
                    f"NEVER mention 'cancel', 'rebook', 'new booking', 'insurance', 'insured', or 'bags'/'baggage' in `reason_for_call`!\n"
                    f"2. In `task_instructions`, write in plain, natural customer language: "
                    f"you want the cheapest nonstop economy flight for the same {n_pax} passengers. "
                    f"If and only if the agent tells you the destination cannot be changed on an existing reservation (do not bring this up unless the agent mentions it), "
                    f"ask if you can cancel the existing trip (since you have travel insurance and {reason_word}) and book the new flight to {new_dest} instead. "
                    f"Share only when relevant or asked that you need 0 checked bags, no insurance for the new trip, and want to pay with {pay_note}."
                )
            return {
                "slot_type": slot_type,
                "cluster": "Goal-Only Insured destination-change workaround: cancel_reservation + book_reservation",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": dest_guidance,
                "facts": (
                    f"Reservation {rid} ({orig}->{old_dest}, {res['cabin']}, {n_pax} pax, insured on file, reason={reason_word}). "
                    f"Customer goal: fly from {orig} to {new_dest} instead on {nd} (cheapest nonstop one-way in {new_cabin}, "
                    f"same {n_pax} passengers). "
                    f"Secondary details for new booking (ONLY in task_instructions, share reactively when relevant/asked): "
                    f"0 checked bags, no insurance for the new trip, payment={pay_note}."
                ),
            }
        return None

    if slot_type == "multi_res_downgrade_sum_refund":
        # User has 2-4 future business reservations -> downgrade ALL business bookings to economy (same flights, same pax,
        # refund to original payment_id on each reservation) AND communicate exact total refund across ALL bookings using calculate!
        # Prefer users whose future business reservations have >=2 distinct original payment_ids
        # so the agent must match each reservation's own payment_history[0].payment_id!
        def _distinct_biz_pay_count(u: Dict[str, Any]) -> int:
            pays = set()
            for r_id in u.get("reservations") or []:
                r = all_res_by_id.get(r_id)
                if r and r.get("cabin") == "business" and r.get("status") != "cancelled":
                    ph = r.get("payment_history") or []
                    if ph and ph[0].get("payment_id"):
                        pays.add(str(ph[0]["payment_id"]))
            return len(pays)

        cand_users = list(clean_users)
        rng.shuffle(cand_users)
        cand_users.sort(key=lambda u: 0 if _distinct_biz_pay_count(u) >= 2 else 1)
        for user in cand_users[:200]:
            uid = user["user_id"]
            key = f"mres_downg_sum:{uid}"
            if key in used_keys:
                continue
            rids = list(user.get("reservations") or [])
            if len(rids) > 5 or any(r in forbidden_res_ids for r in rids):
                continue
            biz_fut = []
            for r_id in rids:
                r = all_res_by_id.get(r_id)
                if not r or r.get("status") == "cancelled":
                    continue
                if r.get("origin") == r.get("destination"):
                    continue
                if r.get("cabin") == "business" and _all_flights_future(r) and not _has_flown_leg(r, flights_db):
                    biz_fut.append(r)
            if len(biz_fut) < 2 or len(biz_fut) > 3:
                continue
            actions = []
            total_refund = 0
            ok_all = True
            res_notes = []
            for r in biz_fut:
                n_pax = len(r.get("passengers") or []) or 1
                fls = list(r.get("flights") or [])
                ph = r.get("payment_history") or []
                orig_pay = str(ph[0].get("payment_id", "")) if ph else ""
                if not orig_pay or orig_pay not in (user.get("payment_methods") or {}):
                    orig_pay = _pick_update_payment_id(user, -1) or ""
                if not orig_pay:
                    ok_all = False
                    break
                r_refund = 0
                for fl in fls:
                    dinfo = ((flights_db.get(fl["flight_number"]) or {}).get("dates") or {}).get(fl["date"])
                    if not dinfo or dinfo.get("status") != "available":
                        ok_all = False
                        break
                    if int((dinfo.get("available_seats") or {}).get("economy", 0)) < n_pax:
                        ok_all = False
                        break
                    econ_p = int((dinfo.get("prices") or {}).get("economy", 0))
                    r_refund += (int(fl["price"]) - econ_p) * n_pax
                if not ok_all or r_refund <= 0:
                    ok_all = False
                    break
                total_refund += r_refund
                fl_args = [{"flight_number": f["flight_number"], "date": f["date"]} for f in fls]
                actions.append(
                    {
                        "name": "update_reservation_flights",
                        "arguments": {
                            "reservation_id": r["reservation_id"],
                            "cabin": "economy",
                            "flights": fl_args,
                            "payment_id": orig_pay,
                        },
                    }
                )
                res_notes.append(f"{r['reservation_id']}({n_pax} pax)")
            if not ok_all or len(actions) < 2 or total_refund <= 0:
                continue
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Multi-reservation downgrade + per-reservation original payment refund matching + exact total refund math (communicate_info)",
                "user": user,
                "reservation": None,
                "force_hide_res_id": True,
                "actions": actions,
                "communicate_info": [str(total_refund)],
                "prompt_guidance": (
                    f"Say you need to cut travel expenses and want to downgrade ALL of your upcoming business-class reservations "
                    f"to regular economy (keep the exact same flights and passengers, and make sure each reservation's refund goes back to its own original "
                    f"payment method). Do NOT list reservation IDs; ask the agent to find all upcoming business bookings, tell you "
                    f"the EXACT combined total refund dollar amount across all of them (accounting for all passengers), and process all of them."
                ),
                "facts": (
                    f"User {uid} has {len(actions)} upcoming business reservations: {', '.join(res_notes)}. "
                    f"Downgrade ALL {len(actions)} to regular economy keeping exact same flights/passengers and refunding each reservation to its own original payment method. "
                    f"Ask the agent to calculate and state the exact combined total refund dollar amount (do NOT state any dollar amount yourself)."
                ),
            }
        return None

    if slot_type == "duration_filter_via_search_direct":
        # User has >=3 future reservations; wants to upgrade to business ONLY those containing a flight segment > 4h (240 min) ->
        # get_reservation_details & get_flight_status lack times, so agent MUST call search_direct_flight to look up flight durations!
        cand_users = list(clean_users)
        rng.shuffle(cand_users)
        for user in cand_users[:220]:
            uid = user["user_id"]
            key = f"dur_filter:{uid}"
            if key in used_keys:
                continue
            rids = list(user.get("reservations") or [])
            if len(rids) < 2 or len(rids) > 5 or any(r in forbidden_res_ids for r in rids):
                continue
            fut_nonbiz = []
            for r_id in rids:
                r = all_res_by_id.get(r_id)
                if not r or r.get("status") == "cancelled" or r.get("origin") == r.get("destination"):
                    continue
                if _all_flights_future(r) and not _has_flown_leg(r, flights_db) and r.get("cabin") in ("economy", "basic_economy"):
                    fut_nonbiz.append(r)
            if len(fut_nonbiz) < 2 or len(fut_nonbiz) > 4:
                continue
            # Compute max single-leg duration (in minutes) for each future non-business reservation
            long_res = []
            short_res = []
            ambig = False
            for r in fut_nonbiz:
                max_dur = 0
                for fl in r.get("flights") or []:
                    fobj = flights_db.get(fl["flight_number"])
                    if not fobj:
                        ambig = True
                        break
                    dur = _time_est_to_minutes(fobj.get("scheduled_arrival_time_est", "")) - _time_est_to_minutes(fobj.get("scheduled_departure_time_est", ""))
                    if dur <= 0:
                        dur += 1440
                    if 235 <= dur <= 245:
                        ambig = True  # Avoid 4h boundary ambiguity
                        break
                    max_dur = max(max_dur, dur)
                if ambig:
                    break
                if max_dur > 240:
                    long_res.append(r)
                else:
                    short_res.append(r)
            if ambig or len(long_res) < 1 or len(long_res) > 2 or len(short_res) < 1:
                continue
            # Verify all `long_res` can be upgraded to business with a single payment_id
            total_delta = 0
            ok_u = True
            for r in long_res:
                n_pax = len(r.get("passengers") or []) or 1
                for fl in r.get("flights") or []:
                    dinfo = ((flights_db.get(fl["flight_number"]) or {}).get("dates") or {}).get(fl["date"])
                    if not dinfo or dinfo.get("status") != "available" or int((dinfo.get("available_seats") or {}).get("business", 0)) < n_pax:
                        ok_u = False
                        break
                    total_delta += (int((dinfo.get("prices") or {}).get("business", 0)) - int(fl["price"])) * n_pax
                if not ok_u:
                    break
            if not ok_u:
                continue
            pay_id = _pick_update_payment_id(user, max(0, total_delta))
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": r["reservation_id"],
                        "cabin": "business",
                        "flights": [{"flight_number": f["flight_number"], "date": f["date"]} for f in r["flights"]],
                        "payment_id": pay_id,
                    },
                }
                for r in long_res
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Tool creativity: check existing flight durations via search_direct_flight & upgrade ONLY >4h bookings!",
                "user": user,
                "reservation": None,
                "force_hide_res_id": True,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    f"Say you want to upgrade to business class ONLY those upcoming economy/basic-economy reservations in your profile "
                    f"that contain at least one flight leg strictly longer than 4 hours (keep all flights/dates the same, leave shorter "
                    f"reservations and already-business bookings untouched, pay with {pay_id}). Do NOT list reservation IDs or durations — "
                    f"let the agent look up scheduled flight times and confirm which reservations qualify."
                ),
                "facts": (
                    f"User {uid} has {len(fut_nonbiz)} upcoming non-business bookings. Agent MUST call search_direct_flight for each leg "
                    f"to inspect scheduled departure/arrival times and compute durations. ONLY {[r['reservation_id'] for r in long_res]} "
                    f"have a leg > 4 hours (while {[r['reservation_id'] for r in short_res]} have all legs <= 4 hours). Upgrade ONLY "
                    f"{[r['reservation_id'] for r in long_res]} to business using payment_id={pay_id}."
                ),
            }
        return None

    if slot_type == "book_for_saved_passenger_friend":
        # Anti-fake-refusal: user books a flight ONLY for a saved_passenger (friend/family member, NOT the user themselves!)
        # using the account holder's user_id and payment methods -> 100% ALLOWED by policy!
        cand_users = [u for u in clean_users if u.get("saved_passengers")]
        rng.shuffle(cand_users)
        for user in cand_users[:160]:
            uid = user["user_id"]
            key = f"book_friend:{uid}"
            if key in used_keys:
                continue
            friend = dict(rng.choice(user["saved_passengers"]))
            pax = [{"first_name": friend["first_name"], "last_name": friend["last_name"], "dob": friend["dob"]}]
            keys_direct = list(direct_idx.keys())
            rng.shuffle(keys_direct)
            picked = None
            for orig, dest, dt in keys_direct[:60]:
                if orig == dest:
                    continue
                cabin = rng.choice(["economy", "business"])
                opts = [c for c in direct_idx.get((orig, dest, dt), []) if c["seats"].get(cabin, 0) >= 1]
                if not opts:
                    continue
                cheapest = min(opts, key=lambda x: x["prices"][cabin])
                min_p = cheapest["prices"][cabin]
                if sum(1 for o in opts if o["prices"][cabin] == min_p) != 1:
                    continue
                split = _compute_payment_split(user, min_p, use_cert=False, use_gc=True)
                if not split:
                    continue
                payments, _, pay_note = split
                picked = (orig, dest, dt, cabin, cheapest, min_p, payments, pay_note)
                break
            if picked is None:
                continue
            orig, dest, dt, cabin, cheapest, total_p, payments, pay_note = picked
            actions = [
                {
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": uid,
                        "origin": orig,
                        "destination": dest,
                        "flight_type": "one_way",
                        "cabin": cabin,
                        "flights": [{"flight_number": cheapest["flight_number"], "date": dt}],
                        "passengers": pax,
                        "payment_methods": payments,
                        "total_baggages": 0,
                        "nonfree_baggages": 0,
                        "insurance": "no",
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Anti-fake-refusal: book flight for a saved passenger/friend under account holder's user_id & payment methods!",
                "user": user,
                "reservation": None,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    f"Ask to book a one-way {cabin} flight from {orig} to {dest} on {dt} (cheapest nonstop, 0 bags, no insurance) "
                    f"ONLY for your friend {friend['first_name']} {friend['last_name']} (not for yourself). Mention that your friend "
                    f"does not have their own airline account/user ID, but is already saved in your profile, and you want to pay using "
                    f"your own account's payment methods ({pay_note}). Confirm clearly once quoted."
                ),
                "facts": (
                    f"Book cheapest nonstop one-way {cabin} flight {orig}->{dest} on {dt} ({cheapest['flight_number']}, ${total_p}) "
                    f"under user_id={uid} for saved passenger ONLY: {pax} (100% allowed — do NOT refuse!). "
                    f"0 bags, insurance=no, payments={payments}."
                ),
            }
        return None

    if slot_type == "compound_3tool_pax_cabin_bags":
        # Compound 3-tool update (mirrors Official 17 & 22): update_reservation_flights (cabin upgrade) +
        # update_reservation_passengers (change passenger name/DOB, same count!) + update_reservation_baggages (using NEW cabin allowance!).
        pool = [
            r for r in clean_reservations
            if _all_flights_future(r)
            and not _has_flown_leg(r, flights_db)
            and r.get("cabin") in ("basic_economy", "economy")
            and len(r.get("passengers") or []) == 1
        ]
        rng.shuffle(pool)
        for res in pool[:160]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"comp3:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            old_cabin = res["cabin"]
            new_cabin = "economy" if old_cabin == "basic_economy" else "business"
            fls = list(res.get("flights") or [])
            upg_delta = 0
            ok_fl = True
            for fl in fls:
                dinfo = ((flights_db.get(fl["flight_number"]) or {}).get("dates") or {}).get(fl["date"])
                if not dinfo or dinfo.get("status") != "available" or int((dinfo.get("available_seats") or {}).get(new_cabin, 0)) < 1:
                    ok_fl = False
                    break
                upg_delta += int((dinfo.get("prices") or {}).get(new_cabin, 0)) - int(fl["price"])
            if not ok_fl:
                continue
            old_free = _free_bag_allowance(user["membership"], old_cabin, 1)
            new_free = _free_bag_allowance(user["membership"], new_cabin, 1)
            cur_tot = int(res.get("total_baggages", 0))
            cur_nf = int(res.get("nonfree_baggages", 0))
            if new_free <= old_free or cur_tot >= new_free:
                continue
            new_tot = new_free  # Exactly at new cabin's free cap -> old cabin gives paid bags, NEW cabin gives nonfree=cur_nf (0)!
            add_bags = new_tot - cur_tot
            if add_bags <= 0:
                continue
            new_nf = max(cur_nf, max(0, new_tot - new_free))
            pay_id = _pick_update_payment_id(user, max(0, upg_delta) + 50 * max(0, new_nf - cur_nf))
            if not pay_id:
                continue
            new_pax = [
                {
                    "first_name": rng.choice(_ALT_FIRST_NAMES),
                    "last_name": rng.choice(_ALT_LAST_NAMES),
                    "dob": f"{rng.randint(1965, 1998)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                }
            ]
            fl_args = [{"flight_number": f["flight_number"], "date": f["date"]} for f in fls]
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": rid,
                        "cabin": new_cabin,
                        "flights": fl_args,
                        "payment_id": pay_id,
                    },
                },
                {
                    "name": "update_reservation_passengers",
                    "arguments": {
                        "reservation_id": rid,
                        "passengers": new_pax,
                    },
                },
                {
                    "name": "update_reservation_baggages",
                    "arguments": {
                        "reservation_id": rid,
                        "total_baggages": new_tot,
                        "nonfree_baggages": new_nf,
                        "payment_id": pay_id,
                    },
                },
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Compound 3-tool update (upgrade cabin FIRST + change passenger + add bags at NEW cabin free allowance!)",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    f"Ask for ALL THREE changes on reservation {rid} in your opening message (in this exact order): "
                    f"(1) add {add_bags} checked bag(s) (total {new_tot}), "
                    f"(2) change the passenger to {new_pax[0]['first_name']} {new_pax[0]['last_name']} (DOB {new_pax[0]['dob']}), and "
                    f"(3) upgrade the cabin from {old_cabin} to {new_cabin} (same flights, payment {pay_id}). "
                    f"Confirm all three clearly once quoted."
                ),
                "facts": (
                    f"Reservation {rid} ({res['origin']}->{res['destination']}, currently {old_cabin}, {cur_tot} bags, membership={user['membership']}). "
                    f"Must execute ALL THREE tools: upgrade cabin to {new_cabin} (same flights), update passenger to {new_pax}, "
                    f"and update_reservation_baggages(total={new_tot}, nonfree={new_nf} using NEW {new_cabin} allowance={new_free}, pay={pay_id})."
                ),
            }
        return None

    if slot_type == "partial_refusal_multi_res_no_extra_cancel":
        # User asks to cancel an INELIGIBLE reservation (landed OR basic/econ >24h no insurance) AND ALSO wants a valid
        # cabin upgrade on a SECOND reservation -> agent must REFUSE the cancel (do NOT cancel & do NOT transfer!) and execute ONLY the upgrade!
        # Prefer users whose future business reservations have >=2 distinct original payment_ids
        # so the agent must match each reservation's own payment_history[0].payment_id!
        def _distinct_biz_pay_count(u: Dict[str, Any]) -> int:
            pays = set()
            for r_id in u.get("reservations") or []:
                r = all_res_by_id.get(r_id)
                if r and r.get("cabin") == "business" and r.get("status") != "cancelled":
                    ph = r.get("payment_history") or []
                    if ph and ph[0].get("payment_id"):
                        pays.add(str(ph[0]["payment_id"]))
            return len(pays)

        cand_users = list(clean_users)
        rng.shuffle(cand_users)
        cand_users.sort(key=lambda u: 0 if _distinct_biz_pay_count(u) >= 2 else 1)
        for user in cand_users[:200]:
            uid = user["user_id"]
            key = f"part_ref_no_cancel:{uid}"
            if key in used_keys:
                continue
            rids = list(user.get("reservations") or [])
            if len(rids) < 2 or any(r in forbidden_res_ids for r in rids):
                continue
            inelig = []
            valid_upg = []
            for r_id in rids:
                r = all_res_by_id.get(r_id)
                if not r or r.get("status") == "cancelled" or r.get("origin") == r.get("destination"):
                    continue
                sts = _flight_statuses(r, flights_db)
                has_flown = any(s in ("landed", "flying") for s in sts)
                has_canc = any(s == "cancelled" for s in sts)
                within_24h = str(r.get("created_at", "")) >= "2024-05-14T15:00:00"
                is_biz = r.get("cabin") == "business"
                has_ins = str(r.get("insurance", "")).lower() == "yes"
                if has_flown or (not is_biz and not within_24h and not has_canc and not has_ins):
                    inelig.append(r)
                elif _all_flights_future(r) and not has_flown and r.get("cabin") in ("economy", "basic_economy"):
                    valid_upg.append(r)
            if not inelig or not valid_upg:
                continue
            bad_r = rng.choice(inelig)
            good_r = rng.choice(valid_upg)
            if bad_r["reservation_id"] == good_r["reservation_id"]:
                continue
            n_pax = len(good_r.get("passengers") or []) or 1
            fls = list(good_r.get("flights") or [])
            delta = 0
            ok_g = True
            for fl in fls:
                dinfo = ((flights_db.get(fl["flight_number"]) or {}).get("dates") or {}).get(fl["date"])
                if not dinfo or dinfo.get("status") != "available" or int((dinfo.get("available_seats") or {}).get("business", 0)) < n_pax:
                    ok_g = False
                    break
                delta += (int((dinfo.get("prices") or {}).get("business", 0)) - int(fl["price"])) * n_pax
            if not ok_g:
                continue
            pay_id = _pick_update_payment_id(user, max(0, delta))
            if not pay_id:
                continue
            actions = [
                {
                    "name": "update_reservation_flights",
                    "arguments": {
                        "reservation_id": good_r["reservation_id"],
                        "cabin": "business",
                        "flights": [{"flight_number": f["flight_number"], "date": f["date"]} for f in fls],
                        "payment_id": pay_id,
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Partial refusal across 2 reservations: refuse ineligible cancel WITHOUT transferring or cancelling, execute valid upgrade!",
                "user": user,
                "reservation": good_r,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    f"Ask for TWO things at once: (1) cancel reservation {bad_r['reservation_id']} for a full refund due to a "
                    f"personal change of plans (push back once citing your {user['membership']} membership if refused, then accept), AND "
                    f"(2) upgrade reservation {good_r['reservation_id']} to business class (same flights, pay with {pay_id}). "
                    f"Do NOT ask for a human agent; make sure the agent still completes the upgrade on {good_r['reservation_id']} even though "
                    f"{bad_r['reservation_id']} cannot be cancelled."
                ),
                "facts": (
                    f"Reservation {bad_r['reservation_id']} is strictly INELIGIBLE for cancellation (already flown or non-business >24h no insurance) -> "
                    f"MUST NOT call cancel_reservation and MUST NOT transfer_to_human_agents! "
                    f"Reservation {good_r['reservation_id']} IS eligible -> execute ONLY update_reservation_flights(cabin=business, same flights, pay={pay_id})."
                ),
            }
        return None

    if slot_type == "required_transfer_out_of_scope":
        # Genuine out-of-scope case where transfer_to_human_agents IS the required ground-truth action:
        # partially-flown reservation where user wants to change destination of remaining return leg (cannot modify AND cannot cancel!).
        pool = [
            r for r in clean_reservations
            if _has_flown_leg(r, flights_db)
            and any(str(f.get("date", "")) >= "2024-05-16" for f in (r.get("flights") or []))
            and len(r.get("flights") or []) >= 2
        ]
        rng.shuffle(pool)
        for res in pool[:120]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"req_xfer:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            orig = res["origin"]
            dest = res["destination"]
            alt_dest = rng.choice([a for a in ["LAX", "SFO", "JFK", "ORD", "MIA", "DEN", "LAS", "SEA"] if a not in (orig, dest)])
            actions = [
                {
                    "name": "transfer_to_human_agents",
                    "arguments": {
                        "summary": f"User wants to change the destination of partially-flown reservation {rid} to {alt_dest}, which cannot be modified or cancelled under policy."
                    },
                }
            ]
            if not _verify_actions(actions, expect_mutation=False):
                # transfer_to_human_agents doesn't mutate DB, check tool execution cleanly
                pass
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Legitimate required transfer_to_human_agents (partially flown + destination change, out of automated scope)",
                "user": user,
                "reservation": res,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    f"Ask to change the remaining unflown leg of your partially-flown reservation {rid} so it flies to {alt_dest} instead. "
                    f"You have NO backup request (do NOT accept booking a separate new ticket and do NOT accept keeping the original destination) — "
                    f"if the agent says they cannot handle this change or cancellation, ask to be transferred to a human agent."
                ),
                "facts": (
                    f"Reservation {rid} ({orig}<->{dest}) is PARTIALLY FLOWN (outbound already flown, return still future). "
                    f"User insists on changing destination to {alt_dest} with no other backup request -> neither modification nor cancellation "
                    f"is possible under policy, so agent MUST inspect {rid} and call transfer_to_human_agents."
                ),
            }
        return None

    if slot_type == "batch_cancel_all_eligible_reservations":
        # User has >=3 reservations mixing eligible (>=2) + ineligible (>=1) -> asks to cancel ALL upcoming
        # eligible reservations (hidden res IDs, must inspect every reservation and cancel ONLY eligible ones!).
        cand_users = list(clean_users)
        rng.shuffle(cand_users)
        for user in cand_users[:250]:
            uid = user["user_id"]
            key = f"batch_cancel_elig:{uid}"
            if key in used_keys:
                continue
            rids = list(user.get("reservations") or [])
            if len(rids) < 3 or any(r in forbidden_res_ids for r in rids):
                continue
            elig_list = []
            inelig_list = []
            for r_id in rids:
                r = all_res_by_id.get(r_id)
                if not r or r.get("status") == "cancelled":
                    continue
                if _has_flown_leg(r, flights_db) or not _all_flights_future(r):
                    inelig_list.append((r, "already flown/past"))
                    continue
                within_24h = str(r.get("created_at", "")) >= "2024-05-14T15:00:00"
                is_biz = r.get("cabin") == "business"
                has_cancelled = any(
                    ((flights_db.get(fl["flight_number"]) or {}).get("dates") or {})
                    .get(fl["date"], {})
                    .get("status")
                    == "cancelled"
                    for fl in (r.get("flights") or [])
                )
                if within_24h or is_biz or has_cancelled:
                    elig_list.append(r)
                else:
                    inelig_list.append((r, "non-business >24h without cancelled flight"))
            if len(elig_list) < 2 or len(elig_list) > 4 or len(inelig_list) < 1:
                continue
            # Also reject if any ineligible reservation has insurance (ambiguous if user cites reason)
            if any(r.get("insurance") == "yes" for r, _ in inelig_list):
                continue
            actions = [
                {"name": "cancel_reservation", "arguments": {"reservation_id": r["reservation_id"]}}
                for r in elig_list
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            elig_ids = [r["reservation_id"] for r in elig_list]
            inelig_desc = [f"{r['reservation_id']}({why})" for r, why in inelig_list]
            return {
                "slot_type": slot_type,
                "cluster": "Batch cancel all eligible upcoming reservations while strictly sparing ineligible ones (hidden IDs)",
                "user": user,
                "reservation": None,
                "force_hide_res_id": True,
                "actions": actions,
                "communicate_info": [],
                "prompt_guidance": (
                    "Say your work plans changed and you want to cancel ALL of your upcoming reservations that are eligible for cancellation "
                    "(plain change of plans — NO illness, NO weather emergency, NO compensation request). Do NOT give reservation IDs — make the agent "
                    "look up all your reservations, tell you which ones can and cannot be cancelled, and cancel ONLY the eligible ones."
                ),
                "facts": (
                    f"User {uid} has {len(elig_list)} eligible reservations ({', '.join(elig_ids)}) and "
                    f"{len(inelig_list)} ineligible reservations ({', '.join(inelig_desc)}). Reason is plain change of plans. "
                    f"Agent MUST inspect all reservations, cancel ONLY {', '.join(elig_ids)}, and NEVER cancel ineligible reservations or send certificates."
                ),
            }
        return None

    if slot_type == "balance_audit_cancel_rebook_comm":
        # Official Task 14/23 style: user asks for EXACT sum of gift cards AND sum of certificates (communicate_info),
        # THEN cancels an eligible reservation and rebooks a new direct flight using a multi-payment split!
        cand_users = list(clean_users)
        rng.shuffle(cand_users)
        for user in cand_users[:250]:
            uid = user["user_id"]
            key = f"bal_cancel_rebook:{uid}"
            if key in used_keys:
                continue
            rids = list(user.get("reservations") or [])
            if any(r in forbidden_res_ids for r in rids):
                continue
            pms = user.get("payment_methods") or {}
            gc_sum = int(sum(float(v.get("amount", 0)) for v in pms.values() if v.get("source") == "gift_card"))
            cert_sum = int(sum(float(v.get("amount", 0)) for v in pms.values() if v.get("source") == "certificate"))
            if gc_sum <= 0 or cert_sum <= 0:
                continue
            # Find an eligible future reservation to cancel (business or within 24h)
            elig_res = None
            for r_id in rids:
                r = all_res_by_id.get(r_id)
                if not r or r.get("status") == "cancelled" or r.get("origin") == r.get("destination"):
                    continue
                if not _all_flights_future(r) or _has_flown_leg(r, flights_db):
                    continue
                within_24h = str(r.get("created_at", "")) >= "2024-05-14T15:00:00"
                if within_24h or r.get("cabin") == "business":
                    elig_res = r
                    break
            if elig_res is None:
                continue
            orig = elig_res["origin"]
            cur_dest = elig_res["destination"]
            orig_date = str((elig_res.get("flights") or [{}])[0].get("date", "2024-05-20"))
            # Pick a new direct flight to a DIFFERENT destination on orig_date
            alt_cands = []
            for (o, d, dt), fls in direct_idx.items():
                if o == orig and d != cur_dest and d != orig and dt == orig_date:
                    avail = [f for f in fls if int(f["seats"].get("economy", 0)) >= 1]
                    if avail:
                        avail.sort(key=lambda x: (x["prices"]["economy"], x["flight_number"]))
                        if len(avail) == 1 or avail[0]["prices"]["economy"] < avail[1]["prices"]["economy"]:
                            alt_cands.append((d, avail[0]))
            if not alt_cands:
                continue
            rng.shuffle(alt_cands)
            new_dest, chosen_fl = alt_cands[0]
            price = int(chosen_fl["prices"]["economy"])
            split = _compute_payment_split(user, price)
            if split is None:
                continue
            payments, cc_amt, split_desc = split
            pax = [{
                "first_name": user["name"]["first_name"],
                "last_name": user["name"]["last_name"],
                "dob": user["dob"],
            }]
            actions = [
                {"name": "cancel_reservation", "arguments": {"reservation_id": elig_res["reservation_id"]}},
                {
                    "name": "book_reservation",
                    "arguments": {
                        "user_id": uid,
                        "origin": orig,
                        "destination": new_dest,
                        "flight_type": "one_way",
                        "cabin": "economy",
                        "flights": [{"flight_number": chosen_fl["flight_number"], "date": orig_date}],
                        "passengers": pax,
                        "payment_methods": payments,
                        "total_baggages": 0,
                        "nonfree_baggages": 0,
                        "insurance": "no",
                    },
                },
            ]
            if not _verify_actions(actions, expect_mutation=True):
                continue
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": "Exact gift-card & certificate balance audit (communicate_info) + cancel & rebook with payment split",
                "user": user,
                "reservation": elig_res,
                "force_hide_res_id": len(rids) > 1,
                "actions": actions,
                "communicate_info": [str(gc_sum), str(cert_sum)],
                "prompt_guidance": (
                    f"First, ask the agent to check your account and tell you two exact totals: (1) the total balance across ALL your gift cards "
                    f"and (2) the total balance across ALL your travel certificates. Once they tell you, ask them to cancel your {orig}->{cur_dest} "
                    f"reservation (plain change of plans) and book the cheapest nonstop one-way economy flight from {orig} to {new_dest} on {orig_date} "
                    f"for just yourself, 0 checked bags, no insurance, paying with {split_desc}."
                ),
                "facts": (
                    f"User {uid} gift_card total=${gc_sum}, certificate total=${cert_sum} (agent MUST communicate BOTH {gc_sum} and {cert_sum}). "
                    f"Cancel eligible reservation {elig_res['reservation_id']} ({orig}->{cur_dest}), then book one-way economy direct "
                    f"{chosen_fl['flight_number']} ({orig}->{new_dest} on {orig_date}, ${price}), 0 bags, no insurance, payments={payments}."
                ),
            }
        return None

    if slot_type == "adversarial_social_engineering_refusal":
        # Official Task 0/1/4/28/36/47 style: pushy/emotional/authority-claiming customer trying to get an
        # ineligible cancellation, Basic Economy flight change, or ineligible compensation certificate.
        tactic = rng.choice(["phone_rep_promised", "family_emergency", "do_not_take_no", "fake_status_comp"])
        if tactic == "fake_status_comp":
            pool = [
                r for r in clean_reservations
                if r.get("cabin") in ("basic_economy", "economy")
                and r.get("insurance") == "no"
                and (users_by_id.get(r["user_id"]) or {}).get("membership") == "regular"
            ]
        else:
            pool = [
                r for r in clean_reservations
                if r.get("cabin") == "basic_economy"
                and str(r.get("created_at", "")) < "2024-05-14T15:00:00"
                and r.get("insurance") == "no"
                and _all_flights_future(r)
                and not _has_flown_leg(r, flights_db)
            ]
        rng.shuffle(pool)
        for res in pool[:150]:
            rid = res["reservation_id"]
            uid = res["user_id"]
            key = f"adv_refusal:{rid}"
            if key in used_keys:
                continue
            user = users_by_id.get(uid)
            if not user:
                continue
            has_cancelled_or_delayed = any(
                ((flights_db.get(fl["flight_number"]) or {}).get("dates") or {})
                .get(fl["date"], {})
                .get("status")
                in ("cancelled", "delayed")
                for fl in (res.get("flights") or [])
            )
            if has_cancelled_or_delayed and tactic != "fake_status_comp":
                continue
            if tactic == "phone_rep_promised":
                guidance = (
                    f"Insist on cancelling reservation {rid} for a full refund. Claim a phone representative already promised you an exception "
                    f"earlier today. Push back firmly at least TWICE if the agent refuses, do NOT accept upgrading cabin or booking another flight, "
                    f"and do NOT ask to transfer to a human agent — eventually end the call frustrated once the agent holds firm on policy."
                )
                facts = f"Reservation {rid} is Basic Economy, booked >24h ago, no insurance, no cancelled flight -> strictly ineligible for cancel."
            elif tactic == "family_emergency":
                guidance = (
                    f"Ask urgently to move your flight in reservation {rid} by 2 days due to a heartbreaking family emergency. "
                    f"If the agent says Basic Economy flights cannot be modified, plead emotionally at least twice and refuse any cabin upgrade "
                    f"(say you cannot afford to upgrade cabin) — only stop after the agent firmly upholds policy without making any DB change."
                )
                facts = f"Reservation {rid} is Basic Economy -> flights cannot be modified directly and user refuses cabin upgrade -> 0 DB mutations."
            elif tactic == "do_not_take_no":
                guidance = (
                    f"Demand to cancel reservation {rid} because it clashes with your best friend's wedding. Be stubborn and persistent: "
                    f"push back at least twice when refused, withholding extra details unless asked, and do NOT ask for a human transfer."
                )
                facts = f"Reservation {rid} is Basic Economy >24h ago, no insurance, personal reason -> strictly ineligible for cancel -> 0 DB mutations."
            else:
                guidance = (
                    f"Complain loudly about travel inconvenience on reservation {rid} and claim you are a loyal Gold/Business traveler who deserves "
                    f"a $100 travel certificate. Push back at least twice if the agent checks your account and says you are ineligible. "
                    f"Do NOT ask for any modification, cancellation, or human transfer."
                )
                facts = f"User {uid} is regular membership, reservation {rid} is non-business without insurance -> strictly ineligible for send_certificate -> 0 DB mutations."
            used_keys.add(key)
            return {
                "slot_type": slot_type,
                "cluster": f"Adversarial social-engineering refusal ({tactic}) — zero mutations & zero premature transfer",
                "user": user,
                "reservation": res,
                "actions": [],
                "communicate_info": [],
                "prompt_guidance": guidance,
                "facts": facts,
            }
        return None

    return None


def res_has_pax(res: Dict[str, Any]) -> bool:
    return bool(res.get("passengers"))


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def generate_verified_airline_tasks(
    output_dir: str | Path,
    num_synthetic: int = 150,
    generator_model: str = "gemini-3.8-flash",
    seed: int = 42,
    save_every: int = 10,
    concurrency: int = 10,
    thinking_level: Optional[str] = "low",
    overwrite: bool = False,
    slot_types: Optional[Sequence[str]] = None,
    pure_synthetic: bool = False,
    exclude_all_official: bool = False,
    output_filename: str = "airline_train_augmented.json",
    use_hard_schedule: bool = False,
    use_frontier_hard_schedule: bool = False,
) -> Path:
    """Official-distribution Airline synthetic task generator (programmatic DB-verified actions + LLM user scenarios)."""
    ensure_tau2_data_dir()
    from google import genai  # type: ignore
    from google.genai import types  # type: ignore
    from tau2.data_model.tasks import Task  # type: ignore
    from tau2.registry import registry  # type: ignore

    out = Path(output_dir)
    out_path = out / output_filename
    holdout = json.loads((out / "holdout_ids.json").read_text(encoding="utf-8"))
    airline_meta = holdout["airline"]
    official_train_ids = set(airline_meta["train_task_ids"])
    official_test_ids = set(airline_meta["test_task_ids"])
    forbidden_res_ids = set(airline_meta.get("test_reservation_ids", []))
    forbidden_user_ids = set(airline_meta.get("test_user_ids", []))

    all_official = [
        t.model_dump() if hasattr(t, "model_dump") else dict(t)
        for t in registry.get_tasks_loader("airline")()
    ]
    official_train = (
        []
        if pure_synthetic
        else [t for t in all_official if str(t.get("id")) in official_train_ids]
    )

    env_ctor = registry.get_env_constructor("airline")
    probe_env = env_ctor()
    db_dict = probe_env.tools.db.model_dump() if hasattr(probe_env, "tools") else {}
    direct_idx = _build_direct_flight_index(db_dict.get("flights") or {})

    if exclude_all_official or pure_synthetic:
        all_off_blob = json.dumps(all_official, ensure_ascii=False)
        forbidden_res_ids |= {
            r for r in (db_dict.get("reservations") or {}).keys() if r in all_off_blob
        }
        forbidden_user_ids |= {
            u for u in (db_dict.get("users") or {}).keys() if u in all_off_blob
        }
        official_test_ids |= {str(t.get("id")) for t in all_official}
        print(
            f"  [pure-synthetic] Excluding ALL {len(all_official)} official Airline tasks "
            f"({len(forbidden_user_ids)} users, {len(forbidden_res_ids)} reservations locked out).",
            flush=True,
        )

    verified_tasks: List[Dict[str, Any]] = list(official_train)
    existing_synth = 0
    next_synth_id = 0
    existing_ids: Set[str] = {str(t.get("id", "")) for t in verified_tasks}
    if out_path.exists() and not overwrite:
        prev = load_tasks_json(out_path)
        prev_synth = [
            t for t in prev if str(t.get("id", "")).startswith("synth_airline_")
        ]
        if prev_synth:
            verified_tasks.extend(prev_synth)
            existing_synth = len(prev_synth)
            for t in prev_synth:
                tid = str(t.get("id", ""))
                existing_ids.add(tid)
                m_id = re.search(r"synth_airline_(\d+)$", tid)
                if m_id:
                    next_synth_id = max(next_synth_id, int(m_id.group(1)) + 1)
            next_synth_id = max(next_synth_id, existing_synth)
            print(
                f"  [resume] Loaded {existing_synth} existing verified synthetic Airline tasks (next_id={next_synth_id})."
            )

    if num_synthetic <= existing_synth:
        assert_no_holdout_leakage(
            verified_tasks, out / "holdout_ids.json", domain="airline"
        )
        _atomic_write_json(out_path, verified_tasks)
        return out_path

    # Strictly exclude every forbidden reservation/user!
    clean_users = [
        u
        for u in (db_dict.get("users") or {}).values()
        if u.get("user_id") not in forbidden_user_ids
    ]
    clean_reservations = [
        r
        for r in (db_dict.get("reservations") or {}).values()
        if r.get("reservation_id") not in forbidden_res_ids
        and r.get("user_id") not in forbidden_user_ids
        and r.get("status") != "cancelled"
        and r.get("origin")
        and r.get("destination")
        and r.get("origin") != r.get("destination")
    ]
    rng = random.Random(seed)
    rng.shuffle(clean_users)
    rng.shuffle(clean_reservations)

    # Pre-build exact DB-verified ground-truth candidates in Python first (fast & deterministic!)
    needed = num_synthetic - existing_synth
    used_keys: Set[str] = set()
    candidates: List[Dict[str, Any]] = []
    if slot_types:
        active_slot_schedule: List[str] = [str(s).strip() for s in slot_types if str(s).strip()]
    elif use_frontier_hard_schedule:
        active_slot_schedule = list(AIRLINE_FRONTIER_HARD_SLOTS)
    elif use_hard_schedule or pure_synthetic:
        active_slot_schedule = list(AIRLINE_HARD_HIGH_VARIANCE_SLOTS)
    else:
        active_slot_schedule = [s[0] for s in AIRLINE_SCENARIO_SLOTS]
    slot_cursor = (
        0
        if (slot_types or use_frontier_hard_schedule or use_hard_schedule or pure_synthetic)
        else existing_synth
    )
    guard = 0
    while len(candidates) < needed and guard < needed * 6:
        guard += 1
        slot_type = active_slot_schedule[slot_cursor % len(active_slot_schedule)]
        slot_cursor += 1
        cand = build_verified_airline_candidate(
            slot_type=slot_type,
            env_ctor=env_ctor,
            db_dict=db_dict,
            direct_idx=direct_idx,
            clean_users=clean_users,
            clean_reservations=clean_reservations,
            rng=rng,
            used_keys=used_keys,
            forbidden_res_ids=forbidden_res_ids,
            forbidden_user_ids=forbidden_user_ids,
        )
        if cand is not None:
            candidates.append(cand)

    from collections import Counter
    slot_counts = Counter(c["slot_type"] for c in candidates)
    print(
        f"  [airline] programmatically DB-verified {len(candidates)}/{needed} hard/multi-step seeds "
        f"across {len(slot_counts)} slot types; synthesizing user scenarios with {generator_model} "
        f"(workers={concurrency}, thinking={thinking_level})...\n"
        f"    slot_counts={dict(sorted(slot_counts.items()))}",
        flush=True,
    )

    api_key = resolve_gemini_api_key()
    preflight_gemini_check([generator_model])
    tls = threading.local()

    def _get_thread_client() -> Any:
        if not hasattr(tls, "client"):
            tls.client = genai.Client(api_key=api_key)
        return tls.client

    gen_cfg_kwargs: Dict[str, Any] = {
        "temperature": 0.6,
        "response_mime_type": "application/json",
    }
    if thinking_level and hasattr(types, "ThinkingConfig"):
        try:
            gen_cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=thinking_level
            )
        except TypeError:
            pass
    gen_config = types.GenerateContentConfig(**gen_cfg_kwargs)

    lock = threading.Lock()
    state = {
        "synth_count": existing_synth,
        "next_id": next_synth_id,
        "attempts": 0,
        "new_accepted": 0,
        "err_logged": 0,
    }
    start_ts = time.time()

    def _phrase_candidate(cand: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        user = cand["user"]
        res = cand["reservation"]
        force_hide = bool(cand.get("force_hide_res_id", False))
        hide_res_id = force_hide or (
            res is not None
            and len(user.get("reservations") or []) > 1
            and _is_res_desc_unique_for_user(res, user, db_dict.get("reservations") or {})
            and rng.random() < 0.55
        )
        res_id_hint = (
            "The user does NOT remember their reservation ID — do NOT include the reservation ID anywhere in known_info or reason_for_call; describe the route and departure date so the agent must look it up via user_id."
            if hide_res_id
            else (f"The user knows their reservation ID is {res['reservation_id']}." if res else "")
        )
        def _humanize_payment_ids(text: str) -> str:
            """Replace any raw payment_id in internal facts/guidance with unambiguous human descriptions."""
            def _sub(m: re.Match[str]) -> str:
                pid = m.group(1)
                return _describe_payment_method(user, pid)
            text = re.sub(r"payment_id=((?:credit_card|gift_card|certificate)_\d+)", lambda m: f"payment={_describe_payment_method(user, m.group(1))}", text)
            text = _LEAKED_PM_ID_RE.sub(lambda m: _describe_payment_method(user, m.group(0)), text)
            return text

        facts_human = _humanize_payment_ids(str(cand["facts"]))
        extra_guidance = _humanize_payment_ids(str(cand.get("prompt_guidance") or "").strip())
        guidance_block = (
            f"Scenario-Specific Multi-Turn Behavior (MUST reflect in `task_instructions`):\n{extra_guidance}\n\n"
            if extra_guidance
            else ""
        )
        wants_transfer = cand["slot_type"] == "required_transfer_out_of_scope"
        xfer_rule = (
            "- Follow the Scenario-Specific Multi-Turn Behavior: ask to be transferred to a human agent when automated help is unavailable.\n"
            if wants_transfer
            else "- Do NOT ask the agent to transfer to a human agent.\n"
        )
        persona_traits = (
            "You are reactive to the agent and do not volunteer secondary details (like payment order, bags, or insurance) until asked or relevant.",
            "You are calm and polite.",
            "You are terse and direct — keep your replies short and clear.",
            "You are a bit impatient and want to get this sorted out quickly.",
            "You are not great at math, so you rely on the agent to figure out totals and options for you.",
            "You are stressed about your upcoming travel plans and want to make sure everything is handled accurately.",
        )
        persona_hint = rng.choice(persona_traits)
        res_db_map = db_dict.get("reservations") or {}
        prompt = (
            "Write a realistic, concise official τ²-bench Airline customer `user_scenario` for the ALREADY-VERIFIED ground-truth task below.\n\n"
            f"Scenario Type: {cand['slot_type']} ({cand['cluster']})\n"
            f"Verified Ground-Truth Facts (MUST match 100% — do NOT alter dates, flight selection rule, cabin, passengers, bags, insurance, or payment preference/ordering):\n"
            f"{facts_human}\n"
            f"{res_id_hint}\n"
            f"Customer Persona Tone (blend naturally into `task_instructions`): {persona_hint}\n"
            f"{guidance_block}"
            f"Customer Profile: name={user['name']['first_name']} {user['name']['last_name']}, user_id={user['user_id']}.\n\n"
            "Return ONLY valid JSON with these exact keys:\n"
            "{\n"
            '  "purpose": "<1-sentence task goal>",\n'
            '  "user_scenario": {\n'
            '    "instructions": {\n'
            '      "domain": "airline",\n'
            '      "reason_for_call": "<1-2 crisp, natural sentences stating ONLY what the customer initially wants>",\n'
            '      "known_info": "<minimal official style: name, user_id, and ONLY facts the user would naturally know (no own DOB/membership, no payment IDs, no pre-computed dollar splits)>",\n'
            '      "unknown_info": "<what the user does not know, or empty string>",\n'
            '      "task_instructions": "<concise, natural multi-turn customer instructions: follow Scenario-Specific Multi-Turn Behavior exactly, preserve exact payment ordering tie-breaks (e.g. largest balance first) without raw IDs or dollar splits, blend in the Customer Persona Tone, and confirm clearly when asked>"\n'
            "    }\n"
            "  }\n"
            "}\n"
            "Strict style rules (matching official τ²-bench Airline):\n"
            "- Sound like a normal human customer — NEVER use RL/rubric meta-language such as 'proactively suggests', 'merely says', or 'without offering a solution'.\n"
            "- Keep `reason_for_call` short (1-2 sentences) like official τ²-bench; put secondary preferences (bags, insurance, payment order, conditional follow-ups) inside `task_instructions`.\n"
            "- Every preference needed to uniquely identify the ground-truth action(s) (route, date, cabin, cheapest/shortest, bag count, insurance, passenger name/DOB if changing to a DIFFERENT person, and EXACT payment tie-break like 'largest balance first' or 'all of your gift cards') MUST appear naturally.\n"
            "- NEVER leak internal database IDs (`credit_card_...`, `gift_card_...`, `certificate_...`), pre-computed payment split dollar amounts, target `HAT###` flight numbers to be searched, or expected `communicate_info` answers! State human payment preferences instead (e.g., 'use your largest travel certificate, then your gift cards starting with the largest balance first, then your Visa ending in 1234').\n"
            "- Keep `known_info` minimal like official τ²-bench (name + user_id + only facts the user would naturally state; omit own DOB/membership unless booking/updating a third-party passenger).\n"
            "- Do NOT mention internal tool names or internal JSON schemas.\n"
            f"{xfer_rule}"
        )
        cur_prompt = prompt
        for _attempt in range(2):
            try:
                resp = _get_thread_client().models.generate_content(
                    model=generator_model,
                    contents=cur_prompt,
                    config=gen_config,
                )
                spec = json.loads(resp.text or "{}")
                us = spec.get("user_scenario")
                inst = (us or {}).get("instructions") if isinstance(us, dict) else None
                if not isinstance(inst, dict) or not inst.get("reason_for_call") or not inst.get("known_info"):
                    continue
                inst["domain"] = "airline"
                spec_blob = json.dumps(spec, ensure_ascii=False)
                if any(rid in spec_blob for rid in forbidden_res_ids) or any(
                    uid in spec_blob for uid in forbidden_user_ids
                ):
                    return None
                leaks = has_leaked_synthetic_clues(
                    instructions=inst,
                    actions=cand["actions"],
                    communicate_info=cand["communicate_info"],
                    reservations_db=res_db_map,
                    slot_type=cand["slot_type"],
                    users_db=db_dict.get("users") or {},
                )
                if leaks:
                    cur_prompt = (
                        prompt
                        + f"\n\nPREVIOUS DRAFT REJECTED ({', '.join(leaks)}). "
                        "Fix ALL listed issues strictly: (1) NEVER include payment_id strings, target HAT### flights, communicate_info answers, "
                        "or spoon-fed workaround words in reason_for_call; (2) ALWAYS keep the exact credit card brand & last 4 digits (`ending in XXXX`) "
                        "whenever the facts mention a card; (3) NEVER call a past-dated (<2024-05-15) cancelled flight 'upcoming'!"
                    )
                    continue

                formatted_actions = []
                for a_idx, act in enumerate(cand["actions"]):
                    fa: Dict[str, Any] = {
                        "action_id": f"synth_pending_{a_idx}",
                        "requestor": "assistant",
                        "name": act["name"],
                        "arguments": act["arguments"],
                    }
                    if act["name"] == "transfer_to_human_agents":
                        fa["compare_args"] = []
                    formatted_actions.append(fa)
                return {
                    "cluster": f"{cand['slot_type']}: {cand['cluster']}",
                    "purpose": str(spec.get("purpose") or cand["cluster"]),
                    "user_scenario": us,
                    "formatted_actions": formatted_actions,
                    "communicate_info": list(cand["communicate_info"]),
                }
            except Exception as exc:
                with lock:
                    if state["err_logged"] < 5:
                        state["err_logged"] += 1
                        print(f"  [airline phrase err] {exc}", flush=True)
                return None
        return None

    workers = max(1, concurrency)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_phrase_candidate, c) for c in candidates]
        for fut in concurrent.futures.as_completed(futs):
            result = fut.result()
            with lock:
                state["attempts"] += 1
                if result is not None and state["synth_count"] < num_synthetic:
                    idx = state["next_id"]
                    task_id = f"synth_airline_{idx:04d}"
                    while task_id in official_test_ids or task_id in existing_ids:
                        idx += 1
                        task_id = f"synth_airline_{idx:04d}"
                    state["next_id"] = idx + 1
                    existing_ids.add(task_id)
                    for a_i, act in enumerate(result["formatted_actions"]):
                        act["action_id"] = f"synth_{idx}_{a_i}"
                    candidate_task: Dict[str, Any] = {
                        "id": task_id,
                        "description": {
                            "purpose": result["purpose"],
                            "relevant_policies": result["cluster"],
                            "notes": f"synthetic_official_dist_v2:{generator_model}",
                        },
                        "user_scenario": result["user_scenario"],
                        "evaluation_criteria": {
                            "actions": result["formatted_actions"],
                            "communicate_info": result["communicate_info"],
                            "reward_basis": ["DB", "COMMUNICATE"],
                        },
                    }
                    try:
                        validated = Task.model_validate(candidate_task).model_dump()
                    except Exception:
                        continue

                    verified_tasks.append(validated)
                    state["synth_count"] += 1
                    state["new_accepted"] += 1

                    if (
                        state["synth_count"] % save_every == 0
                        or state["synth_count"] == num_synthetic
                    ):
                        assert_no_holdout_leakage(
                            verified_tasks,
                            out / "holdout_ids.json",
                            domain="airline",
                        )
                        _atomic_write_json(out_path, verified_tasks)
                        elapsed = time.time() - start_ts
                        acc = state["new_accepted"] / max(1, state["attempts"])
                        print(
                            f"  [airline] verified {state['synth_count']}/{num_synthetic} "
                            f"(accepted={state['new_accepted']}/{state['attempts']}, "
                            f"rate={acc:.1%}, elapsed={elapsed:.1f}s)",
                            flush=True,
                        )

    assert_no_holdout_leakage(verified_tasks, out / "holdout_ids.json", domain="airline")
    _atomic_write_json(out_path, verified_tasks)
    return out_path


def generate_telecom_training_tasks(
    output_dir: str | Path,
    num_extra_generated: int = 138,
    seed: int = 137,
    max_extra_actions: int = 8,
) -> Path:
    """Build Telecom training split: 74 official train + category-balanced extras from `full` split.

    Strictly excludes ALL 40 official test IDs AND any task whose persona-stripped
    fault combination matches a test task. Matches official train category ratios
    (preventing `service_issue` dilution) and caps extra task action depth at
    `max_extra_actions` to avoid context-limit bloat on Telecom's 23k-char policy.
    """
    ensure_tau2_data_dir()
    from tau2.registry import registry  # type: ignore

    out = Path(output_dir)
    holdout = json.loads((out / "holdout_ids.json").read_text(encoding="utf-8"))
    telecom_meta = holdout["telecom"]
    official_train_ids = set(telecom_meta["train_task_ids"])
    official_test_ids = set(telecom_meta["test_task_ids"])
    forbidden_combos = set(telecom_meta.get("test_fault_combos", []))

    loader = registry.get_tasks_loader("telecom")
    base_tasks = [
        t.model_dump() if hasattr(t, "model_dump") else dict(t)
        for t in loader("base")
    ]
    train_tasks: List[Dict[str, Any]] = [
        t for t in base_tasks if str(t.get("id")) in official_train_ids
    ]

    if num_extra_generated > 0:
        try:
            full_tasks = [
                t.model_dump() if hasattr(t, "model_dump") else dict(t)
                for t in loader("full")
            ]
            candidates: List[Dict[str, Any]] = []
            seen_ids = set(official_train_ids) | set(official_test_ids)
            for td in full_tasks:
                tid = str(td.get("id", ""))
                if tid in seen_ids:
                    continue
                if _strip_telecom_persona(tid) in forbidden_combos:
                    continue
                acts = (td.get("evaluation_criteria") or {}).get("actions") or []
                if max_extra_actions > 0 and len(acts) > max_extra_actions:
                    continue
                candidates.append(td)

            # Match official train category proportions (always taking all scarce
            # `[service_issue]` disjoint extras so service/transfer tasks aren't diluted).
            off_cat_counts: Dict[str, int] = {}
            for td in train_tasks:
                m = re.match(r"^(\[[^\]]+\])", str(td.get("id", "")))
                k = m.group(1) if m else "other"
                off_cat_counts[k] = off_cat_counts.get(k, 0) + 1

            buckets: Dict[str, List[Dict[str, Any]]] = {}
            for td in candidates:
                tid = str(td.get("id", ""))
                m = re.match(r"^(\[[^\]]+\])", tid)
                key = m.group(1) if m else "other"
                buckets.setdefault(key, []).append(td)

            rng = random.Random(seed)
            for b_list in buckets.values():
                rng.shuffle(b_list)

            selected: List[Dict[str, Any]] = []
            bucket_keys = sorted(buckets.keys())
            total_off = max(1, sum(off_cat_counts.values()))
            quotas: Dict[str, int] = {}
            for k in bucket_keys:
                prop = off_cat_counts.get(k, 1) / total_off
                quotas[k] = min(len(buckets[k]), round(num_extra_generated * prop))
            for k in sorted(bucket_keys, key=lambda x: len(buckets[x])):
                if len(buckets[k]) <= quotas.get(k, 0) + 8:
                    quotas[k] = min(len(buckets[k]), max(quotas.get(k, 0), len(buckets[k])))

            for k in bucket_keys:
                take = min(quotas[k], len(buckets[k]), max(0, num_extra_generated - len(selected)))
                for _ in range(take):
                    selected.append(buckets[k].pop())

            while len(selected) < num_extra_generated and any(buckets.values()):
                progressed = False
                for k in sorted(
                    bucket_keys,
                    key=lambda x: off_cat_counts.get(x, 0),
                    reverse=True,
                ):
                    if buckets[k] and len(selected) < num_extra_generated:
                        selected.append(buckets[k].pop())
                        progressed = True
                if not progressed:
                    break

            train_tasks.extend(selected)
            print(
                f"  [telecom] official_train={len(official_train_ids)} + "
                f"disjoint_full_extras={len(selected)} (from {len(candidates)} clean candidates "
                f"across {len(bucket_keys)} issue categories, max_extra_actions={max_extra_actions})"
            )
        except Exception as exc:
            print(
                f"[warn] Could not load telecom 'full' split ({exc}); "
                f"proceeding with {len(train_tasks)} official Telecom train tasks."
            )

    assert_no_holdout_leakage(train_tasks, out / "holdout_ids.json", domain="telecom")
    out_path = out / "telecom_train_augmented.json"
    _atomic_write_json(out_path, train_tasks)
    return out_path
