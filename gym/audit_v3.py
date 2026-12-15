"""Hard quality gate for Model 1 v3 (df555005) batches.

Exits non-zero if ANY anti-regression or anti-shortcut invariant fails so defective
batches can NEVER be uploaded to Google Drive or merged into the training dataset.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .agronauts_catalog import load_agronauts_world
from .review_csv import read_jsonl
from .schema import ESCALATE_TOKEN, snapshot_dedup_key, validate_example, make_chat_record

BOILERPLATE_ESCALATION = "goal cannot be completed under current world state"


def audit_judged(
    judged_paths: list[Path],
    *,
    exclude_paths: list[Path] | None = None,
    min_esc_pct: float = 4.0,
    max_esc_pct: float = 11.0,
    max_unexpected_esc_pct: float = 1.5,
    min_complex_ratio: float = 0.015,
    check_gate1_sample: int = 200,
) -> tuple[bool, dict, list[str]]:
    world = load_agronauts_world()
    blocked_hashes: set[str] = set()
    for p in exclude_paths or ():
        if p.is_file():
            for rec in read_jsonl(p):
                if "messages" in rec:
                    blocked_hashes.add(snapshot_dedup_key(json.loads(rec["messages"][1]["content"])))
                elif "snapshot" in rec:
                    blocked_hashes.add(snapshot_dedup_key(rec["snapshot"]))

    rows = []
    for jp in judged_paths:
        rows.extend(read_jsonl(jp))

    accepted = [
        r for r in rows
        if (r.get("schema_check") or {}).get("ok") and (r.get("judge_check") or {}).get("ok")
    ]
    n_acc = len(accepted)
    failures: list[str] = []
    if n_acc == 0:
        return False, {"total": len(rows), "accepted": 0}, ["0 accepted rows"]

    esc_total = 0
    unexpected_esc = 0
    boilerplate_esc = 0
    empty_recipes = 0
    missing_bridge_cold = 0
    rocket_closebutton = 0
    berry_quota = 0
    holdout_overlap = 0
    complex_12plus = 0
    max_tasks = 0
    max_chars = 0
    reasons = Counter()
    buckets = Counter()
    g1_recheck_fail = 0

    step = max(1, n_acc // max(1, check_gate1_sample))
    for idx, r in enumerate(accepted):
        buckets[r.get("category", "?")] += 1
        snap = r["snapshot"]
        w = snap.get("world") or {}
        if snapshot_dedup_key(snap) in blocked_hashes:
            holdout_overlap += 1
        if not (w.get("unlocked_recipes") or []):
            empty_recipes += 1
        if r.get("category") in ("b1_cold_start", "b2_station_craft") and snap["players"][0].get("inventory", {}).get("bridge", 0) == 0:
            missing_bridge_cold += 1

        plan = r.get("plan")
        is_esc = (plan == ESCALATE_TOKEN or plan is None)
        if idx % step == 0:
            ok, errs, _ = validate_example(make_chat_record(snap, None if is_esc else plan), world)
            if not ok:
                g1_recheck_fail += 1

        if is_esc:
            esc_total += 1
            if not r.get("expect_escalate"):
                unexpected_esc += 1
            ereason = str((r.get("teacher") or {}).get("escalation_reason") or "").strip().casefold()
            if ereason == BOILERPLATE_ESCALATION:
                boilerplate_esc += 1
        else:
            ps = json.dumps(plan, ensure_ascii=False, separators=(",", ":"))
            max_chars = max(max_chars, len(ps))
            tasks = (plan.get("task_plan") or {}).get("add_tasks") or []
            tc = len(tasks)
            max_tasks = max(max_tasks, tc)
            if tc >= 12:
                complex_12plus += 1
            reasons[str((plan.get("task_plan") or {}).get("reason") or "").strip()] += 1
            if "closebutton" in ps.lower() and "rocket_ship" in ps.lower():
                rocket_closebutton += 1
            if "quota_complete" in ps or "first_quota" in ps:
                objs = " ".join(str(t.get("objective") or "") for t in tasks).casefold()
                if "berry" in objs and not any(
                    k in objs for k in ("baked", "mashed", "lasagna", "flatbread", "fish", "bass", "carp", "pike", "salmon", "catfish", "tilapia")
                ):
                    berry_quota += 1

    esc_pct = round(100.0 * esc_total / n_acc, 2)
    unexp_esc_pct = round(100.0 * unexpected_esc / n_acc, 2)
    bundles = n_acc - esc_total
    complex_pct = round(100.0 * complex_12plus / max(1, bundles), 2)
    top_reason, top_reason_cnt = (reasons.most_common(1)[0] if reasons else ("", 0))
    top_reason_pct = round(100.0 * top_reason_cnt / max(1, bundles), 2)

    if not (min_esc_pct <= esc_pct <= max_esc_pct):
        failures.append(f"escalation_pct={esc_pct}% outside [{min_esc_pct}%, {max_esc_pct}%]")
    if unexp_esc_pct > max_unexpected_esc_pct:
        failures.append(f"unexpected_esc={unexpected_esc} ({unexp_esc_pct}%) > {max_unexpected_esc_pct}%")
    if boilerplate_esc > 0:
        failures.append(f"boilerplate script escalation detected ({boilerplate_esc} rows)")
    if empty_recipes > 0:
        failures.append(f"empty unlocked_recipes in {empty_recipes} rows")
    if missing_bridge_cold > 0:
        failures.append(f"missing bridge in {missing_bridge_cold} B1/B2 rows")
    if rocket_closebutton > 0:
        failures.append(f"rocket_ship+closebutton defect in {rocket_closebutton} rows")
    if berry_quota > 0:
        failures.append(f"berry-only first_quota defect in {berry_quota} rows")
    if holdout_overlap > 0:
        failures.append(f"holdout overlap in {holdout_overlap} rows")
    if g1_recheck_fail > 0:
        failures.append(f"Gate 1 re-check failed on {g1_recheck_fail} sampled accepted rows")
    if bundles >= 200 and (complex_12plus / max(1, bundles)) < min_complex_ratio:
        failures.append(f"too few 12+-task bundles: {complex_12plus}/{bundles} ({complex_pct}% < {min_complex_ratio*100:.1f}%)")
    if bundles >= 100 and top_reason_pct > 20.0:
        failures.append(f"robotic/templated reason repetition: {top_reason!r} accounts for {top_reason_pct}% of bundles")

    report = {
        "total_rows": len(rows),
        "accepted_rows": n_acc,
        "bundles": bundles,
        "escalations": esc_total,
        "escalation_pct": esc_pct,
        "unexpected_escalations": unexpected_esc,
        "unexpected_esc_pct": unexp_esc_pct,
        "boilerplate_escalations": boilerplate_esc,
        "empty_unlocked_recipes": empty_recipes,
        "missing_bridge_b1_b2": missing_bridge_cold,
        "rocket_ship_closebutton": rocket_closebutton,
        "berry_only_first_quota": berry_quota,
        "holdout_overlap": holdout_overlap,
        "gate1_sample_failures": g1_recheck_fail,
        "complex_12plus_bundles": complex_12plus,
        "complex_12plus_pct": complex_pct,
        "max_tasks": max_tasks,
        "max_bundle_chars": max_chars,
        "top_reason": {"text": top_reason[:80], "count": top_reason_cnt, "pct": top_reason_pct},
        "buckets": dict(sorted(buckets.items())),
        "passed": len(failures) == 0,
        "failures": failures,
    }
    return len(failures) == 0, report, failures


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--judged", type=Path, nargs="+", required=True)
    p.add_argument("--exclude-jsonl", type=Path, nargs="*", default=[])
    p.add_argument("--min-esc-pct", type=float, default=4.0)
    p.add_argument("--max-esc-pct", type=float, default=11.0)
    args = p.parse_args(argv)
    ok, report, failures = audit_judged(
        args.judged,
        exclude_paths=args.exclude_jsonl,
        min_esc_pct=args.min_esc_pct,
        max_esc_pct=args.max_esc_pct,
    )
    print(json.dumps(report, indent=2))
    if not ok:
        print("AUDIT FAILED:", "; ".join(failures))
        return 1
    print("AUDIT PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
