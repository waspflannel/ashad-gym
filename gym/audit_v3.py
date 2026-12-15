"""Hard quality gate for Model 1 v3 (df555005) batches.

Exits non-zero if ANY anti-regression, anti-shortcut, or anti-rubber-stamp invariant fails so
defective batches can NEVER be uploaded to Google Drive or merged into the training dataset.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .agronauts_catalog import load_agronauts_world
from .build_scenarios_v3 import BUCKET_WEIGHTS, load_default_holdout_hashes
from .review_csv import read_jsonl
from .schema import (
    COMPACT_BUNDLE_MAX_CHARS,
    COMPACT_BUNDLE_MAX_TASKS,
    ESCALATE_TOKEN,
    compact_bundle,
    make_chat_record,
    snapshot_dedup_key,
    validate_example,
)

BOILERPLATE_SUBSTRINGS = (
    "goal cannot be completed under current",
    "cannot be completed under current world",
    "impossible under current world",
)
EXPECTED_V3_BUCKETS = frozenset(name for name, _ in BUCKET_WEIGHTS)
REQUIRED_JUDGE_CHECKS = (
    "goal_fidelity",
    "world_state_awareness",
    "dag_and_math_correctness",
    "stage_playability",
    "escalation_accuracy",
)


def audit_judged(
    judged_paths: list[Path],
    *,
    exclude_paths: list[Path] | None = None,
    export_dir: Path | None = None,
    min_esc_pct: float = 4.0,
    max_esc_pct: float = 11.0,
    max_unexpected_esc_pct: float = 1.5,
    min_complex_ratio: float = 0.015,
    check_gate1_sample: int = 1000,
) -> tuple[bool, dict, list[str]]:
    world = load_agronauts_world()
    blocked_hashes: set[str] = load_default_holdout_hashes()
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

    g1_passed = [r for r in rows if (r.get("schema_check") or {}).get("ok")]
    accepted = [
        r for r in g1_passed
        if (r.get("judge_check") or {}).get("ok")
    ]
    n_g1 = len(g1_passed)
    n_acc = len(accepted)
    failures: list[str] = []
    if n_acc == 0:
        return False, {"total_rows": len(rows), "gate1_passed": n_g1, "accepted_rows": 0}, ["0 accepted rows"]

    esc_total = 0
    unexpected_esc = 0
    boilerplate_esc = 0
    short_esc_reason = 0
    empty_recipes = 0
    missing_bridge_cold = 0
    rocket_closebutton = 0
    berry_quota = 0
    holdout_overlap = 0
    complex_12plus = 0
    max_tasks = 0
    max_chars = 0
    bad_judge_meta = 0
    reasons = Counter()
    esc_reasons = Counter()
    judge_summaries = Counter()
    buckets = Counter()
    modes = Counter()
    difficulties = Counter()
    player_classes = Counter()
    seen_hashes: set[str] = set()
    g1_recheck_fail = 0

    step = max(1, n_acc // max(1, check_gate1_sample))
    for idx, r in enumerate(accepted):
        buckets[r.get("category", "?")] += 1
        snap = r["snapshot"]
        modes[str(snap.get("mode") or "?")] += 1
        w = snap.get("world") or {}
        difficulties[str(w.get("difficulty") or "?")] += 1
        for pl in snap.get("players") or ():
            player_classes[str(pl.get("player_class") or "?")] += 1

        h = snapshot_dedup_key(snap)
        seen_hashes.add(h)
        if h in blocked_hashes:
            holdout_overlap += 1
        if not (w.get("unlocked_recipes") or []):
            empty_recipes += 1
        if r.get("category") in ("b1_cold_start", "b2_station_craft") and snap["players"][0].get("inventory", {}).get("bridge", 0) == 0:
            missing_bridge_cold += 1

        jc = r.get("judge_check") or {}
        jchecks = jc.get("checks") or {}
        jsum = str(jc.get("summary") or "").strip()
        if (
            jc.get("skipped") is not False
            or jc.get("verdict") != "pass"
            or any(jchecks.get(k) is not True for k in REQUIRED_JUDGE_CHECKS)
            or len(jsum) < 10
        ):
            bad_judge_meta += 1
        else:
            judge_summaries[jsum.casefold()] += 1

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
            if len(ereason) < 12:
                short_esc_reason += 1
            if any(sub in ereason for sub in BOILERPLATE_SUBSTRINGS):
                boilerplate_esc += 1
            if ereason:
                esc_reasons[ereason] += 1
        else:
            compact_ps = json.dumps(compact_bundle(plan), ensure_ascii=False, separators=(",", ":"))
            ps = compact_ps
            max_chars = max(max_chars, len(compact_ps))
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
    g2_pass_pct = round(100.0 * n_acc / max(1, n_g1), 2)
    bundles = n_acc - esc_total
    complex_pct = round(100.0 * complex_12plus / max(1, bundles), 2)
    top_reason, top_reason_cnt = (reasons.most_common(1)[0] if reasons else ("", 0))
    top_reason_pct = round(100.0 * top_reason_cnt / max(1, bundles), 2)
    top_esc, top_esc_cnt = (esc_reasons.most_common(1)[0] if esc_reasons else ("", 0))
    top_esc_pct = round(100.0 * top_esc_cnt / max(1, esc_total), 2)
    top_jsum, top_jsum_cnt = (judge_summaries.most_common(1)[0] if judge_summaries else ("", 0))
    top_jsum_pct = round(100.0 * top_jsum_cnt / max(1, n_acc), 2)
    team_pct = round(100.0 * modes.get("team", 0) / n_acc, 2)
    non_easy_pct = round(100.0 * sum(v for k, v in difficulties.items() if k in ("medium", "hard", "hardcore")) / n_acc, 2)
    total_players = sum(player_classes.values()) or 1
    non_merchant_pct = round(100.0 * sum(v for k, v in player_classes.items() if k in ("farmer", "tinkerer", "nutritionist", "angler")) / total_players, 2)
    unique_pct = round(100.0 * len(seen_hashes) / n_acc, 2)

    if not (min_esc_pct <= esc_pct <= max_esc_pct):
        failures.append(f"escalation_pct={esc_pct}% outside [{min_esc_pct}%, {max_esc_pct}%]")
    if unexp_esc_pct > max_unexpected_esc_pct:
        failures.append(f"unexpected_esc={unexpected_esc} ({unexp_esc_pct}%) > {max_unexpected_esc_pct}%")
    if boilerplate_esc > 0:
        failures.append(f"boilerplate script escalation detected ({boilerplate_esc} rows)")
    if short_esc_reason > 0:
        failures.append(f"missing/too-short escalation_reason in {short_esc_reason} rows")
    if esc_total >= 10 and top_esc_pct > 30.0:
        failures.append(f"templated escalation_reason repetition: {top_esc!r} accounts for {top_esc_pct}% of escalations")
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
    if max_chars > COMPACT_BUNDLE_MAX_CHARS:
        failures.append(f"max_bundle_chars={max_chars} exceeds COMPACT_BUNDLE_MAX_CHARS={COMPACT_BUNDLE_MAX_CHARS}")
    if max_tasks > COMPACT_BUNDLE_MAX_TASKS:
        failures.append(f"max_tasks={max_tasks} exceeds COMPACT_BUNDLE_MAX_TASKS={COMPACT_BUNDLE_MAX_TASKS}")
    if bad_judge_meta > 0:
        failures.append(f"missing/invalid judge_check metadata in {bad_judge_meta} accepted rows")
    if n_acc >= 100 and top_jsum_pct > 15.0:
        failures.append(f"rubber-stamp/copy-pasted judge summary: {top_jsum!r} accounts for {top_jsum_pct}% of accepted rows")
    if n_g1 >= 200 and g2_pass_pct >= 99.5:
        failures.append(f"suspicious rubber-stamp Gate 2 pass rate: {n_acc}/{n_g1} ({g2_pass_pct}% >= 99.5%)")
    if bundles >= 200 and (complex_12plus / max(1, bundles)) < min_complex_ratio:
        failures.append(f"too few 12+-task bundles: {complex_12plus}/{bundles} ({complex_pct}% < {min_complex_ratio*100:.1f}%)")
    if bundles >= 100 and top_reason_pct > 20.0:
        failures.append(f"robotic/templated reason repetition: {top_reason!r} accounts for {top_reason_pct}% of bundles")
    if n_acc >= 200:
        missing_buckets = sorted(EXPECTED_V3_BUCKETS - set(buckets.keys()))
        if missing_buckets:
            failures.append(f"missing v3 buckets: {missing_buckets}")
        if team_pct < 5.0:
            failures.append(f"too few 2P team rows: {team_pct}% < 5.0%")
        if non_easy_pct < 20.0:
            failures.append(f"too few non-easy difficulties: {non_easy_pct}% < 20.0% (did you run old v2 build_scenarios?)")
        if non_merchant_pct < 20.0:
            failures.append(f"too few non-merchant player classes: {non_merchant_pct}% < 20.0%")
        if unique_pct < 98.0:
            failures.append(f"too many duplicate snapshots inside batch: {len(seen_hashes)}/{n_acc} ({unique_pct}% < 98.0%)")

    export_check = None
    if export_dir is not None:
        stats_path = export_dir / "stats.json"
        if not stats_path.is_file():
            failures.append(f"missing export stats.json at {stats_path}")
        else:
            st = json.loads(stats_path.read_text(encoding="utf-8"))
            if st.get("train_val_snapshot_overlap") != 0:
                failures.append(f"export train_val_snapshot_overlap={st.get('train_val_snapshot_overlap')} != 0")
            dropped_g1 = st.get("dropped_gate1_rows") or []
            dropped_g1_cnt = len(dropped_g1) if isinstance(dropped_g1, list) else int(dropped_g1)
            if dropped_g1_cnt > 0:
                failures.append(f"export dropped_gate1_rows={dropped_g1_cnt} > 0")
            export_check = {
                "train_rows": (st.get("train") or {}).get("rows"),
                "val_rows": (st.get("val") or {}).get("rows"),
                "train_val_snapshot_overlap": st.get("train_val_snapshot_overlap"),
            }

    report = {
        "total_rows": len(rows),
        "gate1_passed": n_g1,
        "accepted_rows": n_acc,
        "gate2_pass_pct": g2_pass_pct,
        "unique_snapshots": len(seen_hashes),
        "unique_pct": unique_pct,
        "bundles": bundles,
        "escalations": esc_total,
        "escalation_pct": esc_pct,
        "unexpected_escalations": unexpected_esc,
        "unexpected_esc_pct": unexp_esc_pct,
        "boilerplate_escalations": boilerplate_esc,
        "short_escalation_reasons": short_esc_reason,
        "empty_unlocked_recipes": empty_recipes,
        "missing_bridge_b1_b2": missing_bridge_cold,
        "rocket_ship_closebutton": rocket_closebutton,
        "berry_only_first_quota": berry_quota,
        "holdout_overlap": holdout_overlap,
        "gate1_sample_failures": g1_recheck_fail,
        "bad_judge_meta": bad_judge_meta,
        "complex_12plus_bundles": complex_12plus,
        "complex_12plus_pct": complex_pct,
        "max_tasks": max_tasks,
        "max_bundle_chars": max_chars,
        "team_pct": team_pct,
        "non_easy_difficulty_pct": non_easy_pct,
        "non_merchant_class_pct": non_merchant_pct,
        "top_reason": {"text": top_reason[:80], "count": top_reason_cnt, "pct": top_reason_pct},
        "top_escalation_reason": {"text": top_esc[:80], "count": top_esc_cnt, "pct": top_esc_pct},
        "top_judge_summary": {"text": top_jsum[:80], "count": top_jsum_cnt, "pct": top_jsum_pct},
        "buckets": dict(sorted(buckets.items())),
        "modes": dict(sorted(modes.items())),
        "difficulties": dict(sorted(difficulties.items())),
        "export_check": export_check,
        "passed": len(failures) == 0,
        "failures": failures,
    }
    return len(failures) == 0, report, failures


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--judged", type=Path, nargs="+", required=True)
    p.add_argument("--exclude-jsonl", type=Path, nargs="*", default=[])
    p.add_argument("--export-dir", type=Path, default=None, help="Optional export directory to verify stats.json invariants.")
    p.add_argument("--min-esc-pct", type=float, default=4.0)
    p.add_argument("--max-esc-pct", type=float, default=11.0)
    args = p.parse_args(argv)
    ok, report, failures = audit_judged(
        args.judged,
        exclude_paths=args.exclude_jsonl,
        export_dir=args.export_dir,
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
