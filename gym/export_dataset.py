"""Stage 4 of Model 1 V2 Data Pipeline: compile double-validated rows into train/val JSONL.

Takes one or more `judged.jsonl` files from Stage 3, keeps ONLY rows that passed BOTH:
  - Gate 1 (`schema_check.ok == True` + live re-validation via `gym/schema.py`)
  - Gate 2 (`judge_check.ok == True` from the semantic LLM judge)

Deduplicates, performs a zero-leakage stratified group split across target families, and writes:
  - `train.jsonl`        (Qwen3 chat-messages format for `gym/train_model1.py`)
  - `val.jsonl`          (held-out Qwen3 chat-messages format)
  - `val_meta.jsonl`     (held-out rows with metadata for `eval_model1.py`)
  - `review_accepted.csv` (readable spreadsheet of all accepted examples)
  - `stats.json`
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from vendor.model1 import ESCALATE_TOKEN
from .agronauts_catalog import AgronautsWorld, load_agronauts_world
from .review_csv import (
    read_jsonl,
    resolve_jsonl_path,
    write_json,
    write_jsonl,
    write_review_csv,
)
from .schema import (
    extract_holdout_groups,
    make_chat_record,
    validate_example,
)


def _dedup_key(snapshot: dict) -> str:
    norm_goal = re.sub(r"\s+", " ", str(snapshot.get("goal") or "").strip().casefold())
    snap_copy = {**snapshot, "goal": norm_goal}
    raw = json.dumps(snap_copy, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _stratified_group_split(
    items: list[tuple[dict, dict, set[str]]],
    *,
    val_ratio: float,
    seed: int,
) -> tuple[list[tuple[dict, dict, set[str]]], list[tuple[dict, dict, set[str]]], list[str]]:
    """Split `(row, chat_record, groups)` with strict zero target-group overlap between train & val.

    Uses connected components over multi-target rows so no shared target group can leak across splits.
    """
    rng = random.Random(seed + 1009)

    # Union-Find over holdout groups so multi-goal rows stay atomic
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    item_keys: list[str] = []
    comp_cats: dict[str, str] = {}
    for row, _, groups in items:
        glist = sorted(groups) or [row.get("holdout_group") or row["id"]]
        for g in glist:
            parent.setdefault(g, g)
        for g in glist[1:]:
            union(glist[0], g)
        item_keys.append(glist[0])

    # Map each component root to its primary category
    for (row, _, _), rep in zip(items, item_keys):
        root = find(rep)
        cat = row.get("category") or "other"
        prev = comp_cats.get(root)
        if prev is None or prev in ("multi_goal", "multiplayer_transfer"):
            comp_cats[root] = cat

    by_cat: dict[str, list[str]] = {}
    for root, cat in sorted(comp_cats.items()):
        by_cat.setdefault(cat, []).append(root)

    val_roots: set[str] = set()
    for _, roots in sorted(by_cat.items()):
        if len(roots) < 2:
            continue
        rng.shuffle(roots)
        n_hold = max(1, round(len(roots) * val_ratio))
        if n_hold >= len(roots):
            n_hold = len(roots) - 1
        val_roots.update(roots[:n_hold])

    train_items, val_items = [], []
    val_groups: set[str] = set()
    for item, rep in zip(items, item_keys):
        if find(rep) in val_roots:
            val_items.append(item)
            val_groups |= item[2]
        else:
            train_items.append(item)
    return train_items, val_items, sorted(val_groups)


def _summarize(items: list[tuple[dict, dict, set[str]]]) -> dict:
    cats = Counter(r.get("category", "unknown") for r, _, _ in items)
    modes = Counter((r.get("snapshot") or {}).get("mode", "unknown") for r, _, _ in items)
    escs = sum(1 for r, _, _ in items if r.get("plan") == ESCALATE_TOKEN)
    u_chars = [len(rec["messages"][1]["content"]) for _, rec, _ in items]
    a_chars = [len(rec["messages"][2]["content"]) for _, rec, _ in items]
    return {
        "rows": len(items),
        "categories": dict(sorted(cats.items())),
        "modes": dict(sorted(modes.items())),
        "escalations": escs,
        "escalation_pct": round(100.0 * escs / len(items), 2) if items else 0.0,
        "avg_user_chars": round(sum(u_chars) / len(u_chars), 1) if u_chars else 0.0,
        "avg_assistant_chars": round(sum(a_chars) / len(a_chars), 1) if a_chars else 0.0,
        "max_assistant_chars": max(a_chars) if a_chars else 0,
    }


def export_dataset(
    judged_paths: list[Path],
    output_dir: Path,
    world: AgronautsWorld,
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict:
    raw_rows: list[dict] = []
    for p in judged_paths:
        resolved = resolve_jsonl_path(p)
        if not resolved.is_file():
            raise FileNotFoundError(f"Judged file not found: {p}")
        raw_rows.extend(read_jsonl(resolved))
    if not raw_rows:
        raise FileNotFoundError(f"No rows found in {[str(p) for p in judged_paths]}")

    accepted: list[tuple[dict, dict, set[str]]] = []
    seen_keys: set[str] = set()
    skipped = Counter()

    for row in raw_rows:
        s_ok = bool((row.get("schema_check") or {}).get("ok"))
        j_ok = bool((row.get("judge_check") or {}).get("ok"))
        if not s_ok:
            skipped["failed_gate1_schema"] += 1
            continue
        if not j_ok:
            skipped["failed_gate2_judge"] += 1
            continue

        snapshot = row.get("snapshot")
        plan = row.get("plan")
        if not isinstance(snapshot, dict) or plan is None:
            skipped["missing_snapshot_or_plan"] += 1
            continue

        dkey = _dedup_key(snapshot)
        if dkey in seen_keys:
            skipped["duplicate_snapshot"] += 1
            continue

        bundle = None if plan == ESCALATE_TOKEN else plan
        rec = make_chat_record(snapshot, bundle)
        ok, _, hall = validate_example(rec, world)
        if not ok or hall:
            skipped["failed_final_revalidation"] += 1
            continue

        seen_keys.add(dkey)
        if plan == ESCALATE_TOKEN and row.get("holdout_group"):
            groups = {str(row["holdout_group"])}
        else:
            groups = extract_holdout_groups(rec, world=world)
            if row.get("holdout_group"):
                groups.add(str(row["holdout_group"]))
        accepted.append((row, rec, groups))

    if not accepted:
        raise RuntimeError(f"Zero accepted rows to export (skipped={dict(skipped)})")

    train_items, val_items, held_out_groups = _stratified_group_split(
        accepted,
        val_ratio=val_ratio,
        seed=seed,
    )

    if not train_items or not val_items:
        raise ValueError("Holdout split needs more accepted rows across distinct target families")

    train_groups = set().union(*(g for _, _, g in train_items)) if train_items else set()
    val_groups = set().union(*(g for _, _, g in val_items)) if val_items else set()
    overlap = sorted(train_groups & val_groups)
    if overlap:
        raise RuntimeError(f"Holdout leakage detected between train and val: {overlap}")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "train.jsonl", (rec for _, rec, _ in train_items))
    write_jsonl(output_dir / "val.jsonl", (rec for _, rec, _ in val_items))
    write_jsonl(output_dir / "val_meta.jsonl", (row for row, _, _ in val_items))
    write_review_csv(output_dir / "review_accepted.csv", [row for row, _, _ in train_items + val_items])

    stats = {
        "sources": [str(p) for p in judged_paths],
        "total_input_rows": len(raw_rows),
        "accepted_rows": len(accepted),
        "skipped": dict(sorted(skipped.items())),
        "val_ratio": val_ratio,
        "seed": seed,
        "train_val_holdout_overlap": overlap,
        "held_out_groups_count": len(held_out_groups),
        "held_out_groups": held_out_groups,
        "train": _summarize(train_items),
        "val": _summarize(val_items),
    }
    write_json(output_dir / "stats.json", stats)
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 4: Export double-validated Model 1 V2 rows into train.jsonl & val.jsonl.")
    p.add_argument(
        "--judged",
        type=Path,
        nargs="+",
        default=[Path("work/judged.jsonl")],
        help="One or more judged.jsonl files from Stage 3.",
    )
    p.add_argument("--output-dir", type=Path, default=Path("work/export"), help="Output directory for train.jsonl, val.jsonl, stats.json.")
    p.add_argument("--val-ratio", type=float, default=0.15, help="Fraction of target families held out for val.jsonl (default: 0.15).")
    p.add_argument("--seed", type=int, default=42, help="Deterministic split seed.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    world = load_agronauts_world()
    stats = export_dataset(
        args.judged,
        args.output_dir,
        world,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(
        f"Exported {stats['train']['rows']} train + {stats['val']['rows']} val rows "
        f"(0 overlap, skipped={stats['skipped']}) -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
