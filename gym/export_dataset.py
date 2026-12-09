"""Stage 4 of Model 1 V2 Data Pipeline: compile double-validated rows into train/val JSONL.

Takes one or more `judged.jsonl` (or `.jsonl.txt` / `.jsonl.gz`) files from Stage 3, keeps ONLY rows that passed BOTH:
  - Gate 1 (`schema_check.ok == True` + live re-validation via `gym/schema.py`)
  - Gate 2 (`judge_check.ok == True` from the semantic LLM judge)

Deduplicates by canonical snapshot+goal hash, performs a deterministic row-level split stratified by
goal family (`category`) and player mode (`solo` vs `team`), and writes:
  - `train.jsonl` or `train.jsonl.gz`         (Qwen3 chat-messages format; gzipped over 7 MB)
  - `val.jsonl` or `val.jsonl.gz`             (held-out Qwen3 chat-messages format)
  - `val_meta.jsonl` or `val_meta.jsonl.gz`   (held-out rows with metadata for `eval_model1.py`)
  - `review_accepted.csv`                     (readable spreadsheet of all accepted examples)
  - `stats.json`                              (split breakdown, dropped rows, duplicates, output files)
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
import json
import math
from pathlib import Path
import random
import re

from vendor.model1 import ESCALATE_TOKEN
from .agronauts_catalog import AgronautsWorld, load_agronauts_world
from .pack_upload import GZIP_THRESHOLD_BYTES
from .review_csv import (
    read_jsonl,
    replace_jsonl_suffix,
    resolve_jsonl_path,
    write_json,
    write_jsonl,
    write_review_csv,
)
from .schema import (
    make_chat_record,
    snapshot_dedup_key as _dedup_key,
    validate_example,
)


SEED_PREFIX_RE = re.compile(r"^s\d+_")
PATH_SEED_RE = re.compile(r"(?:^|[^a-z0-9])(?:seed[_-]?|s)(\d+)(?:$|[^a-z0-9])", re.IGNORECASE)


def _infer_batch_seed(resolved: Path, rows: list[dict]) -> int | None:
    """Infer the batch seed from row metadata, sibling `scenarios_stats.json`, or file/folder name."""
    row_seeds = {r["seed"] for r in rows if type(r.get("seed")) is int}
    if len(row_seeds) == 1:
        return next(iter(row_seeds))
    stats_path = resolved.parent / "scenarios_stats.json"
    if stats_path.is_file():
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            if type(stats.get("seed")) is int:
                return stats["seed"]
        except (OSError, ValueError):
            pass
    stem = resolved.name
    for suffix in (".jsonl.gz", ".jsonl.txt", ".jsonl"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for part in (stem, resolved.parent.name):
        match = PATH_SEED_RE.search(part)
        if match:
            return int(match.group(1))
    return None


def _split_duplicate_id_segments(batch_rows: list[dict]) -> list[list[dict]]:
    """Split a pre-combined batch file into segments whenever a raw row ID repeats."""
    segments: list[list[dict]] = []
    current: list[dict] = []
    seen_in_segment: set[str] = set()
    for row_num, row in enumerate(batch_rows, 1):
        raw_id = str(row.get("id") or f"scn_{row_num:05d}")
        if raw_id in seen_in_segment:
            segments.append(current)
            current = []
            seen_in_segment = set()
        current.append(row)
        seen_in_segment.add(raw_id)
    if current:
        segments.append(current)
    return segments


def _qualify_row_id(row_id: str, prefix: str, *, force_prefix: bool = False) -> str:
    if not force_prefix and SEED_PREFIX_RE.match(row_id):
        return row_id
    return f"{prefix}_{row_id}"


def _load_and_qualify_batches(judged_paths: list[Path]) -> list[dict]:
    """Load one or more judged JSONL files and ensure unique row IDs across batches and sub-batches."""
    combined = len(judged_paths) > 1
    all_rows: list[dict] = []
    seen_ids: set[str] = set()
    used_prefixes: set[str] = set()

    for idx, path in enumerate(judged_paths, 1):
        resolved = resolve_jsonl_path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Judged file not found: {path}")
        batch_rows = read_jsonl(resolved)
        batch_seed = _infer_batch_seed(resolved, batch_rows)
        prefix = f"s{batch_seed}" if batch_seed is not None else f"b{idx}"
        if combined and prefix in used_prefixes:
            prefix = f"{prefix}_b{idx}"
        used_prefixes.add(prefix)

        segments = _split_duplicate_id_segments(batch_rows)
        multi_segment = len(segments) > 1

        for seg_idx, segment in enumerate(segments, 1):
            seg_prefix = f"{prefix}_p{seg_idx}" if multi_segment else prefix
            for row_num, row in enumerate(segment, 1):
                raw_id = str(row.get("id") or f"scn_{row_num:05d}")
                should_qualify = multi_segment or combined or batch_seed is not None
                new_id = (
                    _qualify_row_id(raw_id, seg_prefix, force_prefix=multi_segment)
                    if should_qualify
                    else raw_id
                )
                if new_id in seen_ids:
                    raise ValueError(
                        f"Duplicate row ID {new_id!r} while combining judged batches (source={resolved})"
                    )
                seen_ids.add(new_id)
                qualified = {**row, "id": new_id}
                if batch_seed is not None and "seed" not in qualified:
                    qualified["seed"] = batch_seed
                all_rows.append(qualified)
    return all_rows


def _player_mode(snapshot: dict | None) -> str:
    """Return canonical player mode (`solo` or `team`) from a planning snapshot."""
    snap = snapshot or {}
    mode = str(snap.get("mode") or "").strip().lower()
    if mode == "team" or int(snap.get("player_count") or 1) > 1:
        return "team"
    return "solo"


def _row_stratum(row: dict) -> tuple[str, str]:
    """Return the `(goal_family, player_mode)` stratification key for a row."""
    category = str(row.get("category") or "unknown")
    return category, _player_mode(row.get("snapshot"))


def _allocate_val_counts(strata_sizes: dict[tuple[str, str], int], val_ratio: float) -> dict[tuple[str, str], int]:
    """Allocate per-stratum val counts using largest-remainder apportionment.

    Guarantees every stratum with >= 2 rows contributes at least 1 row to val and keeps at least 1 row in train,
    while matching `round(total * val_ratio)` as closely as those bounds allow.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be strictly between 0 and 1, got {val_ratio}")

    total = sum(strata_sizes.values())
    target_val = max(1, min(total - 1, round(total * val_ratio))) if total >= 2 else 0

    alloc: dict[tuple[str, str], int] = {}
    ideals: dict[tuple[str, str], float] = {}
    for key in sorted(strata_sizes):
        n = strata_sizes[key]
        if n < 2:
            alloc[key] = 0
            ideals[key] = 0.0
            continue
        ideal = n * val_ratio
        ideals[key] = ideal
        alloc[key] = max(1, min(n - 1, math.floor(ideal)))

    current = sum(alloc.values())
    while current < target_val:
        candidates = [k for k, n in strata_sizes.items() if n >= 2 and alloc[k] < n - 1]
        if not candidates:
            break
        best = max(candidates, key=lambda k: (ideals[k] - alloc[k], strata_sizes[k], k))
        alloc[best] += 1
        current += 1

    while current > target_val:
        candidates = [k for k in strata_sizes if alloc[k] > 1]
        if not candidates:
            break
        worst = min(candidates, key=lambda k: (ideals[k] - alloc[k], -strata_sizes[k], k))
        alloc[worst] -= 1
        current -= 1

    return alloc


def _stratified_row_split(
    items: list[tuple[dict, dict]],
    *,
    val_ratio: float,
    seed: int,
) -> tuple[list[tuple[dict, dict]], list[tuple[dict, dict]]]:
    """Split `(row, chat_record)` rows deterministically, stratified by `(category, mode)`."""
    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[tuple[dict, dict]]] = {}
    for item in items:
        by_stratum.setdefault(_row_stratum(item[0]), []).append(item)

    alloc = _allocate_val_counts({k: len(v) for k, v in by_stratum.items()}, val_ratio)

    train_items: list[tuple[dict, dict]] = []
    val_items: list[tuple[dict, dict]] = []
    for key in sorted(by_stratum):
        bucket = sorted(by_stratum[key], key=lambda pair: str(pair[0]["id"]))
        rng.shuffle(bucket)
        n_val = alloc[key]
        val_items.extend(bucket[:n_val])
        train_items.extend(bucket[n_val:])

    # Shuffle splits deterministically so prefix slices (e.g. smoke eval val[:50]) cover all families.
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


def _summarize(items: list[tuple[dict, dict]]) -> dict:
    cats = Counter(str(r.get("category") or "unknown") for r, _ in items)
    modes = Counter(_player_mode(r.get("snapshot")) for r, _ in items)
    by_cat_mode = Counter(f"{cat}:{mode}" for cat, mode in (_row_stratum(r) for r, _ in items))
    escs = sum(1 for r, _ in items if r.get("plan") == ESCALATE_TOKEN)
    u_chars = [len(rec["messages"][1]["content"]) for _, rec in items]
    a_chars = [len(rec["messages"][2]["content"]) for _, rec in items]
    return {
        "rows": len(items),
        "categories": dict(sorted(cats.items())),
        "modes": dict(sorted(modes.items())),
        "by_category_mode": dict(sorted(by_cat_mode.items())),
        "escalations": escs,
        "escalation_pct": round(100.0 * escs / len(items), 2) if items else 0.0,
        "avg_user_chars": round(sum(u_chars) / len(u_chars), 1) if u_chars else 0.0,
        "avg_assistant_chars": round(sum(a_chars) / len(a_chars), 1) if a_chars else 0.0,
        "max_assistant_chars": max(a_chars) if a_chars else 0,
    }


def _write_jsonl_auto(
    base_path: Path,
    rows: Iterable[dict],
    *,
    gzip_threshold_bytes: int = GZIP_THRESHOLD_BYTES,
) -> Path:
    """Write `.jsonl.gz` when uncompressed payload exceeds `gzip_threshold_bytes`, else `.jsonl`.

    Removes the stale counterpart (`.jsonl` or `.jsonl.gz`) so readers using `resolve_jsonl_path`
    never silently pick up an outdated file.
    """
    row_list = list(rows)
    raw_bytes = sum(len((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")) for row in row_list)
    plain_path = replace_jsonl_suffix(base_path, ".jsonl")
    txt_path = replace_jsonl_suffix(base_path, ".jsonl.txt")
    gz_path = replace_jsonl_suffix(base_path, ".jsonl.gz")

    if raw_bytes > gzip_threshold_bytes:
        write_jsonl(gz_path, row_list)
        plain_path.unlink(missing_ok=True)
        txt_path.unlink(missing_ok=True)
        return gz_path

    write_jsonl(plain_path, row_list)
    txt_path.unlink(missing_ok=True)
    gz_path.unlink(missing_ok=True)
    return plain_path


def export_dataset(
    judged_paths: list[Path],
    output_dir: Path,
    world: AgronautsWorld,
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
    gzip_threshold_bytes: int = GZIP_THRESHOLD_BYTES,
) -> dict:
    raw_rows = _load_and_qualify_batches(judged_paths)
    if not raw_rows:
        raise FileNotFoundError(f"No rows found in {[str(p) for p in judged_paths]}")

    accepted: list[tuple[dict, dict]] = []
    seen_keys: dict[str, str] = {}
    skipped: Counter[str] = Counter()
    duplicates_removed: list[dict] = []
    dropped_gate1_rows: list[dict] = []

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
            duplicates_removed.append({
                "dropped_id": row["id"],
                "kept_id": seen_keys[dkey],
                "category": row.get("category") or "unknown",
                "goal": snapshot.get("goal") or "",
            })
            continue

        bundle = None if plan == ESCALATE_TOKEN else plan
        rec = make_chat_record(snapshot, bundle)
        ok, errs, hall = validate_example(rec, world)
        if not ok or hall:
            skipped["failed_final_revalidation"] += 1
            dropped_gate1_rows.append({
                "id": row["id"],
                "category": row.get("category") or "unknown",
                "errors": errs,
                "hallucinated_ids": hall,
            })
            continue

        seen_keys[dkey] = row["id"]
        accepted.append((row, rec))

    if not accepted:
        raise RuntimeError(f"Zero accepted rows to export (skipped={dict(skipped)})")

    train_items, val_items = _stratified_row_split(
        accepted,
        val_ratio=val_ratio,
        seed=seed,
    )

    if not train_items or not val_items:
        raise ValueError("Stratified row split needs at least 2 accepted rows within a stratum to populate train and val")

    train_ids = {r["id"] for r, _ in train_items}
    val_ids = {r["id"] for r, _ in val_items}
    if train_ids & val_ids:
        raise RuntimeError(f"Row ID overlap detected between train and val: {sorted(train_ids & val_ids)}")

    train_keys = {_dedup_key(r["snapshot"]) for r, _ in train_items}
    val_keys = {_dedup_key(r["snapshot"]) for r, _ in val_items}
    snap_overlap = len(train_keys & val_keys)
    if snap_overlap:
        raise RuntimeError(f"Snapshot overlap detected between train and val: {snap_overlap}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_files: dict[str, str] = {}
    if len(judged_paths) > 1:
        # Write combined judged file locally; run `python -m gym.pack_upload` before uploading to Drive.
        judged_out = _write_jsonl_auto(
            output_dir / "judged.jsonl",
            raw_rows,
            gzip_threshold_bytes=gzip_threshold_bytes,
        )
        output_files["judged"] = judged_out.name

    train_out = _write_jsonl_auto(
        output_dir / "train.jsonl",
        (rec for _, rec in train_items),
        gzip_threshold_bytes=gzip_threshold_bytes,
    )
    val_out = _write_jsonl_auto(
        output_dir / "val.jsonl",
        (rec for _, rec in val_items),
        gzip_threshold_bytes=gzip_threshold_bytes,
    )
    val_meta_out = _write_jsonl_auto(
        output_dir / "val_meta.jsonl",
        (row for row, _ in val_items),
        gzip_threshold_bytes=gzip_threshold_bytes,
    )
    review_path = output_dir / "review_accepted.csv"
    write_review_csv(review_path, sorted((row for row, _ in accepted), key=lambda r: str(r["id"])))

    output_files.update({
        "train": train_out.name,
        "val": val_out.name,
        "val_meta": val_meta_out.name,
        "review_accepted": review_path.name,
    })

    stats = {
        "sources": [str(p) for p in judged_paths],
        "total_input_rows": len(raw_rows),
        "accepted_rows": len(accepted),
        "skipped": dict(sorted(skipped.items())),
        "split_strategy": "stratified_row",
        "stratify_by": ["category", "mode"],
        "val_ratio": val_ratio,
        "actual_val_ratio": round(len(val_items) / len(accepted), 4),
        "seed": seed,
        "train_val_snapshot_overlap": snap_overlap,
        "output_files": output_files,
        "duplicates_removed": duplicates_removed,
        "dropped_gate1_rows": dropped_gate1_rows,
        "train": _summarize(train_items),
        "val": _summarize(val_items),
    }
    write_json(output_dir / "stats.json", stats)
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 4: Export double-validated Model 1 V2 rows into stratified train/val JSONL."
    )
    p.add_argument(
        "--judged",
        type=Path,
        nargs="+",
        default=[Path("work/judged.jsonl")],
        help="One or more judged.jsonl (or .jsonl.txt / .jsonl.gz) files from Stage 3.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("work/export"),
        help="Output directory for train, val, val_meta, review_accepted.csv, and stats.json.",
    )
    p.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Target validation fraction across stratified (category, mode) rows (default: 0.15).",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic split seed (default: 42).")
    p.add_argument(
        "--gzip-threshold-bytes",
        type=int,
        default=GZIP_THRESHOLD_BYTES,
        help=f"Write JSONL outputs as .jsonl.gz when uncompressed bytes exceed this threshold (default: {GZIP_THRESHOLD_BYTES}).",
    )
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
        gzip_threshold_bytes=args.gzip_threshold_bytes,
    )
    print(
        f"Exported {stats['train']['rows']} train + {stats['val']['rows']} val rows "
        f"({100 * stats['actual_val_ratio']:.2f}% val, stratified_row, 0 snapshot overlap, "
        f"skipped={stats['skipped']}) -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
