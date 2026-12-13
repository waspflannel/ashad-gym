"""Verify vendored Model 2 contracts and `model2_turns.jsonl`-based datasets."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from pydantic import ValidationError

from vendor import controls_cache
from vendor.actor import timescale
from vendor.actor.picker import options, situation
from vendor.logger import model2 as ashad_model2
from gym.review_csv import read_jsonl, resolve_jsonl_path

from .build_dataset import build_dataset, discover_run_dirs
from .schema import DecisionRow
from .state import render_state_text, render_turn_prompt

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "datasets" / "model2" / "fixture"
REQUIRED_ASHAD_MODEL2_SYMBOLS = (
    "build_candidates",
    "build_turn_payload",
    "canonicalize_action",
    "evaluate_progress",
    "extract_compact_state",
    "render_state_text",
)


def _verify_stats_file(
    stats_path: Path,
    train_rows: list[DecisionRow],
    val_rows: list[DecisionRow],
) -> list[str]:
    errors: list[str] = []
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    if stats.get("input_format") != "model2_turns":
        errors.append(f"stats.json input_format must be 'model2_turns', got {stats.get('input_format')!r}")
    if stats.get("run_overlap"):
        errors.append(f"stats.json reports non-empty run_overlap: {stats.get('run_overlap')}")
    if stats.get("train", {}).get("rows") != len(train_rows):
        errors.append(f"stats.json train.rows ({stats.get('train', {}).get('rows')}) != {len(train_rows)}")
    if stats.get("val", {}).get("rows") != len(val_rows):
        errors.append(f"stats.json val.rows ({stats.get('val', {}).get('rows')}) != {len(val_rows)}")

    by_source = stats.get("by_source")
    if not isinstance(by_source, dict) or not by_source:
        errors.append("stats.json missing non-empty by_source breakdown")
        return errors

    actual_train_src = Counter(r.source for r in train_rows)
    actual_val_src = Counter(r.source for r in val_rows)
    for src, info in by_source.items():
        total_turns = info.get("total_turns", -1)
        usable = info.get("usable_rows", -1)
        filt_sum = sum((info.get("filtered") or {}).values())
        if total_turns != usable + filt_sum:
            errors.append(f"stats.json by_source[{src!r}] total_turns ({total_turns}) != usable ({usable}) + filtered ({filt_sum})")
        if info.get("train_rows") != actual_train_src[src] or info.get("val_rows") != actual_val_src[src]:
            errors.append(f"stats.json by_source[{src!r}] split counts do not match dataset rows")
    for src in set(actual_train_src) | set(actual_val_src):
        if src not in by_source:
            errors.append(f"stats.json by_source missing source {src!r}")
    return errors


def _verify_raw_runs_rebuild(dataset_dir: Path, train_raw: list[dict], val_raw: list[dict]) -> list[str]:
    """Rebuild `dataset_dir/runs` via `build_dataset` and verify parity + `state_text` rendering."""
    runs_dir = dataset_dir / "runs"
    if not runs_dir.is_dir():
        if dataset_dir.resolve() == FIXTURE_DIR.resolve():
            return [f"Missing raw model2_turns.jsonl fixture runs directory: {runs_dir}"]
        return []

    errors: list[str] = []
    run_dirs = discover_run_dirs([runs_dir])
    if len(run_dirs) < 2:
        return [f"Expected at least 2 model2_turns.jsonl fixture runs under {runs_dir}, found {len(run_dirs)}"]

    for run_dir in run_dirs:
        records = read_jsonl(run_dir / "model2_turns.jsonl")
        for idx, rec in enumerate(records, 1):
            if rec.get("kind") == "model2_turn":
                expected_text = render_state_text(rec["state"])
                if rec.get("state_text") != expected_text:
                    errors.append(
                        f"{run_dir.name}/model2_turns.jsonl:{idx}: logged state_text differs from vendor.logger.model2.render_state_text"
                    )

    stats_path = dataset_dir / "stats.json"
    stats_cfg = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    val_ratio = float(stats_cfg.get("val_ratio", 0.20))
    seed = int(stats_cfg.get("seed", 42))

    with tempfile.TemporaryDirectory(prefix="ashad_m2_check_") as tmp:
        rebuilt_dir = Path(tmp)
        rebuilt_stats = build_dataset([runs_dir], rebuilt_dir, val_ratio=val_ratio, seed=seed)
        rebuilt_train = read_jsonl(rebuilt_dir / "train.jsonl")
        rebuilt_val = read_jsonl(rebuilt_dir / "val.jsonl")
        if rebuilt_train != train_raw:
            errors.append(f"Rebuilt train.jsonl from {runs_dir} does not match checked-in train.jsonl")
        if rebuilt_val != val_raw:
            errors.append(f"Rebuilt val.jsonl from {runs_dir} does not match checked-in val.jsonl")
        filtered = rebuilt_stats.get("filtered") or {}
        if filtered.get("out_of_world", 0) < 1:
            errors.append(f"Fixture runs under {runs_dir} did not exercise in_world==true filtering")
    return errors


def verify_model2_dataset(dataset_dir: Path = FIXTURE_DIR) -> int:
    """Validate vendored `logger/model2.py` symbols and one `model2_turns`-based Model 2 dataset."""
    missing = [name for name in REQUIRED_ASHAD_MODEL2_SYMBOLS if not hasattr(ashad_model2, name)]
    if (
        missing
        or not controls_cache.BRIDGE_ROLES
        or not timescale.BLOCK_KEYS
        or not hasattr(options, "action_groups")
        or not hasattr(situation, "screen_nodes")
    ):
        raise ValueError(f"Missing vendored ASHAD Model 2 symbols (logger.model2 missing={missing})")

    train_path = resolve_jsonl_path(dataset_dir / "train.jsonl")
    val_path = resolve_jsonl_path(dataset_dir / "val.jsonl")
    train_raw = read_jsonl(train_path)
    val_raw = read_jsonl(val_path)
    if not train_raw or not val_raw:
        raise ValueError(f"Both train.jsonl and val.jsonl must contain rows in {dataset_dir}")

    failures = 0
    seen_ids: set[str] = set()
    split_runs: dict[str, set[str]] = {"train": set(), "val": set()}
    validated: dict[str, list[DecisionRow]] = {"train": [], "val": []}

    for split_name, rows in (("train", train_raw), ("val", val_raw)):
        passed = 0
        for line_no, raw in enumerate(rows, 1):
            try:
                row = DecisionRow.model_validate(raw)
            except ValidationError as exc:
                errors = [
                    f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                    for err in exc.errors()
                ]
                print(f"model2 {split_name}.jsonl:{line_no}: {' | '.join(errors)}")
                failures += 1
                continue
            if row.id in seen_ids:
                print(f"model2 {split_name}.jsonl:{line_no}: duplicate row id {row.id!r}")
                failures += 1
                continue
            seen_ids.add(row.id)
            split_runs[split_name].add(row.run_id)

            expected_state_text = render_state_text(row.state)
            if row.state_text != expected_state_text:
                print(f"model2 {split_name}.jsonl:{line_no}: state_text does not match vendor.logger.model2.render_state_text")
                failures += 1
                continue

            prompt, spans = render_turn_prompt(row.state_text, row.candidates)
            if len(spans) != len(row.candidates) or any(
                s < 0 or e <= s or e > len(prompt) for s, e in spans
            ):
                print(f"model2 {split_name}.jsonl:{line_no}: invalid rendered candidate spans")
                failures += 1
                continue
            validated[split_name].append(row)
            passed += 1
        src_counts = Counter(r.source for r in validated[split_name])
        src_str = ", ".join(f"{k}={v}" for k, v in sorted(src_counts.items()))
        print(f"Model 2 {split_name}: {passed}/{len(rows)} passed ({len(split_runs[split_name])} runs; sources: {src_str})")

    overlap = sorted(split_runs["train"] & split_runs["val"])
    if overlap:
        print(f"Model 2 run-level split leakage between train and val: {overlap}")
        failures += 1

    stats_path = dataset_dir / "stats.json"
    if stats_path.is_file() and not failures:
        for err in _verify_stats_file(stats_path, validated["train"], validated["val"]):
            print(f"model2 stats.json: {err}")
            failures += 1

    if not failures:
        for err in _verify_raw_runs_rebuild(dataset_dir, train_raw, val_raw):
            print(f"model2 runs rebuild: {err}")
            failures += 1

    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=FIXTURE_DIR)
    args = parser.parse_args(argv)
    return verify_model2_dataset(args.dataset_dir)


if __name__ == "__main__":
    raise SystemExit(main())
