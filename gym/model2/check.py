"""Verify vendored Model 2 contracts and Model 2 datasets (default: checked-in fixture)."""
from __future__ import annotations

import argparse
from pathlib import Path

from pydantic import ValidationError

from vendor import ai, controls_cache
from vendor.actor import timescale
from vendor.actor.picker import options, situation
from gym.review_csv import read_jsonl, resolve_jsonl_path

from .schema import DecisionRow
from .state import render_turn_prompt

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "datasets" / "model2" / "fixture"


def verify_model2_dataset(dataset_dir: Path = FIXTURE_DIR) -> int:
    """Validate vendored Model 2 picker modules and one Model 2 dataset directory."""
    if (
        not controls_cache.BRIDGE_ROLES
        or not timescale.BLOCK_KEYS
        or not ai.SKIP_STATE
        or not hasattr(options, "action_groups")
        or not hasattr(situation, "identity")
    ):
        raise ValueError("Missing vendored ASHAD Model 2 picker or timescale symbols")

    train_path = resolve_jsonl_path(dataset_dir / "train.jsonl")
    val_path = resolve_jsonl_path(dataset_dir / "val.jsonl")
    train = read_jsonl(train_path)
    val = read_jsonl(val_path)
    if not train or not val:
        raise ValueError(f"Both train.jsonl and val.jsonl must contain rows in {dataset_dir}")

    failures = 0
    seen_ids: set[str] = set()
    split_runs: dict[str, set[str]] = {"train": set(), "val": set()}

    for split_name, rows in (("train", train), ("val", val)):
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

            prompt, spans = render_turn_prompt(row.state_text, row.candidates)
            if len(spans) != len(row.candidates) or any(
                s < 0 or e <= s or e > len(prompt) for s, e in spans
            ):
                print(f"model2 {split_name}.jsonl:{line_no}: invalid rendered candidate spans")
                failures += 1
                continue
            passed += 1
        print(f"Model 2 {split_name}: {passed}/{len(rows)} passed ({len(split_runs[split_name])} runs)")

    overlap = sorted(split_runs["train"] & split_runs["val"])
    if overlap:
        print(f"Model 2 run-level split leakage between train and val: {overlap}")
        failures += 1

    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=FIXTURE_DIR)
    args = parser.parse_args(argv)
    return verify_model2_dataset(args.dataset_dir)


if __name__ == "__main__":
    raise SystemExit(main())
