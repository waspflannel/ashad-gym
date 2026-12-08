"""Verify vendored contracts and checked-in datasets for Model 1 and Model 2."""
from pathlib import Path

from vendor import brain
from .agronauts_catalog import load_agronauts_world
from .fill_plans import TEACHER_OUTPUT_SCHEMA
from .judge_plans import JUDGE_OUTPUT_SCHEMA
from .model2.check import verify_model2_dataset
from .review_csv import read_jsonl
from .schema import ESCALATE_TOKEN, make_chat_record, snapshot_to_observations, validate_example

DATASET = Path(__file__).resolve().parents[1] / "datasets/model1/v2_colab_ready"


def main() -> int:
    world = load_agronauts_world()
    train = read_jsonl(DATASET / "train.jsonl")
    val = read_jsonl(DATASET / "val.jsonl")
    meta = read_jsonl(DATASET / "val_meta.jsonl")
    if not train or not val:
        raise ValueError("Both training and validation datasets must contain rows")
    if val != [
        make_chat_record(row["snapshot"], None if row["plan"] == ESCALATE_TOKEN else row["plan"])
        for row in meta
    ]:
        raise ValueError("val_meta.jsonl does not match val.jsonl")
    _, observations = snapshot_to_observations(meta[0]["snapshot"], world)
    if (
        not brain.gate_states(world.claims, next(iter(observations.values())))
        or not TEACHER_OUTPUT_SCHEMA["properties"]
        or not JUDGE_OUTPUT_SCHEMA["properties"]
    ):
        raise ValueError("Missing vendored brain gates or response schemas")
    print("Vendored ASHAD imports and Brain gates passed")

    failures = 0
    for split, rows in (("train", train), ("val", val)):
        passed = 0
        for number, row in enumerate(rows, 1):
            ok, errors, _ = validate_example(row, world)
            if ok:
                passed += 1
            else:
                print(f"{split}.jsonl:{number}: {' | '.join(errors)}")
        failures += len(rows) - passed
        print(f"Gate 1 {split}: {passed}/{len(rows)} passed")

    if verify_model2_dataset() != 0:
        failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
