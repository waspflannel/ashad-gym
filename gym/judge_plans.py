"""Prepare independent judge requests and apply the strict Gate 2 rubric."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError

from vendor.actor import agenda
from vendor.adapter.agronauts import PLANNING_NOTES, TRANSFER_NOTES
from .agronauts_catalog import AgronautsWorld, load_agronauts_world
from .catalog_context import build_scenario_catalog_context
from .llm_client import read_responses, rows_by_id, write_requests
from .review_csv import write_jsonl, write_review_csv


class RubricChecks(agenda.Contract):
    goal_fidelity: bool
    world_state_awareness: bool
    dag_and_math_correctness: bool
    stage_playability: bool
    escalation_accuracy: bool


class JudgeVerdict(agenda.Contract):
    verdict: Literal["pass", "fail"]
    checks: RubricChecks
    defects: list[str] = Field(default_factory=list, max_length=10)
    summary: str = Field(min_length=1, max_length=400)


JUDGE_OUTPUT_SCHEMA = JudgeVerdict.model_json_schema()

JUDGE_SYSTEM_PROMPT = (
    "You are a strict QA reviewer validating training data for ASHAD Model #1 (Agronauts Game-Expert Brain + Planner).\n"
    "You receive:\n"
    "  - `snapshot`: the exact live game state and operator goal\n"
    "  - `candidate_plan`: either '<|escalate|>' or a JSON bundle `{goal_spec, task_plan, stage_plans}`\n"
    "  - `catalog_facts`: exact ground-truth Agronauts recipes, ingredients, stations, drops, crops, saplings, shops, "
    "buildings, quests, islands, and tools.\n\n"
    "Be STRICT. A mediocre, sloppy, or subtly broken plan MUST FAIL so it never poisons the training set.\n"
    "Grade all 5 boolean checks:\n"
    "1. `goal_fidelity`: Do `goal_spec.predicates` and `transfers` accurately and completely represent the operator's "
    "goal (exact items, quantities, buildings, crops, quests, islands, player scopes, transfer direction)? No missing "
    "outcomes, no wrong counts, no intermediate ingredients wrongly listed as terminal predicates.\n"
    "2. `world_state_awareness`: Does the plan respect `snapshot`? Must NOT redo already-completed work (stations "
    "already in `placed_stations`, items already in inventory/containers, farm tiles already tilled/planted/watered/ripe, "
    "or `world.gates` already `true`). If a `gate:<name>` task is added, its `completion` must match "
    "`catalog_facts.gate_checks[gate]`. If a needed tool, seed, sapling, or bridge is in `inventory` but NOT in "
    "`hotbar`, the stage plan must move it to the hotbar before `select`. Must respect where resources actually exist in `resource_map`.\n"
    "3. `dag_and_math_correctness`: Do recipes, stations, crops/seeds, saplings, mills, and shops match `catalog_facts`? "
    "Are shared raw-material demands summed accurately across branches (not undercounted)? Are stations built before "
    "crafting, bridges held/crafted before crossing water, topological dependencies valid, and transfer giver prereqs "
    "wired onto `xfer_<id>_give`?\n"
    "4. `stage_playability`: Are `stage_plans` genuinely executable in Agronauts? Valid controls and selectors "
    "(`kind=`, `scene=`, `panel=`, `item_id=`), saplings planted on untilled ground (no till/water), seed crops properly "
    "tilled/planted/watered/waited/harvested, transfers using rendezvous + hotbar `drop` (never chests), no chopping "
    "bushes/fruit trees, no water-walking, and non-direct stages covered by `stage_plans`.\n"
    "5. `escalation_accuracy`: If `candidate_plan` is '<|escalate|>', is the goal genuinely impossible, locked with no "
    "unlock path, depleted/stranded with no bridge route, player-count mismatched, unknown item, unaffordable with no "
    "sellables, or genuinely ambiguous? If `candidate_plan` is a bundle, is the goal actually feasible from `snapshot` "
    "(i.e., should NOT have escalated)?\n\n"
    "Set `verdict='pass'` ONLY if ALL 5 checks are true and there are ZERO defects. Otherwise set `verdict='fail'` "
    "and list each concrete defect concisely in `defects`.\n\n"
    "AGRONAUTS PLANNING NOTES:\n"
    f"{PLANNING_NOTES}\n\n"
    "AGRONAUTS TRANSFER NOTES:\n"
    f"{TRANSFER_NOTES}\n"
)



def judge_payload(row: dict, world: AgronautsWorld) -> dict:
    return {
        "snapshot": row["snapshot"],
        "candidate_plan": row["plan"],
        "catalog_facts": build_scenario_catalog_context(
            row["snapshot"], world,
            target_items=row.get("target_items"),
            target_buildings=row.get("target_buildings"),
            target_quests=row.get("target_quests"),
        ),
    }


def judge_check(raw: dict) -> dict:
    verdict = JudgeVerdict.model_validate(raw)
    checks = verdict.checks.model_dump()
    passed = verdict.verdict == "pass" and all(checks.values()) and not verdict.defects
    defects = verdict.defects or [f"Failed rubric check: {key}" for key, ok in checks.items() if not ok]
    return {
        "ok": passed,
        "skipped": False,
        "verdict": "pass" if passed else "fail",
        "checks": checks,
        "defects": defects,
        "summary": verdict.summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--judged", type=Path)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--requests", type=Path, help="Write requests for Gate 1 passes only.")
    command.add_argument("--responses", type=Path, help="Read independent judge responses and apply Gate 2.")
    args = parser.parse_args()
    if args.responses and not args.judged:
        parser.error("--responses requires --judged")
    plans = rows_by_id(args.plans)
    if not plans:
        parser.error("plans file is empty")
    eligible = {row_id: row for row_id, row in plans.items() if row["schema_check"]["ok"]}
    world = load_agronauts_world()
    requests = {row_id: judge_payload(row, world) for row_id, row in eligible.items()}
    if args.requests:
        write_requests(args.requests, JUDGE_SYSTEM_PROMPT, JUDGE_OUTPUT_SCHEMA, requests)
        return 0
    responses = read_responses(args.responses, requests)
    skipped = {
        "ok": False, "skipped": True, "verdict": "fail", "checks": None,
        "defects": ["Skipped: failed Gate 1 schema validation."],
        "summary": "Skipped Gate 2 because Gate 1 schema validation failed.",
    }
    judged = []
    for row_id, row in plans.items():
        try:
            check = judge_check(responses[row_id]) if row_id in eligible else skipped
        except ValidationError as exc:
            raise ValueError(f"Invalid judge response for {row_id}: {exc}") from exc
        judged.append({**row, "judge_check": check})
    write_jsonl(args.judged, judged)
    write_review_csv(args.judged.with_suffix(".csv"), judged)
    passed = sum(row["judge_check"]["ok"] for row in judged)
    print(f"Gate 2: {passed}/{len(eligible)} passed, {len(plans) - len(eligible)} skipped -> {args.judged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
