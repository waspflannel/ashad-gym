"""Prepare independent judge requests, run re-judging, and apply the strict Gate 2 rubric."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Literal

from pydantic import Field, ValidationError, field_validator

from vendor.actor import agenda
from vendor.adapter.agronauts import PLANNING_NOTES, TRANSFER_NOTES
from vendor.model1 import ESCALATE_TOKEN
from .agronauts_catalog import AgronautsWorld, load_agronauts_world
from .catalog_context import build_scenario_catalog_context
from .llm_client import read_responses, rows_by_id, write_requests
from .review_csv import replace_jsonl_suffix, resolve_jsonl_path, write_jsonl, write_review_csv
from .schema import validate_bundle

DEFECT_CODE_RE = re.compile(r"^\[(GF-0[1-3]|WS-0[1-5]|DM-0[1-6]|SP-0[1-7]|EA-0[1-2])\]\s+\S")

JUDGE_CHECKLIST = (
    "MANDATORY DEFECT CHECKLIST (cite the exact `[CODE]` for EVERY defect in `defects`):\n"
    "1. `goal_fidelity`:\n"
    "   - `[GF-01]` Missing, extra, or wrong-quantity terminal predicates in `goal_spec.predicates`, or wrong `scope`/`player`.\n"
    "   - `[GF-02]` Intermediate consumed ingredients or sub-steps wrongly listed as terminal predicates.\n"
    "   - `[GF-03]` Missing, reversed, or wrong-quantity `TransferRequirement` (or substituting self-gather for a transfer).\n"
    "2. `world_state_awareness`:\n"
    "   - `[WS-01]` Redoing already-completed work from `snapshot` (placed stations, held/container items, farm state, unlocked recipes/islands, or `world.gates` already `true`).\n"
    "   - `[WS-02]` Step, subgoal, or task whose `completion` check is ALREADY true before the step runs (e.g. `item_count` for a backpack-to-hotbar swap when already in `inventory`, `ui_visible(...) == false` before opening UI, or `player_on_island` when already there).\n"
    "   - `[WS-03]` Missing backpack-to-hotbar move before `select` when a needed tool, seed, sapling, or bridge is in `inventory` but NOT in `hotbar`.\n"
    "   - `[WS-04]` Ignoring island spawners / depletion: gathering on an island that has neither `resource_map` nodes nor an active `spawner_items_by_island` entry (or failing to bridge to an island that has it). NOTE: do NOT reject gathering above `t=0` `resource_map` on an island with an active spawner (unless `world.spawners_disabled == true`), or Meadow clay digging with `worn_hoe`, or regrowing `berry` bush `interact`.\n"
    "   - `[WS-05]` Added `gate:<name>` task whose `completion` does not match `catalog_facts.gate_checks[gate]`, OR ignoring `kiosk_unlocked == false` onboarding lock, `0,-1` locked island (`moar_npc` is on `0,-1`, NOT `0,0`), `-1,-1` handler exclusivity, `difficulty`/`player_class`/`reputation`/`ransom` math, or `world_lost == true`.\n"
    "3. `dag_and_math_correctness`:\n"
    "   - `[DM-01]` Non-cumulative counts across gathers: a later gather step/task checks an `item_count` lower than or equal to one an upstream step already guaranteed without intervening consumption.\n"
    "   - `[DM-02]` Wrong recipe, station, crop/seed, sapling, mill ratio, shop cost/NPC, or building ingredients vs `catalog_facts`, or undercounting shared raw-material demands.\n"
    "   - `[DM-03]` Missing DAG dependencies (crafting before station build/recipe unlock, missing `depends_on`, or missing `link_transfer_prereqs` onto `xfer_<id>_give`).\n"
    "   - `[DM-04]` Missing handoff/island-stay dependency: a player leaves an island before completing a local handoff (`xfer_<id>_give`) or local prerequisite work on that island.\n"
    "   - `[DM-05]` Missing bridge for an unbridged crossing OR selecting a bridge item no longer held after spending it on an earlier crossing.\n"
    "   - `[DM-06]` Wasted/unneeded bridge: crafting an unneeded second bridge or requiring/selecting `item='bridge'` for a return trip across an already-bridged crossing (a placed bridge stays permanently).\n"
    "4. `stage_playability`:\n"
    "   - `[SP-01]` Invalid control or invalid `targets` selector (e.g. `recipe_id=`, `island=`, missing `panel=` on `ui_click` with `item_id=`, `exit_menu` with `count < 1`, empty `targets` on `interact`, `ui_visible(closebutton)` on `rocket_ship` instead of `launchbutton`, or `control=tradebutton` instead of `confirmbutton`). NOTE: `plant_id=<seed_id>` IS VALID for crop harvesting (`kind=crop plant_id=<seed_id>`); `scene=<sapling_id>` IS VALID for saplings (`kind=sapling scene=<sapling_id>`); `tilled=`, `planted=`, `watered=`, and `occupied=` ARE VALID descriptive tile state on `use_tile` steps only (invalid on other controls).\n"
    "   - `[SP-02]` Missing or invalid craft button click after selecting a recipe: clicking `panel=recipes` only highlights the recipe and MUST be followed by clicking `kind=ui control=craftbutton` (never `kind=ui label=Craft`), plus `wait` for timed crafters, before closing.\n"
    "   - `[SP-03]` Wrong panel when withdrawing from containers: withdrawing from `rocket_ship` or a chest MUST use `panel=container` (NOT `panel=inventory`, which is the player's own inventory).\n"
    "   - `[SP-04]` Collapsed UI subgoals: collapsing opening (`interact`), clicking/filling/crafting, waiting, and closing (`exit_menu`) into one subgoal, or mixing `use_tile` placement with `exit_menu`.\n"
    "   - `[SP-05]` Farming/sapling/bush violation: planting saplings on tilled ground or tilling/watering saplings; wrong till/plant/water/wait/harvest order; chopping bushes/fruit trees; or adding a `ground_item` pickup leaf after `use_on`/`interact`.\n"
    "   - `[SP-06]` Broken transfer mechanics: using chests instead of rendezvous (`move_to` on `kind=player`) + hotbar `drop` + receiver `ground_item` pickup.\n"
    "   - `[SP-07]` Missing `stage_plans` entry for a non-direct stage, or walking across unbridged water without `item='bridge'`.\n"
    "5. `escalation_accuracy`:\n"
    "   - `[EA-01]` False escalation: `candidate_plan` is `<|escalate|>` when the goal IS feasible within `<= 30` tasks / `<= 14,500` chars from `snapshot` and `catalog_facts` (including low `t=0` `resource_map` on a spawner island, locked `0,-1` with `rocket_ship` holding 10 `wheat_seed`, or 10-20 task cooking/crafting chains like `flatbread`, `mashed_potato`, `tomato_paste`, `apple_pie`, `aubergine_lasagna`).\n"
    "   - `[EA-02]` Missed escalation: `candidate_plan` is a bundle when the goal is genuinely impossible, `world_lost == true`, locked recipe with no unlock quest, depleted/stranded with no spawner/bridge/tokens, player-count mismatched, unknown entity, marathon >30 tasks / >14,500 chars, or dynamic random event.\n"
)


class RubricChecks(agenda.Contract):
    goal_fidelity: bool
    world_state_awareness: bool
    dag_and_math_correctness: bool
    stage_playability: bool
    escalation_accuracy: bool


class JudgeVerdict(agenda.Contract):
    verdict: Literal["pass", "fail"]
    checks: RubricChecks
    defects: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Each defect MUST begin with its checklist ID `[XX-NN]`, e.g. `[SP-02] Missing craftbutton click after selecting recipe`.",
    )
    summary: str = Field(min_length=1, max_length=400)

    @field_validator("defects")
    @classmethod
    def _cite_checklist_item(cls, items: list[str]) -> list[str]:
        for item in items:
            if not DEFECT_CODE_RE.match(item.strip()):
                raise ValueError(f"Defect must cite a checklist ID prefix [GF-01..EA-02], got: {item!r}")
        return items


JUDGE_OUTPUT_SCHEMA = JudgeVerdict.model_json_schema()

JUDGE_SYSTEM_PROMPT = (
    "You are a strict QA reviewer validating training data for ASHAD Model #1 (Agronauts Game-Expert Brain + Planner).\n"
    "You receive ONLY:\n"
    "  - `snapshot`: the exact live game state and operator goal\n"
    "  - `candidate_plan`: either '<|escalate|>' or a JSON bundle `{goal_spec, task_plan, stage_plans}`\n"
    "  - `catalog_facts`: exact ground-truth Agronauts recipes, ingredients, stations, drops, crops, saplings, shops, "
    "buildings, quests, islands, and tools.\n\n"
    "Be STRICT. A mediocre, sloppy, or subtly broken plan MUST FAIL so it never poisons the training set.\n"
    "Inspect every item in the checklist below and grade all 5 boolean checks:\n"
    "1. `goal_fidelity`: [GF-01]..[GF-03]\n"
    "2. `world_state_awareness`: [WS-01]..[WS-05]\n"
    "3. `dag_and_math_correctness`: [DM-01]..[DM-06]\n"
    "4. `stage_playability`: [SP-01]..[SP-07]\n"
    "5. `escalation_accuracy`: [EA-01]..[EA-02]\n\n"
    f"{JUDGE_CHECKLIST}\n"
    "Set `verdict='pass'` ONLY if ALL 5 checks are true and there are ZERO defects (`defects=[]`). Otherwise set `verdict='fail'` "
    "and list each concrete defect in `defects`, starting EVERY entry with its checklist ID `[XX-NN]`.\n\n"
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


CHECKLIST_FOR_KEY = {
    "goal_fidelity": "GF-01",
    "world_state_awareness": "WS-01",
    "dag_and_math_correctness": "DM-01",
    "stage_playability": "SP-01",
    "escalation_accuracy": "EA-01",
}


def judge_check(raw: dict) -> dict:
    verdict = JudgeVerdict.model_validate(raw)
    checks = verdict.checks.model_dump()
    passed = verdict.verdict == "pass" and all(checks.values()) and not verdict.defects
    defects = verdict.defects or [f"[{CHECKLIST_FOR_KEY[key]}] Failed rubric check: {key}" for key, ok in checks.items() if not ok]
    return {
        "ok": passed,
        "skipped": False,
        "verdict": "pass" if passed else "fail",
        "checks": checks,
        "defects": defects,
        "summary": verdict.summary,
    }


def _recheck_gate1(rows: dict[str, dict], world: AgronautsWorld) -> tuple[dict[str, dict], int]:
    """Re-run deterministic Gate 1 checks on existing judged/plan rows and strip prior `judge_check`."""
    rechecked: dict[str, dict] = {}
    newly_rejected = 0
    for row_id, row in rows.items():
        plan = row.get("plan")
        was_ok = bool((row.get("schema_check") or {}).get("ok"))
        if plan is None:
            ok = False
            errors = (row.get("schema_check") or {}).get("errors") or ["No plan generated (failed Gate 1)"]
            hallucinated: list[str] = []
        elif plan == ESCALATE_TOKEN:
            ok, errors, hallucinated = validate_bundle(row["snapshot"], None, world)
        else:
            ok, errors, hallucinated = validate_bundle(row["snapshot"], plan, world)
        if was_ok and not ok:
            newly_rejected += 1
        cleaned = {k: v for k, v in row.items() if k != "judge_check"}
        cleaned["schema_check"] = {"ok": ok, "errors": errors, "hallucinated_ids": hallucinated}
        rechecked[row_id] = cleaned
    return rechecked, newly_rejected


def _csv_path(jsonl_path: Path) -> Path:
    return replace_jsonl_suffix(jsonl_path, ".csv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, required=True, help="Plans JSONL (read in normal mode, written in --rejudge mode).")
    parser.add_argument("--rejudge", type=Path, help="Existing judged.jsonl[.txt|.gz] to re-check Gate 1 and re-emit judge requests.")
    parser.add_argument("--judged", type=Path)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--requests", type=Path, help="Write requests for Gate 1 passes only.")
    command.add_argument("--responses", type=Path, help="Read independent judge responses and apply Gate 2.")
    args = parser.parse_args()
    if args.responses and not args.judged:
        parser.error("--responses requires --judged")
    if args.rejudge and not args.requests:
        parser.error("--rejudge requires --requests")

    world = load_agronauts_world()
    if args.rejudge:
        resolved_rejudge = resolve_jsonl_path(args.rejudge)
        if not resolved_rejudge.is_file():
            parser.error(f"rejudge file not found: {args.rejudge}")
        source_rows = rows_by_id(resolved_rejudge)
        if not source_rows:
            parser.error("rejudge file is empty")
        plans, newly_rejected = _recheck_gate1(source_rows, world)
        ordered_plans = list(plans.values())
        write_jsonl(args.plans, ordered_plans)
        write_review_csv(_csv_path(args.plans), ordered_plans)
        g1_passed = sum(1 for row in ordered_plans if row["schema_check"]["ok"])
        print(f"Gate 1 re-check: {g1_passed}/{len(ordered_plans)} passed ({newly_rejected} newly rejected) -> {args.plans}")
    else:
        plans = rows_by_id(args.plans)
        if not plans:
            parser.error("plans file is empty")

    eligible = {row_id: row for row_id, row in plans.items() if row["schema_check"]["ok"]}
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
    write_review_csv(_csv_path(args.judged), judged)
    passed = sum(row["judge_check"]["ok"] for row in judged)
    print(f"Gate 2: {passed}/{len(eligible)} passed, {len(plans) - len(eligible)} skipped -> {args.judged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
