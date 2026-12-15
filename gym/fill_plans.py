"""Prepare teacher requests and run Gate 1 on Gemini's responses."""
from __future__ import annotations

import argparse
from pathlib import Path

from pydantic import Field, ValidationError

from vendor.actor import agenda, goal_spec, planner
from vendor.adapter.agronauts import PLANNING_NOTES, TRANSFER_NOTES
from vendor.model1 import ESCALATE_TOKEN
from .agronauts_catalog import AgronautsWorld, load_agronauts_world
from .catalog_context import build_scenario_catalog_context
from .llm_client import read_responses, rows_by_id, write_requests
from .review_csv import replace_jsonl_suffix, write_jsonl, write_review_csv
from .schema import ALLOWED_CONTROLS, validate_bundle


class StagePlanEntry(agenda.Contract):
    stage_id: str = Field(min_length=1, max_length=80)
    decision: planner.PlanningDecision


class PlanBundlePayload(agenda.Contract):
    goal_spec: goal_spec.GoalSpecProposal
    task_plan: planner.TaskPlanProposal
    stage_plans: list[StagePlanEntry] = Field(default_factory=list, max_length=planner.MAX_TASK_PLAN_TASKS)


class TeacherPlanResponse(agenda.Contract):
    escalate: bool
    escalation_reason: str = Field(default="", max_length=300)
    bundle: PlanBundlePayload | None = None


TEACHER_OUTPUT_SCHEMA = TeacherPlanResponse.model_json_schema()

TEACHER_SYSTEM_PROMPT = (
    "You are an expert Agronauts game planner creating gold-standard training data for ASHAD Model #1.\n"
    "Given a live `snapshot` (goal, player roster, inventories, hotbars, islands, stations, farm state, containers, "
    "resource_map) and exact ground-truth `catalog_facts` from the Agronauts game files, produce EITHER:\n"
    "  - `escalate: true`, `bundle: null`, and a concise `escalation_reason` when the goal CANNOT be planned cleanly "
    "(unknown/non-existent item or station, locked recipe with no unlock path in the goal, depleted resource with no "
    "alternative route, off-island resource with no bridge and no way to craft one, 2-player/teammate goal on a "
    "1-player instance, locked island with insufficient tokens, unaffordable shop purchase with no money/sellables, "
    "or genuinely ambiguous/under-specified request); OR\n"
    "  - `escalate: false`, `escalation_reason: \"\"`, and a complete, optimal `bundle` with `goal_spec`, "
    "`task_plan`, and `stage_plans`.\n\n"
    "STRICT CONTRACT RULES:\n"
    "1. Use ONLY real IDs present in `catalog_facts` (items, recipes, plants/seeds/saplings, buildings/stations, quests, "
    "islands, and facts). Never invent IDs.\n"
    "2. `goal_spec` lists TERMINAL outcomes only (never intermediate consumed ingredients unless requested) and "
    "explicit `TransferRequirement` entries for every inter-player give/take.\n"
    "   - `scope` is 'player' (with player='player-1'|'player-2'), 'team_sum' (player='', player_count>=2, int op), "
    "or 'world' (player='').\n"
    "3. `task_plan` MUST have `mode='plan'`, `update_tasks=[]`, `retire_task_ids=[]`, and player-agnostic `add_tasks` "
    "in topological order (`id` matches `^task_[a-z0-9_]{2,56}$`, `priority` in 1..4, `station_key` is '' or a real "
    "station built upstream or already in `placed_stations`).\n"
    "   - Sum shared raw-material demands accurately across all downstream tasks (never undercount). When multiple gather tasks target the same `item_id` without an intervening consumption task (craft/build/mill/deliver/transfer), `item_count` thresholds MUST be strictly cumulative.\n"
    "   - Respect renewable spawners & `resource_map` per island (WS-04): unlocked islands with an active `IslandResourceManager` spawner in `catalog_facts.spawner_items_by_island` (e.g. `twig`, `fillow_fiber`, `pebble`, `coal` on `0,0`), regrowing `berry` bushes (`interact`), and diggable Meadow dirt (`clay` with `worn_hoe`) refill continuously — DO NOT escalate just because `t=0` `resource_map` yield is smaller than demand (unless `world.spawners_disabled == true`). Escalate ONLY if zero reachable/unlockable islands spawn or sell the resource.\n"
    "   - Baseline-relative acquisition vs absolute hold (62bfef5): for acquisition goals ('Gather/Craft/Cook/Mill N more X' or 'Gather N X' when already holding B > 0), set `goal_spec` predicate `value = N` (`baseline_relative = true`) and `task_plan` completion `item_count` `value = B + N`. For absolute hold goals ('End with / Hold / Keep N total'), set both to `N` (`baseline_relative = false`).\n"
    "   - Delivery goals ('Deliver/Deposit N X to RocketShip/Chest/Kiosk'): `goal_spec` and task completion MUST use `scope='world'`, `fact='delivered_to'` (args `target`, `item_id`) — NEVER `item_count` or `scope='resource'`.\n"
    "   - Station & UI blacklist: NEVER use `station_key` in `{'rocket_ship','moar_npc','moar_station','player','base_furnace','base_oven','station_oven'}` — build/use real stations (`crafter`, `fillow_loom`, `mill`, `bloomery_furnace`, `cowboy_oven`, `composter`). `rocket_ship` open/close check MUST use `ui_visible(control='launchbutton')` (NEVER `closebutton`). Shop confirm MUST use `control=confirmbutton` (NEVER `tradebutton`). Solo snapshots (`player_count == 1`) MUST have empty `transfers` and empty `link_transfer_prereqs`. Never emit stageless `item_count` gather tasks for crops/seeds/shop/crafted items.\n"
    "   - Cold-start `0,-1` & onboarding (`df555005`): `moar_npc` and `moar_kiosk` live on `0,-1` (NOT `0,0`). If `0,-1` is NOT in `unlocked_islands`, complete `rocketship_tutorial` first (including `FarmTileRequirement` `quest_requirement_progress(quest_id='rocketship_tutorial', index=0) == true` and launching 10 `wheat` from `rocket_ship`) and cross `0,0 -> 0,-1` with 1 `bridge`. After launch, `moar_kiosk` is locked until `kiosk_unlocked == true` (talk to Moar once during `onboarding_step == 'talk_to_moar'`). IMPORTANT: interacting with Moar during `talk_to_moar` or `return_to_moar` plays onboarding dialogue and closes on its own WITHOUT opening Moar's shop tablet — NEVER add a `close_moar_tablet` (`ui_visible(confirmbutton) == false`) subgoal after onboarding dialogue (only close Moar's tablet after actually opening it for barter!).\n"
    "   - Handler camps (`-1,-1`), 6 shops, difficulties, classes & hotbar/tablet rules: Don, Ruberry, Serpent, and Tock live on `-1,-1` (bridged west from `0,-1` ONLY when `demo_phase == 'revealed'` and `demo_handler == <npc>`). Respect `difficulty` quota/timer multipliers (`easy` 1.0x, `medium` 1.5x, `hard`/`hardcore` 2.0x), `player_class` discounts/bonuses (`merchant`, `farmer`, `tinkerer`, `nutritionist`, `angler`), `reputation`, `island_ransom`, `world_lost` (always escalate if `world_lost == true`), and balanced macros for `first_quota` (NEVER berry-only). Hotbar has 9 slots (0..8); if a player has 6 tools on hotbar, 3 slots are still free (only swap out a tool when all 9 slots are full!). When building a `composter`, click `ComposterFilter` inside `player_tablet` Build page.\n"
    "   - Compactness & exact `<|escalate|>` boundary: keep `bundle` concise (`<= 30` tasks and `<= 14,500` compacted chars) by using terse 2-6 word `reason`, `objective`, and `description` strings so 10-20 task multi-station cooking/crafting chains (`flatbread`, `mashed_potato`, `tomato_paste`, `apple_pie`, `aubergine_lasagna`, `demo_m1_*`) fit cleanly WITHOUT escalating! Omit `stage_plans` for plain same-island natural gathers. Escalate ONLY on the 6 objective triggers: (1) true marathon >30 tasks / >14,500 chars (e.g. cold-start `demo_m2..m5`), (2) locked recipe with no unlock quest in scope, (3) truly unobtainable resource (no spawner/shop/tokens or `spawners_disabled`), (4) impossible/unknown entity or `world_lost == true`, (5) 2P goal on 1P snapshot, (6) dynamic runtime-only random event with no deterministic path.\n"
    "   - Count existing stock first (WS-01): items already in player `inventory`, `hotbar`, `rocket_ship`, or any container in `world.containers` count toward demand BEFORE buying or gathering; withdraw needed items from containers (`panel=container`) instead of re-buying or re-gathering them (unless the goal explicitly asks to buy from a shop or gather).\n"
    "   - Close crop and coin math (DM-02): planted crop yield (`planted_count * average_drop` + existing stock) MUST cover total crop demand across all recipes/mills/goals, available seeds (held + container + bought) MUST cover newly planted crops, and total shop purchase cost across all `panel=stock` buys MUST NOT exceed `world.money` plus planned sales revenue (or escalate if unaffordable with no sellables).\n"
    "   - Respect live `snapshot`: skip already-placed stations, already-held items, and already-completed farm stages. Every task, subgoal, and step `completion` check MUST be false before it runs.\n"
    "   - `world.gates` reports which Brain gates already pass (`true`); skip gates already `true`, and if adding a task "
    "for a `gate:<name>` node, use the exact `completion` check from `catalog_facts.gate_checks[gate]`.\n"
    "   - Task board limits: at most 300 tasks, 64 dependencies per task, 32 `link_transfer_prereqs`, and 240-character objectives. "
    "Zero-arg goal facts are `fact:<name>:<op>:<json>` nodes, and `gate:first_quota`, `gate:demo_vote`, and "
    "`gate:given:make_a_friend_<handler>` use their saved checks from `catalog_facts.gate_checks`.\n"
    "   - For every transfer where giver holds fewer than `count`, wire the giver's producer task via "
    "`link_transfer_prereqs` onto `xfer_<transfer_id>_give`. Wire dependencies so a player finishes local work and any handoff (`xfer_<id>_give`) BEFORE leaving that island; when a downstream task consumes a transferred item, include `xfer_<id>_take` in its `depends_on`.\n"
    "4. `stage_plans` is a list of `{stage_id, decision}` entries mapping top-level DAG node IDs (`task_*`, "
    "`xfer_<id>_give`, `xfer_<id>_take`, or solo `stage_<pred_id>` if `add_tasks` is empty) to a `PlanningDecision` "
    "with `mode` in {'steps', 'subgoals'} (NEVER 'blocked', NEVER `retire_current=true`).\n"
    "   - Plain same-island gathering runs directly and does NOT need a stage_plan; "
    "include stage_plans for crafting, milling, building, farming, saplings, shopping/selling, taking from containers "
    "(e.g. rocket_ship), quests, island unlocks, cross-island crossings, backpack-to-hotbar swaps, and transfer_give/transfer_take.\n"
    "   - Every ActionStep `control` MUST be one of: "
    + ", ".join(sorted(ALLOWED_CONTROLS))
    + ".\n"
    "   - Every ActionStep `parameters` is a list of `{name, value}` pairs (`[]` if none).\n"
    "   - Every `ui_click` targeting `item_id=<id>` MUST include `panel=<panel>` (e.g. `panel=container` when withdrawing from `rocket_ship` or a chest — NEVER `panel=inventory` for a container slot — `panel=inventory`/`panel=backpack` for player slots, `panel=stock` for shops, `panel=recipes` for crafting recipes). Never invent `recipe_id=` or `island=` selectors, never put unquoted spaces inside `label=`, and only use `tilled=`, `planted=`, `watered=`, or `occupied=` on `use_tile` steps.\n"
    "   - Never collapse UI subgoals (SP-04): keep reach (`move_to`, `object_in_range`), window open (`interact`/`inventory`/`tablet`, `ui_visible == true`), shop fill-offer (`ui_click` on `panel=stock`, `ui_number(npcworthlabel) >= <total_cost>`), shop confirm (`control=confirmbutton`, `item_count`/`money`), craft+wait (`panel=recipes` + `control=craftbutton` + optional `wait`), `use_tile` placement, and closing (`exit_menu`, `count=1`, checked by `ui_visible(...) == false`) in separate subgoals. Never mix `use_tile` with `exit_menu`, `move_to` with `interact`/`ui_click`/`exit_menu`, `interact` with `ui_click`/`wait`/`exit_menu`, `ui_click`/`wait` with `exit_menu`, or `panel=stock` with `confirmbutton` in one subgoal.\n"
    "   - Selecting a recipe via `ui_click` on `panel=recipes` MUST be followed by clicking `craftbutton` (`kind=ui control=craftbutton`, `count=<batches>`), plus `wait` (`count=0`) for timed crafters, before `exit_menu`.\n"
    "   - Always set `count >= 1` on `exit_menu` (never `count=0`). For crop harvesting with `interact`, always set "
    "`targets='kind=crop plant_id=<seed_id>'` (`plant_id=` IS valid for crops; use `kind=sapling scene=<sapling_id>` for saplings; never empty `targets=''`).\n"
    "   - If a tool, seed, sapling, or bridge is in `inventory` but NOT in `hotbar`, plan moving it into the hotbar "
    "before `select`, and close the inventory window (`exit_menu`, checked by `ui_visible(...) == false` — NEVER `item_count`, which is already true).\n"
    "   - Bridge rule: placing a bridge consumes 1 bridge item and the placed bridge stays permanently. Crossing unbridged water (`move_to` on `kind=zone label='island X,Y'`) requires `item='bridge'` and a bridge held or crafted upstream. Once two islands are bridged in the plan, a return trip across that same crossing is already bridged: do NOT craft a second bridge and do NOT select/require a bridge you no longer hold. Never walk on unbridged water.\n\n"
    "AGRONAUTS PLANNING NOTES:\n"
    f"{PLANNING_NOTES}\n\n"
    "AGRONAUTS TRANSFER NOTES:\n"
    f"{TRANSFER_NOTES}\n"
)



def teacher_payload(scenario: dict, world: AgronautsWorld, previous: dict | None) -> dict:
    payload = {
        "snapshot": scenario["snapshot"],
        "catalog_facts": build_scenario_catalog_context(
            scenario["snapshot"], world,
            target_items=scenario.get("target_items"),
            target_buildings=scenario.get("target_buildings"),
            target_quests=scenario.get("target_quests"),
        ),
    }
    if previous:
        payload.update(
            attempt=previous["teacher"]["attempts"] + 1,
            previous_attempt=previous["teacher"]["response"],
            validation_errors=previous["schema_check"]["errors"],
            instruction="Fix every listed validation error. Return the corrected full response.",
        )
    return payload


def check_response(scenario: dict, raw: dict, world: AgronautsWorld, attempts: int) -> dict:
    plan = None
    reason = ""
    hallucinated = []
    try:
        parsed = TeacherPlanResponse.model_validate(raw)
        reason = parsed.escalation_reason
        if parsed.escalate != (parsed.bundle is None):
            raise ValueError("escalate must be true exactly when bundle is null")
        if parsed.escalate:
            plan = ESCALATE_TOKEN
        else:
            bundle = raw["bundle"]
            stages = {stage["stage_id"]: stage["decision"] for stage in bundle.get("stage_plans", [])}
            if len(stages) != len(bundle.get("stage_plans", [])):
                raise ValueError("stage_plans contains duplicate stage IDs")
            plan = {**bundle, "stage_plans": stages}
        ok, errors, hallucinated = validate_bundle(scenario["snapshot"], None if parsed.escalate else plan, world)
    except (ValidationError, ValueError) as exc:
        ok, errors = False, [str(exc)]
    teacher = {"attempts": attempts, "escalation_reason": reason}
    if not ok:
        teacher["response"] = raw
    return {
        **scenario,
        "plan": plan,
        "teacher": teacher,
        "schema_check": {"ok": ok, "errors": errors, "hallucinated_ids": hallucinated},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True, help="Saved Gate 1 progress for this scenario batch.")
    parser.add_argument("--max-schema-retries", type=int, default=2)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--requests", type=Path, help="Write pending teacher requests and repair requests.")
    command.add_argument("--responses", type=Path, help="Read responses for this round and run Gate 1.")
    args = parser.parse_args()
    if args.max_schema_retries < 0:
        parser.error("--max-schema-retries must be nonnegative")
    world = load_agronauts_world()
    scenarios = rows_by_id(args.scenarios)
    if not scenarios:
        parser.error("scenario batch is empty")
    plans = rows_by_id(args.plans)
    if any(
        row_id not in scenarios or any(plan[key] != value for key, value in scenarios[row_id].items())
        for row_id, plan in plans.items()
    ):
        parser.error("saved plans belong to a different scenario batch")
    pending = {
        row_id: scenario for row_id, scenario in scenarios.items()
        if row_id not in plans or (
            not plans[row_id]["schema_check"]["ok"]
            and plans[row_id]["teacher"]["attempts"] <= args.max_schema_retries
        )
    }
    requests = {
        row_id: teacher_payload(scenario, world, plans.get(row_id))
        for row_id, scenario in pending.items()
    }
    if args.requests:
        write_requests(args.requests, TEACHER_SYSTEM_PROMPT, TEACHER_OUTPUT_SCHEMA, requests)
        return 0
    for row_id, raw in read_responses(args.responses, requests).items():
        attempts = plans[row_id]["teacher"]["attempts"] + 1 if row_id in plans else 1
        plans[row_id] = check_response(scenarios[row_id], raw, world, attempts)
    ordered = [plans[row_id] for row_id in scenarios]
    write_jsonl(args.plans, ordered)
    write_review_csv(replace_jsonl_suffix(args.plans, ".csv"), ordered)
    passed = sum(row["schema_check"]["ok"] for row in ordered)
    print(f"Gate 1: {passed}/{len(ordered)} passed -> {args.plans}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
