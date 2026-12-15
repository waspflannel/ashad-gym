"""Verify vendored contracts, checked-in datasets, compaction round-trip, gzip I/O, and Gate 1 rules."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import tempfile

from vendor import brain
from .agronauts_catalog import AgronautsWorld, load_agronauts_world
from .build_scenarios import generate_scenarios
from .fill_plans import TEACHER_OUTPUT_SCHEMA
from .judge_plans import JUDGE_OUTPUT_SCHEMA
from .model2.check import verify_model2_dataset
from .pack_upload import pack_batch_for_upload
from .review_csv import read_jsonl, resolve_jsonl_path, write_jsonl
from .schema import (
    ESCALATE_TOKEN,
    compact_bundle,
    make_chat_record,
    snapshot_dedup_key,
    snapshot_to_observations,
    validate_bundle,
    validate_example,
    verify_compaction_roundtrip,
)

DATASET = Path(__file__).resolve().parents[1] / "datasets/model1/v2_colab_ready"
EXPECTED_GOAL_FAMILIES = frozenset({
    "build",
    "craft",
    "escalate",
    "farm",
    "gather",
    "mill",
    "multi_goal",
    "multiplayer_transfer",
    "quest_island",
    "shop",
})


def _compaction_fixture() -> dict:
    """Fixture with every vendored default field explicitly populated to prove round-trip compaction."""
    return {
        "goal_spec": {
            "summary": "Collect 4 twigs and craft 1 bridge",
            "predicates": [
                {
                    "id": "pred_bridge",
                    "scope": "world",
                    "player": "",
                    "fact": "item_count",
                    "args": [{"name": "item_id", "value": "bridge"}],
                    "op": ">=",
                    "value": 1,
                    "baseline_relative": False,
                    "description": "Hold at least 1 bridge",
                }
            ],
            "transfers": [],
        },
        "task_plan": {
            "mode": "plan",
            "reason": "Gather ingredients and craft a bridge",
            "add_tasks": [
                {
                    "id": "task_gather_twig",
                    "objective": "Gather 4 twigs",
                    "depends_on": [],
                    "priority": 2,
                    "divisible": False,
                    "station_key": "",
                    "completion": {
                        "fact": "item_count",
                        "args": [{"name": "item_id", "value": "twig"}],
                        "op": ">=",
                        "value": 4,
                        "description": "Hold 4 twigs",
                    },
                }
            ],
            "update_tasks": [],
            "retire_task_ids": [],
            "link_transfer_prereqs": [],
        },
        "stage_plans": {
            "task_gather_twig": {
                "mode": "steps",
                "reason": "Select hatchet and chop fillow trees",
                "retire_current": False,
                "steps": [
                    {
                        "control": "select",
                        "item": "hatchet",
                        "count": 1,
                        "parameters": [],
                        "targets": "",
                        "value": "",
                    },
                    {
                        "control": "use_on",
                        "item": "hatchet",
                        "count": 0,
                        "parameters": [],
                        "targets": "scene=fillow_tree",
                        "value": "",
                    },
                ],
                "subgoals": [],
                "block_kind": "none",
                "missing_subject": "",
                "questions": [],
                "note": None,
                "chat_text": "",
                "dm_reply": "",
            }
        },
    }


def _verify_compaction_and_gzip(train: list[dict], val: list[dict], meta: list[dict], world: AgronautsWorld) -> None:
    """Prove compaction round-trips identically over every checked-in row + fixture, and `.jsonl.gz` reads directly."""
    fixture = _compaction_fixture()
    comp_fixture = verify_compaction_roundtrip(fixture, world)
    if "transfers" in comp_fixture["goal_spec"] or "update_tasks" in comp_fixture["task_plan"]:
        raise ValueError("compact_bundle failed to drop default fields on fixture")
    if "retire_current" in comp_fixture["stage_plans"]["task_gather_twig"]:
        raise ValueError("compact_bundle failed to drop PlanningDecision defaults on fixture")

    checked = 0
    for rec in (*train, *val):
        asst = rec["messages"][2]["content"].strip()
        if asst != ESCALATE_TOKEN:
            verify_compaction_roundtrip(json.loads(asst), world)
            checked += 1
    for row in meta:
        if row["plan"] != ESCALATE_TOKEN:
            verify_compaction_roundtrip(row["plan"], world)

    with tempfile.TemporaryDirectory(prefix="ashad_gym_check_") as tmp:
        tmp_dir = Path(tmp)
        gz_path = tmp_dir / "sample.jsonl.gz"
        sample = val[:3]
        write_jsonl(gz_path, sample)
        if resolve_jsonl_path(tmp_dir / "sample.jsonl") != gz_path:
            raise ValueError("resolve_jsonl_path did not resolve .jsonl -> .jsonl.gz")
        if read_jsonl(tmp_dir / "sample.jsonl") != sample:
            raise ValueError("read_jsonl failed to read .jsonl.gz directly")
        # Also exercise pack_upload threshold logic (threshold=100 forces gzip for JSONL)
        write_jsonl(tmp_dir / "scenarios.jsonl", sample)
        manifest = pack_batch_for_upload(tmp_dir, output_dir=tmp_dir / "upload", threshold_bytes=100)
        scn_entry = next(f for f in manifest["files"] if f["artifact"] == "scenarios")
        if scn_entry["upload_name"] != "scenarios.jsonl.gz" or scn_entry["mime_type"] != "application/gzip":
            raise ValueError(f"pack_upload did not gzip over-threshold JSONL: {scn_entry}")
        if read_jsonl(Path(scn_entry["output_path"])) != sample:
            raise ValueError("pack_upload gzipped JSONL failed round-trip read")

    print(f"Compaction round-trip ({checked} dataset bundles + fixture) and .jsonl.gz I/O passed")


def _verify_new_gate1_rules(world: AgronautsWorld) -> None:
    """Verify deterministic Gate 1 checks catch WS-04, WS-01, DM-02, and SP-04 defects, and build_scenarios dedupes."""
    base_snap = {
        "goal": "Craft 1 bridge",
        "player_count": 1,
        "mode": "solo",
        "players": [{
            "id": "player-1",
            "name": "Player 1",
            "island": "0,0",
            "selected_item": "hatchet",
            "hotbar": ["hatchet", "mattock", "worn_hoe", "watering_plate"],
            "inventory": {"hatchet": 1, "mattock": 1, "worn_hoe": 1, "watering_plate": 1},
            "in_range_players": [],
        }],
        "world": {
            "money": 100,
            "island_tokens": 0,
            "unlocked_islands": ["0,0", "0,-1"],
            "unlocked_recipes": [],
            "completed_quests": [],
            "placed_stations": {"rocket_ship": 1, "moar_npc": 1, "moar_station": 1, "crafter": 1},
            "farm": {
                "tiles_tilled": 0,
                "tiles_watered": 0,
                "tiles_dry": {},
                "tiles_unplanted": {},
                "crops_planted": {},
                "crops_watered": {},
                "crops_harvestable": {},
            },
            "containers": {},
            "gates": {},
        },
        "resource_map": {
            "fillow_tree": {"0,0": 4},  # 4 * 6 = 24 twig
            "quartz": {"0,0": 0, "0,-1": 3},
        },
    }

    def _expect_tag(snap: dict, bundle: dict, tag: str, label: str) -> None:
        ok, errs, _ = validate_bundle(snap, bundle, world)
        if ok or not any(tag in e for e in errs):
            raise ValueError(f"Gate 1 {label} failed to flag {tag}: ok={ok}, errs={errs}")

    # 1. WS-04 capacity: ask for 25 twig when island 0,0 only has 24
    ws04_cap_bundle = {
        "goal_spec": {
            "summary": "Collect 25 twigs",
            "predicates": [{
                "id": "p1", "scope": "player", "player": "player-1", "fact": "item_count",
                "args": [{"name": "item_id", "value": "twig"}], "op": ">=", "value": 25,
                "description": "Hold 25 twigs",
            }],
            "transfers": [],
        },
        "task_plan": {
            "mode": "plan", "reason": "Gather twigs",
            "add_tasks": [{
                "id": "task_gather_twig", "objective": "Gather 25 twigs",
                "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "twig"}], "op": ">=", "value": 25, "description": "25 twigs"},
            }],
        },
        "stage_plans": {},
    }
    _expect_tag({**base_snap, "goal": "Collect 25 twigs"}, ws04_cap_bundle, "[WS-04]", "WS-04 capacity")

    # 2. WS-04 off-island: gather quartz_crystal on 0,0 without moving to 0,-1
    ws04_isl_bundle = copy.deepcopy(ws04_cap_bundle)
    ws04_isl_bundle["goal_spec"]["predicates"][0]["args"] = [{"name": "item_id", "value": "quartz_crystal"}]
    ws04_isl_bundle["goal_spec"]["predicates"][0]["value"] = 2
    ws04_isl_bundle["task_plan"]["add_tasks"][0]["id"] = "task_gather_quartz"
    ws04_isl_bundle["task_plan"]["add_tasks"][0]["objective"] = "Mine 2 quartz_crystal"
    ws04_isl_bundle["task_plan"]["add_tasks"][0]["completion"] = {
        "fact": "item_count", "args": [{"name": "item_id", "value": "quartz_crystal"}], "op": ">=", "value": 2, "description": "2 quartz_crystal",
    }
    _expect_tag({**base_snap, "goal": "Collect 2 quartz crystals"}, ws04_isl_bundle, "[WS-04]", "WS-04 island")

    # 2b. WS-04 2-player off-island (scn_00090): player-2 gathers twig on depleted island 1,0 while player-1 is on 0,0
    ws04_2p_snap = copy.deepcopy(base_snap)
    ws04_2p_snap["goal"] = "Player 2 gives 4 twig to Player 1"
    ws04_2p_snap["player_count"] = 2
    ws04_2p_snap["mode"] = "team"
    ws04_2p_snap["players"].append({
        "id": "player-2", "name": "Player 2", "island": "1,0", "selected_item": "hatchet",
        "hotbar": ["hatchet", "mattock", "worn_hoe", "watering_plate", "bridge"],
        "inventory": {"hatchet": 1, "mattock": 1, "worn_hoe": 1, "watering_plate": 1, "bridge": 2},
        "in_range_players": [],
    })
    ws04_2p_snap["world"]["unlocked_islands"] = ["0,0", "1,0"]
    ws04_2p_snap["resource_map"] = {"fillow_tree": {"0,0": 4, "1,0": 0}}
    ws04_2p_bundle = {
        "goal_spec": {
            "summary": "Player 2 gives 4 twig to Player 1",
            "predicates": [{
                "id": "p1", "scope": "player", "player": "player-1", "fact": "items_received_from",
                "args": [{"name": "from_player", "value": "player-2"}, {"name": "item_id", "value": "twig"}],
                "op": ">=", "value": 4, "description": "Receive 4 twig",
            }],
            "transfers": [{
                "id": "twig", "giver": "player-2", "receiver": "player-1",
                "item_id": "twig", "count": 4, "description": "Give 4 twig",
            }],
        },
        "task_plan": {
            "mode": "plan", "reason": "Gather twig and transfer",
            "add_tasks": [{
                "id": "task_gather_twig", "objective": "Gather 4 twig",
                "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "twig"}], "op": ">=", "value": 4, "description": "4 twig"},
            }],
            "link_transfer_prereqs": [{"transfer_give_id": "xfer_twig_give", "add_depends_on": ["task_gather_twig"]}],
        },
        "stage_plans": {},
    }
    _expect_tag(ws04_2p_snap, ws04_2p_bundle, "[WS-04]", "WS-04 2p off-island transfer")

    # Positive counterpart: player-2 crosses to 0,0 first, then gathers and hands off
    ws04_2p_ok = copy.deepcopy(ws04_2p_bundle)
    ws04_2p_ok["task_plan"]["add_tasks"] = [
        {"id": "task_cross_home", "objective": "Cross to island 0,0",
         "completion": {"fact": "player_on_island", "args": [{"name": "island", "value": "0,0"}], "op": "==", "value": True, "description": "On 0,0"}},
        {"id": "task_gather_twig", "objective": "Gather 4 twig", "depends_on": ["task_cross_home"],
         "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "twig"}], "op": ">=", "value": 4, "description": "4 twig"}},
    ]
    ws04_2p_ok["stage_plans"] = {
        "task_cross_home": {
            "mode": "steps", "reason": "Bridge from 1,0 to 0,0",
            "steps": [
                {"control": "select", "item": "bridge", "count": 1, "parameters": [], "targets": "", "value": ""},
                {"control": "move_to", "item": "bridge", "count": 1, "parameters": [], "targets": "kind=zone label='island 0,0'", "value": ""},
            ],
        }
    }
    ok_2p, errs_2p, _ = validate_bundle(ws04_2p_snap, ws04_2p_ok, world)
    if not ok_2p:
        raise ValueError(f"Gate 1 WS-04 2p valid crossing failed unexpectedly: {errs_2p}")

    # 3. WS-01 container stock ignored (scn_00058): rocket_ship holds 10 wheat_seed, plan buys wheat_seed anyway
    ws01_snap = copy.deepcopy(base_snap)
    ws01_snap["goal"] = "Hold 10 wheat_seed"
    ws01_snap["world"]["money"] = 500
    ws01_snap["world"]["containers"] = {"rocket_ship": {"wheat_seed": 10}}
    ws01_bundle = {
        "goal_spec": {
            "summary": "Hold 10 wheat_seed",
            "predicates": [{
                "id": "p1", "scope": "player", "player": "player-1", "fact": "item_count",
                "args": [{"name": "item_id", "value": "wheat_seed"}], "op": ">=", "value": 10,
                "description": "Hold 10 wheat_seed",
            }],
            "transfers": [],
        },
        "task_plan": {
            "mode": "plan", "reason": "Buy wheat seeds",
            "add_tasks": [{
                "id": "task_buy_seeds", "objective": "Buy 10 wheat_seed from Moar", "station_key": "moar_npc",
                "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "wheat_seed"}], "op": ">=", "value": 10, "description": "10 wheat_seed"},
            }],
        },
        "stage_plans": {
            "task_buy_seeds": {
                "mode": "subgoals", "reason": "Buy from Moar",
                "subgoals": [
                    {"key": "reach", "parent_key": "", "objective": "Reach Moar", "actionable": True, "route": "", "required": False,
                     "completion": {"fact": "object_in_range", "args": [{"name": "object", "value": "moar_npc"}], "op": "==", "value": True, "description": "In range"},
                     "steps": [{"control": "move_to", "item": "", "count": 1, "parameters": [], "targets": "kind=moar_npc", "value": ""}]},
                    {"key": "open", "parent_key": "", "objective": "Open shop", "actionable": True, "route": "", "required": False,
                     "completion": {"fact": "ui_visible", "args": [{"name": "control", "value": "confirmbutton"}], "op": "==", "value": True, "description": "Open"},
                     "steps": [{"control": "interact", "item": "", "count": 1, "parameters": [], "targets": "kind=moar_npc", "value": ""}]},
                    {"key": "fill", "parent_key": "", "objective": "Fill offer", "actionable": True, "route": "", "required": False,
                     "completion": {"fact": "ui_number", "args": [{"name": "control", "value": "npcworthlabel"}], "op": ">=", "value": 10, "description": "Offer"},
                     "steps": [{"control": "ui_click", "item": "", "count": 10, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui item_id=wheat_seed panel=stock", "value": ""}]},
                    {"key": "confirm", "parent_key": "", "objective": "Confirm", "actionable": True, "route": "", "required": True,
                     "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "wheat_seed"}], "op": ">=", "value": 10, "description": "10 seeds"},
                     "steps": [{"control": "ui_click", "item": "", "count": 1, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui control=confirmbutton", "value": ""}]},
                    {"key": "close", "parent_key": "", "objective": "Close", "actionable": True, "route": "", "required": False,
                     "completion": {"fact": "ui_visible", "args": [{"name": "control", "value": "confirmbutton"}], "op": "==", "value": False, "description": "Closed"},
                     "steps": [{"control": "exit_menu", "item": "", "count": 1, "parameters": [], "targets": "", "value": ""}]},
                ],
            }
        },
    }
    _expect_tag(ws01_snap, ws01_bundle, "[WS-01]", "WS-01 container")

    # Positive counterpart: direct `take` from rocket_ship + buying remaining 5 wheat_seed passes
    ws01_ok = copy.deepcopy(ws01_bundle)
    ws01_ok["goal_spec"]["predicates"][0]["value"] = 15
    ws01_ok["task_plan"]["add_tasks"] = [
        {"id": "task_take_seeds", "objective": "Take 10 wheat_seed from rocket_ship",
         "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "wheat_seed"}], "op": ">=", "value": 10, "description": "10 wheat_seed"}},
        {"id": "task_buy_seeds", "objective": "Buy 5 wheat_seed from Moar", "depends_on": ["task_take_seeds"], "station_key": "moar_npc",
         "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "wheat_seed"}], "op": ">=", "value": 15, "description": "15 wheat_seed"}},
    ]
    ws01_ok["stage_plans"]["task_buy_seeds"]["subgoals"][2]["completion"]["value"] = 5
    ws01_ok["stage_plans"]["task_buy_seeds"]["subgoals"][2]["steps"][0]["count"] = 5
    ws01_ok["stage_plans"]["task_buy_seeds"]["subgoals"][3]["completion"]["value"] = 15
    ok_take, errs_take, _ = validate_bundle({**ws01_snap, "goal": "Hold 15 wheat_seed"}, ws01_ok, world)
    if not ok_take:
        raise ValueError(f"Gate 1 WS-01 direct take + buy remainder failed unexpectedly: {errs_take}")

    # 4. DM-02 coin shortfall (scn_00145): buying 11,285 coins' worth with only 2,585 money (including count=0 on panel=stock)
    dm02_coin_snap = copy.deepcopy(ws01_snap)
    dm02_coin_snap["goal"] = "Buy 37 apple saplings, 3 tomato seeds, and 5 sugar beet seeds from Moar"
    dm02_coin_snap["world"]["money"] = 2585
    dm02_coin_snap["world"]["containers"] = {}
    dm02_coin_bundle = copy.deepcopy(ws01_bundle)
    dm02_coin_bundle["goal_spec"]["predicates"][0]["args"] = [{"name": "item_id", "value": "apple_sapling"}]
    dm02_coin_bundle["goal_spec"]["predicates"][0]["value"] = 37
    dm02_coin_bundle["task_plan"]["add_tasks"][0]["objective"] = "Buy 37 apple_sapling from Moar"
    dm02_coin_bundle["task_plan"]["add_tasks"][0]["completion"] = {
        "fact": "item_count", "args": [{"name": "item_id", "value": "apple_sapling"}], "op": ">=", "value": 37, "description": "37 apple_sapling",
    }
    dm02_coin_bundle["stage_plans"]["task_buy_seeds"]["subgoals"][2]["completion"]["value"] = 11285
    dm02_coin_bundle["stage_plans"]["task_buy_seeds"]["subgoals"][2]["steps"] = [
        {"control": "ui_click", "item": "", "count": 37, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui item_id=apple_sapling panel=stock", "value": ""},
        {"control": "ui_click", "item": "", "count": 3, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui item_id=tomato_seed panel=stock", "value": ""},
        {"control": "ui_click", "item": "", "count": 5, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui item_id=sugar_beet_seed panel=stock", "value": ""},
    ]
    dm02_coin_bundle["stage_plans"]["task_buy_seeds"]["subgoals"][3]["completion"] = {
        "fact": "item_count", "args": [{"name": "item_id", "value": "apple_sapling"}], "op": ">=", "value": 37, "description": "37 apple_sapling",
    }
    _expect_tag(dm02_coin_snap, dm02_coin_bundle, "[DM-02]", "DM-02 coins (11,285 vs 2,585)")

    dm02_zero_bundle = copy.deepcopy(dm02_coin_bundle)
    dm02_zero_bundle["stage_plans"]["task_buy_seeds"]["subgoals"][2]["completion"]["value"] = 300
    dm02_zero_bundle["stage_plans"]["task_buy_seeds"]["subgoals"][2]["steps"] = [
        {"control": "ui_click", "item": "", "count": 0, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui item_id=apple_sapling panel=stock", "value": ""},
    ]
    _expect_tag(dm02_coin_snap, dm02_zero_bundle, "[DM-02]", "DM-02 coins (count=0 until-check)")

    # Positive counterpart: quest item demand (demo_m3_serpent needs 15 brrrr_pepper + 10 for risotto) does not trigger WS-01 FP
    quest_snap = copy.deepcopy(dm02_coin_snap)
    quest_snap["goal"] = "Complete quest demo_m3_serpent"
    quest_snap["world"]["money"] = 200
    quest_snap["world"]["placed_stations"].update({"cowboy_oven": 1, "ruberry": 1})
    quest_snap["world"]["unlocked_recipes"] = ["recipe_brrr_pepper_risotto"]
    quest_snap["world"]["completed_quests"] = ["make_a_friend_serpent", "demo_m1_serpent", "demo_m2_serpent"]
    quest_snap["players"][0]["inventory"].update({"brrrr_pepper": 10, "rice_pod": 30, "iceberg_lettuce": 15, "salt": 20})
    quest_bundle = {
        "goal_spec": {
            "summary": "Complete demo_m3_serpent",
            "predicates": [{"id": "p1", "scope": "world", "player": "", "fact": "quest_completed",
                            "args": [{"name": "quest_id", "value": "demo_m3_serpent"}], "op": "==", "value": True, "description": "Done"}],
            "transfers": [],
        },
        "task_plan": {
            "mode": "plan", "reason": "Buy 15 brrrr_pepper, craft 10 risotto, complete quest",
            "add_tasks": [
                {"id": "task_buy_pepper", "objective": "Buy 15 brrrr_pepper from Ruberry", "station_key": "ruberry",
                 "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "brrrr_pepper"}], "op": ">=", "value": 25, "description": "25 peppers"}},
                {"id": "task_craft_risotto", "objective": "Craft 10 brrr_pepper_risotto", "depends_on": ["task_buy_pepper"], "station_key": "cowboy_oven",
                 "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "brrr_pepper_risotto"}], "op": ">=", "value": 10, "description": "10 risotto"}},
                {"id": "task_finish_quest", "objective": "Complete demo_m3_serpent", "depends_on": ["task_craft_risotto"],
                 "completion": {"fact": "quest_completed", "args": [{"name": "quest_id", "value": "demo_m3_serpent"}], "op": "==", "value": True, "description": "Done"}},
            ],
        },
        "stage_plans": {
            "task_buy_pepper": {
                "mode": "subgoals", "reason": "Buy 15 brrrr_pepper",
                "subgoals": [
                    {"key": "reach", "parent_key": "", "objective": "Reach Ruberry", "actionable": True, "route": "", "required": False,
                     "completion": {"fact": "object_in_range", "args": [{"name": "object", "value": "ruberry"}], "op": "==", "value": True, "description": "In range"},
                     "steps": [{"control": "move_to", "item": "", "count": 1, "parameters": [], "targets": "kind=ruberry", "value": ""}]},
                    {"key": "open", "parent_key": "", "objective": "Open shop", "actionable": True, "route": "", "required": False,
                     "completion": {"fact": "ui_visible", "args": [{"name": "control", "value": "confirmbutton"}], "op": "==", "value": True, "description": "Open"},
                     "steps": [{"control": "interact", "item": "", "count": 1, "parameters": [], "targets": "kind=ruberry", "value": ""}]},
                    {"key": "fill", "parent_key": "", "objective": "Fill offer", "actionable": True, "route": "", "required": False,
                     "completion": {"fact": "ui_number", "args": [{"name": "control", "value": "npcworthlabel"}], "op": ">=", "value": 75, "description": "Offer"},
                     "steps": [{"control": "ui_click", "item": "", "count": 15, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui item_id=brrrr_pepper panel=stock", "value": ""}]},
                    {"key": "confirm", "parent_key": "", "objective": "Confirm", "actionable": True, "route": "", "required": True,
                     "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "brrrr_pepper"}], "op": ">=", "value": 25, "description": "25 peppers"},
                     "steps": [{"control": "ui_click", "item": "", "count": 1, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui control=confirmbutton", "value": ""}]},
                    {"key": "close", "parent_key": "", "objective": "Close", "actionable": True, "route": "", "required": False,
                     "completion": {"fact": "ui_visible", "args": [{"name": "control", "value": "confirmbutton"}], "op": "==", "value": False, "description": "Closed"},
                     "steps": [{"control": "exit_menu", "item": "", "count": 1, "parameters": [], "targets": "", "value": ""}]},
                ],
            }
        },
    }
    ok_q, errs_q, _ = validate_bundle(quest_snap, quest_bundle, world)
    if not ok_q:
        raise ValueError(f"Gate 1 WS-01 quest item demand failed unexpectedly: {errs_q}")

    # 5. DM-02 crop yield shortfall: needing 21 tomato while planting only 16 tomato_seed
    dm02_crop_snap = copy.deepcopy(base_snap)
    dm02_crop_snap["goal"] = "Harvest 21 tomatoes"
    dm02_crop_snap["players"][0]["inventory"]["tomato_seed"] = 16
    dm02_crop_snap["players"][0]["hotbar"].append("tomato_seed")
    dm02_crop_bundle = {
        "goal_spec": {
            "summary": "Harvest 21 tomatoes",
            "predicates": [{
                "id": "p1", "scope": "player", "player": "player-1", "fact": "item_count",
                "args": [{"name": "item_id", "value": "tomato"}], "op": ">=", "value": 21,
                "description": "Hold 21 tomatoes",
            }],
            "transfers": [],
        },
        "task_plan": {
            "mode": "plan", "reason": "Plant and harvest tomatoes",
            "add_tasks": [
                {"id": "task_plant", "objective": "Plant 16 tomato_seed",
                 "completion": {"fact": "crops_planted", "args": [{"name": "plant_id", "value": "tomato_seed"}], "op": ">=", "value": 16, "description": "16 planted"}},
                {"id": "task_harvest", "objective": "Harvest 21 tomatoes", "depends_on": ["task_plant"],
                 "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "tomato"}], "op": ">=", "value": 21, "description": "21 tomatoes"}},
            ],
        },
        "stage_plans": {},
    }
    _expect_tag(dm02_crop_snap, dm02_crop_bundle, "[DM-02]", "DM-02 crop yield")

    # 6. SP-04 collapsed UI subgoal: interact + ui_click + exit_menu collapsed into one subgoal
    sp04_snap = copy.deepcopy(dm02_coin_snap)
    sp04_snap["world"]["money"] = 500
    sp04_bundle = copy.deepcopy(ws01_bundle)
    sp04_bundle["stage_plans"]["task_buy_seeds"]["subgoals"] = [
        {"key": "collapsed", "parent_key": "", "objective": "Open, buy, and close", "actionable": True, "route": "", "required": True,
         "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "tomato_seed"}], "op": ">=", "value": 3, "description": "3 seeds"},
         "steps": [
             {"control": "interact", "item": "", "count": 1, "parameters": [], "targets": "kind=moar_npc", "value": ""},
             {"control": "ui_click", "item": "", "count": 3, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui item_id=tomato_seed panel=stock", "value": ""},
             {"control": "ui_click", "item": "", "count": 1, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui control=confirmbutton", "value": ""},
             {"control": "exit_menu", "item": "", "count": 1, "parameters": [], "targets": "", "value": ""},
         ]}
    ]
    _expect_tag(sp04_snap, sp04_bundle, "[SP-04]", "SP-04 collapsed UI")

    # 7. Build-time snapshot deduplication check
    sample_scenarios = generate_scenarios(world, count=80, seed=300, escalate_ratio=0.10, multiplayer_ratio=0.35)
    hashes = {snapshot_dedup_key(row["snapshot"]) for row in sample_scenarios}
    if len(hashes) != len(sample_scenarios):
        raise ValueError(f"build_scenarios produced duplicate snapshots: {len(hashes)}/{len(sample_scenarios)} unique")

    print("Gate 1 defect fixtures (WS-04, WS-01, DM-02, SP-04) and scenario dedupe passed")


def _verify_stratified_split(train: list[dict], val: list[dict], meta: list[dict]) -> None:
    """Verify stratified row-level split invariants on the checked-in Model 1 dataset."""
    train_keys = [snapshot_dedup_key(json.loads(r["messages"][1]["content"])) for r in train]
    val_keys = [snapshot_dedup_key(json.loads(r["messages"][1]["content"])) for r in val]
    if len(set(train_keys)) != len(train_keys):
        raise ValueError(f"Duplicate snapshots inside train split: {len(train_keys) - len(set(train_keys))}")
    if len(set(val_keys)) != len(val_keys):
        raise ValueError(f"Duplicate snapshots inside val split: {len(val_keys) - len(set(val_keys))}")
    overlap = set(train_keys) & set(val_keys)
    if overlap:
        raise ValueError(f"Train/val snapshot overlap detected: {len(overlap)} shared snapshot(s)")

    meta_ids = [str(row.get("id") or "") for row in meta]
    if any(not rid for rid in meta_ids) or len(set(meta_ids)) != len(meta_ids):
        raise ValueError("val_meta rows must have non-empty unique IDs")

    total = len(train) + len(val)
    val_frac = len(val) / total
    if not (0.12 <= val_frac <= 0.18):
        raise ValueError(f"Expected ~15% row-level val split (0.12..0.18), got {val_frac:.4f} ({len(val)}/{total})")

    val_categories = {str(row.get("category") or "") for row in meta}
    missing_families = sorted(EXPECTED_GOAL_FAMILIES - val_categories)
    if missing_families:
        raise ValueError(f"Validation split is missing goal families: {missing_families}")

    train_modes = {str(json.loads(r["messages"][1]["content"]).get("mode") or "") for r in train}
    val_modes = {str((row.get("snapshot") or {}).get("mode") or "") for row in meta}
    if train_modes != {"solo", "team"} or val_modes != {"solo", "team"}:
        raise ValueError(f"Both train and val must cover solo and team modes (train={sorted(train_modes)}, val={sorted(val_modes)})")

    review_path = DATASET / "review_accepted.csv"
    if not review_path.is_file():
        raise ValueError(f"Missing {review_path}")
    with review_path.open("r", encoding="utf-8-sig", newline="") as fh:
        review_rows = list(csv.DictReader(fh))
    if len(review_rows) != total:
        raise ValueError(f"review_accepted.csv row count ({len(review_rows)}) != train+val ({total})")
    review_ids = [r["id"] for r in review_rows]
    if len(set(review_ids)) != len(review_ids):
        raise ValueError("review_accepted.csv contains duplicate row IDs")

    stats_path = DATASET / "stats.json"
    if stats_path.is_file():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        if stats.get("split_strategy") != "stratified_row":
            raise ValueError(f"Expected stats.json split_strategy='stratified_row', got {stats.get('split_strategy')!r}")
        if stats.get("train_val_snapshot_overlap") != 0:
            raise ValueError(f"Expected stats.json train_val_snapshot_overlap=0, got {stats.get('train_val_snapshot_overlap')!r}")
        if stats.get("train", {}).get("rows") != len(train) or stats.get("val", {}).get("rows") != len(val):
            raise ValueError("stats.json train/val row counts do not match dataset files")

    print(
        f"Stratified row split passed ({len(train)} train + {len(val)} val = {total}, "
        f"{100 * val_frac:.2f}% val, {len(val_categories)} families, solo+team, 0 snapshot overlap)"
    )


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-only", action="store_true", help="Verify vendored df555005 contracts, v3 Gate 1 fixtures, v3 scenario generator, and Model 2 fixture without re-validating legacy v2_colab_ready rows.")
    args = parser.parse_args(argv)

    world = load_agronauts_world()
    if args.v3_only:
        from .build_scenarios_v3 import generate_v3_scenarios
        v3_sample = generate_v3_scenarios(world, count=60, seed=2099)
        hashes = {snapshot_dedup_key(r["snapshot"]) for r in v3_sample}
        if len(hashes) != len(v3_sample):
            raise ValueError(f"v3 scenario dedupe failed: {len(hashes)}/{len(v3_sample)}")
        if any(not r["snapshot"]["world"].get("unlocked_recipes") for r in v3_sample):
            raise ValueError("v3 scenario generated empty unlocked_recipes")
        _, observations = snapshot_to_observations(v3_sample[0]["snapshot"], world)
        if not brain.gate_states(world.claims, next(iter(observations.values()))):
            raise ValueError("Missing vendored brain gates")
        if not TEACHER_OUTPUT_SCHEMA["properties"] or not JUDGE_OUTPUT_SCHEMA["properties"]:
            raise ValueError("Missing teacher/judge response schemas")
        comp_fixture = verify_compaction_roundtrip(_compaction_fixture(), world)
        if "transfers" in comp_fixture["goal_spec"]:
            raise ValueError("compact_bundle failed on fixture")
        print(f"v3/df555005 check passed: {len(world.valid_item_ids)} items, {len(world.valid_recipe_ids)} recipes, {len(world.claims)} claims, {len(v3_sample)} unique v3 scenarios")
        return 0 if verify_model2_dataset() == 0 else 1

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

    _verify_stratified_split(train, val, meta)
    _verify_compaction_and_gzip(train, val, meta, world)
    _verify_new_gate1_rules(world)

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
