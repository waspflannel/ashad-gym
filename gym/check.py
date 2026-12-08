"""Verify vendored contracts, checked-in datasets, compaction round-trip, gzip I/O, and Gate 1 rules."""
from __future__ import annotations

import copy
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

    # 3. WS-01 container stock ignored when buying tomato_seed
    ws01_snap = copy.deepcopy(base_snap)
    ws01_snap["goal"] = "Harvest 3 tomatoes"
    ws01_snap["world"]["money"] = 500
    ws01_snap["world"]["containers"] = {"rocket_ship": {"tomato_seed": 5}}
    ws01_bundle = {
        "goal_spec": {
            "summary": "Hold 3 tomato_seed",
            "predicates": [{
                "id": "p1", "scope": "player", "player": "player-1", "fact": "item_count",
                "args": [{"name": "item_id", "value": "tomato_seed"}], "op": ">=", "value": 3,
                "description": "Hold 3 tomato_seed",
            }],
            "transfers": [],
        },
        "task_plan": {
            "mode": "plan", "reason": "Buy tomato seeds",
            "add_tasks": [{
                "id": "task_buy_seeds", "objective": "Buy 3 tomato_seed from Moar", "station_key": "moar_npc",
                "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "tomato_seed"}], "op": ">=", "value": 3, "description": "3 tomato_seed"},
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
                     "completion": {"fact": "ui_number", "args": [{"name": "control", "value": "npcworthlabel"}], "op": ">=", "value": 150, "description": "Offer"},
                     "steps": [{"control": "ui_click", "item": "", "count": 3, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui item_id=tomato_seed panel=stock", "value": ""}]},
                    {"key": "confirm", "parent_key": "", "objective": "Confirm", "actionable": True, "route": "", "required": True,
                     "completion": {"fact": "item_count", "args": [{"name": "item_id", "value": "tomato_seed"}], "op": ">=", "value": 3, "description": "3 seeds"},
                     "steps": [{"control": "ui_click", "item": "", "count": 1, "parameters": [{"name": "button", "value": "left"}], "targets": "kind=ui control=confirmbutton", "value": ""}]},
                    {"key": "close", "parent_key": "", "objective": "Close", "actionable": True, "route": "", "required": False,
                     "completion": {"fact": "ui_visible", "args": [{"name": "control", "value": "confirmbutton"}], "op": "==", "value": False, "description": "Closed"},
                     "steps": [{"control": "exit_menu", "item": "", "count": 1, "parameters": [], "targets": "", "value": ""}]},
                ],
            }
        },
    }
    _expect_tag(ws01_snap, ws01_bundle, "[WS-01]", "WS-01 container")

    # 4. DM-02 coin shortfall: buying 3 tomato_seed (150 coins) with only 50 money and no sales
    dm02_coin_snap = copy.deepcopy(ws01_snap)
    dm02_coin_snap["goal"] = "Buy 3 tomato seeds from the shop"
    dm02_coin_snap["world"]["money"] = 50
    dm02_coin_snap["world"]["containers"] = {}
    _expect_tag(dm02_coin_snap, ws01_bundle, "[DM-02]", "DM-02 coins")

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
