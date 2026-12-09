"""Regression tests for Gate 1 owner inference, multi-recipe craft, and sequential crop-wave accounting."""
from __future__ import annotations

import copy

from gym.agronauts_catalog import load_agronauts_world
from gym.schema import validate_bundle


def _base_snapshot(goal: str, players: list[dict], *, unlocked_islands: list[str] | None = None) -> dict:
    islands = unlocked_islands or ["0,0", "1,0"]
    return {
        "goal": goal,
        "player_count": len(players),
        "mode": "team" if len(players) > 1 else "solo",
        "players": players,
        "world": {
            "money": 500,
            "island_tokens": 0,
            "unlocked_islands": islands,
            "unlocked_recipes": [],
            "completed_quests": [],
            "placed_stations": {"rocket_ship": 1, "moar_npc": 1, "moar_station": 1},
            "farm": {
                "tiles_tilled": 0,
                "tiles_watered": 0,
                "tiles_dry": {isl: 0 for isl in islands},
                "tiles_unplanted": {isl: 0 for isl in islands},
                "crops_planted": {},
                "crops_watered": {},
                "crops_harvestable": {},
            },
            "containers": {},
            "gates": {},
        },
        "resource_map": {},
    }


def _player(pid: str, island: str, extra_inv: dict[str, int] | None = None) -> dict:
    inv = {"hatchet": 1, "mattock": 1, "worn_hoe": 1, "watering_plate": 1, **(extra_inv or {})}
    return {
        "id": pid,
        "name": pid.replace("-", " ").title(),
        "island": island,
        "selected_item": "",
        "hotbar": list(inv.keys()),
        "inventory": inv,
        "in_range_players": [],
    }


def _step(control: str, *, item: str = "", count: int = 1, targets: str = "", params: list[dict] | None = None) -> dict:
    return {
        "control": control,
        "item": item,
        "count": count,
        "parameters": params or [],
        "targets": targets,
        "value": "",
    }


def test_cross_player_bridge_handoff_owner_inference() -> None:
    world = load_agronauts_world()
    snap = _base_snapshot(
        "Player 1 gives 4 wheat to Player 2, and Player 2 mills 4 flour",
        [
            _player("player-1", "1,0", {"wheat": 4, "bridge": 2}),
            _player("player-2", "1,0"),
        ],
    )
    snap["world"]["placed_stations"]["mill"] = 1

    bundle = {
        "goal_spec": {
            "summary": "Transfer 4 wheat from player-1 to player-2, bridge 1,0->0,0, and mill 4 flour.",
            "predicates": [
                {
                    "id": "p_flour",
                    "scope": "player",
                    "player": "player-2",
                    "fact": "item_count",
                    "args": [{"name": "item_id", "value": "flour"}],
                    "op": ">=",
                    "value": 4,
                    "description": "Player 2 holds 4 flour.",
                }
            ],
            "transfers": [
                {
                    "id": "wheat_p1_to_p2",
                    "giver": "player-1",
                    "receiver": "player-2",
                    "item_id": "wheat",
                    "count": 4,
                    "description": "Transfer 4 wheat from player-1 to player-2.",
                }
            ],
        },
        "task_plan": {
            "mode": "plan",
            "reason": "Player 1 hands off wheat then bridges 1,0->0,0 so Player 2 crosses and mills flour.",
            "add_tasks": [
                {
                    "id": "task_p1_bridge_to_0_0",
                    "objective": "Player 1 bridges from 1,0 to 0,0 after handoff.",
                    "depends_on": ["xfer_wheat_p1_to_p2_give"],
                    "completion": {
                        "fact": "player_on_island",
                        "args": [{"name": "island", "value": "0,0"}],
                        "op": "==",
                        "value": True,
                        "description": "Bridge placed between 1,0 and 0,0.",
                    },
                },
                {
                    "id": "task_p2_cross_to_0_0",
                    "objective": "Player 2 crosses from 1,0 to 0,0 over the placed bridge.",
                    "depends_on": ["task_p1_bridge_to_0_0", "xfer_wheat_p1_to_p2_take"],
                    "completion": {
                        "fact": "player_on_island",
                        "args": [{"name": "island", "value": "0,0"}],
                        "op": "==",
                        "value": True,
                        "description": "Player 2 is on 0,0.",
                    },
                },
                {
                    "id": "task_mill_flour",
                    "objective": "Mill 2 wheat into 4 flour at mill.",
                    "depends_on": ["task_p2_cross_to_0_0"],
                    "station_key": "mill",
                    "completion": {
                        "fact": "item_count",
                        "args": [{"name": "item_id", "value": "flour"}],
                        "op": ">=",
                        "value": 4,
                        "description": "Hold 4 flour.",
                    },
                },
            ],
        },
        "stage_plans": {
            "xfer_wheat_p1_to_p2_give": {
                "mode": "steps",
                "reason": "Drop 4 wheat to player-2.",
                "steps": [
                    _step("select", item="wheat"),
                    _step("move_to", item="wheat", targets="kind=player player_id=player-2"),
                    _step("drop", item="wheat", count=4),
                ],
            },
            "xfer_wheat_p1_to_p2_take": {
                "mode": "steps",
                "reason": "Collect dropped wheat.",
                "steps": [_step("move_to", targets="kind=ground_item item_id=wheat dropped_by=player-1")],
            },
            "task_p1_bridge_to_0_0": {
                "mode": "steps",
                "reason": "Player 1 places a bridge from 1,0 to 0,0.",
                "steps": [
                    _step("select", item="bridge"),
                    _step("move_to", item="bridge", targets="kind=zone label='island 0,0'"),
                ],
            },
            "task_p2_cross_to_0_0": {
                "mode": "steps",
                "reason": "Player 2 walks across the existing bridge to 0,0.",
                "steps": [_step("move_to", targets="kind=zone label='island 0,0'")],
            },
            "task_mill_flour": {
                "mode": "subgoals",
                "reason": "Mill 4 flour.",
                "subgoals": [
                    {
                        "key": "reach_mill",
                        "parent_key": "",
                        "objective": "Reach mill.",
                        "actionable": True,
                        "route": "",
                        "required": False,
                        "completion": {
                            "fact": "object_in_range",
                            "args": [{"name": "object", "value": "mill"}],
                            "op": "==",
                            "value": True,
                            "description": "In range of mill.",
                        },
                        "steps": [_step("move_to", targets="kind=mill")],
                    },
                    {
                        "key": "open_mill",
                        "parent_key": "",
                        "objective": "Open mill.",
                        "actionable": True,
                        "route": "",
                        "required": False,
                        "completion": {
                            "fact": "ui_visible",
                            "args": [{"name": "control", "value": "craftbutton"}],
                            "op": "==",
                            "value": True,
                            "description": "Mill window open.",
                        },
                        "steps": [_step("interact", targets="kind=mill")],
                    },
                    {
                        "key": "mill_flour",
                        "parent_key": "",
                        "objective": "Craft 2 batches of flour.",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "item_count",
                            "args": [{"name": "item_id", "value": "flour"}],
                            "op": ">=",
                            "value": 4,
                            "description": "Hold 4 flour.",
                        },
                        "steps": [
                            _step("ui_click", targets="kind=ui item_id=flour panel=recipes", params=[{"name": "button", "value": "left"}]),
                            _step("ui_click", count=2, targets="kind=ui control=craftbutton", params=[{"name": "button", "value": "left"}]),
                            _step("wait", count=0),
                        ],
                    },
                    {
                        "key": "close_mill",
                        "parent_key": "",
                        "objective": "Close mill.",
                        "actionable": True,
                        "route": "",
                        "required": False,
                        "completion": {
                            "fact": "ui_visible",
                            "args": [{"name": "control", "value": "craftbutton"}],
                            "op": "==",
                            "value": False,
                            "description": "Mill window closed.",
                        },
                        "steps": [_step("exit_menu")],
                    },
                ],
            },
        },
    }

    ok, errs, hall = validate_bundle(snap, bundle, world)
    assert ok and not errs and not hall, f"Expected valid co-op bridge handoff, got errs={errs}, hall={hall}"

    # Remove player-1's bridge -> must still fail Gate 1 bridge availability
    no_bridge_snap = copy.deepcopy(snap)
    no_bridge_snap["players"][0]["inventory"].pop("bridge")
    no_bridge_snap["players"][0]["hotbar"].remove("bridge")
    ok2, errs2, _ = validate_bundle(no_bridge_snap, bundle, world)
    assert not ok2 and any("no held bridge" in e for e in errs2), f"Expected missing-bridge failure, got {errs2}"


def test_multi_recipe_craft_stage_accounts_each_recipe_separately() -> None:
    world = load_agronauts_world()
    snap = _base_snapshot(
        "Craft 2 dough and 2 tomato_paste at the crafter",
        [_player("player-1", "0,0", {"flour": 4, "sugar": 2, "salt": 4, "tomato_seed": 6})],
        unlocked_islands=["0,0"],
    )
    snap["world"]["placed_stations"]["crafter"] = 1
    snap["world"]["farm"]["tiles_tilled"] = 6
    snap["world"]["farm"]["tiles_unplanted"] = {"0,0": 6}

    bundle = {
        "goal_spec": {
            "summary": "Grow 6 tomatoes, then craft 2 dough and 2 tomato_paste.",
            "predicates": [
                {
                    "id": "p_dough",
                    "scope": "player",
                    "player": "player-1",
                    "fact": "item_count",
                    "args": [{"name": "item_id", "value": "dough"}],
                    "op": ">=",
                    "value": 2,
                    "description": "Hold 2 dough.",
                },
                {
                    "id": "p_paste",
                    "scope": "player",
                    "player": "player-1",
                    "fact": "item_count",
                    "args": [{"name": "item_id", "value": "tomato_paste"}],
                    "op": ">=",
                    "value": 2,
                    "description": "Hold 2 tomato_paste.",
                },
            ],
            "transfers": [],
        },
        "task_plan": {
            "mode": "plan",
            "reason": "Farm 6 tomato_seed for 6 tomato, then craft 2 dough and 2 tomato_paste at crafter.",
            "add_tasks": [
                {
                    "id": "task_farm_tomato",
                    "objective": "Plant, water, wait, and harvest 6 tomato.",
                    "completion": {
                        "fact": "item_count",
                        "args": [{"name": "item_id", "value": "tomato"}],
                        "op": ">=",
                        "value": 6,
                        "description": "Hold 6 tomato.",
                    },
                },
                {
                    "id": "task_craft_both",
                    "objective": "Craft 2 dough and 2 tomato_paste at crafter.",
                    "depends_on": ["task_farm_tomato"],
                    "station_key": "crafter",
                    "completion": {
                        "fact": "item_count",
                        "args": [{"name": "item_id", "value": "tomato_paste"}],
                        "op": ">=",
                        "value": 2,
                        "description": "Hold 2 tomato_paste.",
                    },
                },
            ],
        },
        "stage_plans": {
            "task_farm_tomato": {
                "mode": "subgoals",
                "reason": "Plant, water, wait, and harvest 6 tomato.",
                "subgoals": [
                    {
                        "key": "plant",
                        "parent_key": "",
                        "objective": "Plant 6 tomato_seed.",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "crops_planted",
                            "args": [{"name": "plant_id", "value": "tomato_seed"}],
                            "op": ">=",
                            "value": 6,
                            "description": "6 tomato_seed planted.",
                        },
                        "steps": [
                            _step("select", item="tomato_seed"),
                            _step("use_tile", item="tomato_seed", count=6, targets="kind=tile tilled=true planted=false"),
                        ],
                    },
                    {
                        "key": "water",
                        "parent_key": "",
                        "objective": "Water 6 tomato_seed.",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "crops_watered",
                            "args": [{"name": "plant_id", "value": "tomato_seed"}],
                            "op": ">=",
                            "value": 6,
                            "description": "6 tomato_seed watered.",
                        },
                        "steps": [
                            _step("select", item="watering_plate"),
                            _step("use_tile", item="watering_plate", count=6, targets="kind=tile watered=false"),
                        ],
                    },
                    {
                        "key": "wait",
                        "parent_key": "",
                        "objective": "Wait for 6 tomato_seed.",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "crops_harvestable",
                            "args": [{"name": "plant_id", "value": "tomato_seed"}],
                            "op": ">=",
                            "value": 6,
                            "description": "6 tomato_seed ripe.",
                        },
                        "steps": [_step("wait", count=0)],
                    },
                    {
                        "key": "harvest",
                        "parent_key": "",
                        "objective": "Harvest 6 tomato.",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "item_count",
                            "args": [{"name": "item_id", "value": "tomato"}],
                            "op": ">=",
                            "value": 6,
                            "description": "Hold 6 tomato.",
                        },
                        "steps": [_step("interact", count=0, targets="kind=crop plant_id=tomato_seed")],
                    },
                ],
            },
            "task_craft_both": {
                "mode": "subgoals",
                "reason": "Reach, open crafter, craft 2 dough and 2 tomato_paste, close.",
                "subgoals": [
                    {
                        "key": "reach",
                        "parent_key": "",
                        "objective": "Reach crafter.",
                        "actionable": True,
                        "route": "",
                        "required": False,
                        "completion": {
                            "fact": "object_in_range",
                            "args": [{"name": "object", "value": "crafter"}],
                            "op": "==",
                            "value": True,
                            "description": "In range.",
                        },
                        "steps": [_step("move_to", targets="kind=crafter")],
                    },
                    {
                        "key": "open",
                        "parent_key": "",
                        "objective": "Open crafter.",
                        "actionable": True,
                        "route": "",
                        "required": False,
                        "completion": {
                            "fact": "ui_visible",
                            "args": [{"name": "control", "value": "craftbutton"}],
                            "op": "==",
                            "value": True,
                            "description": "Open.",
                        },
                        "steps": [_step("interact", targets="kind=crafter")],
                    },
                    {
                        "key": "craft_dough",
                        "parent_key": "",
                        "objective": "Craft 2 dough.",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "item_count",
                            "args": [{"name": "item_id", "value": "dough"}],
                            "op": ">=",
                            "value": 2,
                            "description": "Hold 2 dough.",
                        },
                        "steps": [
                            _step("ui_click", targets="kind=ui item_id=dough panel=recipes", params=[{"name": "button", "value": "left"}]),
                            _step("ui_click", count=2, targets="kind=ui control=craftbutton", params=[{"name": "button", "value": "left"}]),
                        ],
                    },
                    {
                        "key": "craft_paste",
                        "parent_key": "",
                        "objective": "Craft 2 tomato_paste.",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "item_count",
                            "args": [{"name": "item_id", "value": "tomato_paste"}],
                            "op": ">=",
                            "value": 2,
                            "description": "Hold 2 tomato_paste.",
                        },
                        "steps": [
                            _step("ui_click", targets="kind=ui item_id=tomato_paste panel=recipes", params=[{"name": "button", "value": "left"}]),
                            _step("ui_click", count=2, targets="kind=ui control=craftbutton", params=[{"name": "button", "value": "left"}]),
                        ],
                    },
                    {
                        "key": "close",
                        "parent_key": "",
                        "objective": "Close crafter.",
                        "actionable": True,
                        "route": "",
                        "required": False,
                        "completion": {
                            "fact": "ui_visible",
                            "args": [{"name": "control", "value": "craftbutton"}],
                            "op": "==",
                            "value": False,
                            "description": "Closed.",
                        },
                        "steps": [_step("exit_menu")],
                    },
                ],
            },
        },
    }

    ok, errs, hall = validate_bundle(snap, bundle, world)
    assert ok and not errs and not hall, f"Expected multi-recipe craft stage to pass, got errs={errs}, hall={hall}"


def test_sequential_harvest_then_replant_wave_accounting() -> None:
    world = load_agronauts_world()
    snap = _base_snapshot(
        "Harvest 9 tomatoes",
        [_player("player-1", "0,0", {"tomato_seed": 6})],
        unlocked_islands=["0,0"],
    )
    snap["world"]["farm"]["tiles_tilled"] = 6
    snap["world"]["farm"]["tiles_unplanted"] = {"0,0": 3}
    snap["world"]["farm"]["crops_planted"] = {"tomato_seed": 3}
    snap["world"]["farm"]["crops_watered"] = {"tomato_seed": 3}
    snap["world"]["farm"]["crops_harvestable"] = {"tomato_seed": 3}

    bundle = {
        "goal_spec": {
            "summary": "Harvest 3 ripe tomatoes then grow 6 more for 9 total.",
            "predicates": [
                {
                    "id": "p_tomato",
                    "scope": "player",
                    "player": "player-1",
                    "fact": "item_count",
                    "args": [{"name": "item_id", "value": "tomato"}],
                    "op": ">=",
                    "value": 9,
                    "description": "Hold 9 tomatoes.",
                }
            ],
            "transfers": [],
        },
        "task_plan": {
            "mode": "plan",
            "reason": "Harvest 3 ripe tomatoes first, then plant and harvest 6 new tomato_seed.",
            "add_tasks": [
                {
                    "id": "task_harvest_wave1",
                    "objective": "Harvest the 3 already-ripe tomato_seed crops.",
                    "completion": {
                        "fact": "item_count",
                        "args": [{"name": "item_id", "value": "tomato"}],
                        "op": ">=",
                        "value": 3,
                        "description": "Hold 3 tomatoes.",
                    },
                },
                {
                    "id": "task_grow_wave2",
                    "objective": "Plant, water, wait, and harvest 6 more tomato_seed to reach 9 tomatoes.",
                    "depends_on": ["task_harvest_wave1"],
                    "completion": {
                        "fact": "item_count",
                        "args": [{"name": "item_id", "value": "tomato"}],
                        "op": ">=",
                        "value": 9,
                        "description": "Hold 9 tomatoes.",
                    },
                },
            ],
        },
        "stage_plans": {
            "task_harvest_wave1": {
                "mode": "steps",
                "reason": "Harvest 3 ripe tomatoes.",
                "steps": [_step("interact", count=0, targets="kind=crop plant_id=tomato_seed")],
            },
            "task_grow_wave2": {
                "mode": "subgoals",
                "reason": "Plant, water, wait, and harvest 6 more tomatoes.",
                "subgoals": [
                    {
                        "key": "plant",
                        "parent_key": "",
                        "objective": "Plant 6 tomato_seed.",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "crops_planted",
                            "args": [{"name": "plant_id", "value": "tomato_seed"}],
                            "op": ">=",
                            "value": 6,
                            "description": "6 tomato_seed planted.",
                        },
                        "steps": [
                            _step("select", item="tomato_seed"),
                            _step("use_tile", item="tomato_seed", count=6, targets="kind=tile tilled=true planted=false"),
                        ],
                    },
                    {
                        "key": "water",
                        "parent_key": "",
                        "objective": "Water 6 tomato_seed.",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "crops_watered",
                            "args": [{"name": "plant_id", "value": "tomato_seed"}],
                            "op": ">=",
                            "value": 6,
                            "description": "6 tomato_seed watered.",
                        },
                        "steps": [
                            _step("select", item="watering_plate"),
                            _step("use_tile", item="watering_plate", count=6, targets="kind=tile watered=false"),
                        ],
                    },
                    {
                        "key": "wait",
                        "parent_key": "",
                        "objective": "Wait for 6 tomato_seed.",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "crops_harvestable",
                            "args": [{"name": "plant_id", "value": "tomato_seed"}],
                            "op": ">=",
                            "value": 6,
                            "description": "6 tomato_seed ripe.",
                        },
                        "steps": [_step("wait", count=0)],
                    },
                    {
                        "key": "harvest",
                        "parent_key": "",
                        "objective": "Harvest 6 more tomatoes.",
                        "actionable": True,
                        "route": "",
                        "required": True,
                        "completion": {
                            "fact": "item_count",
                            "args": [{"name": "item_id", "value": "tomato"}],
                            "op": ">=",
                            "value": 9,
                            "description": "Hold 9 tomatoes.",
                        },
                        "steps": [_step("interact", count=0, targets="kind=crop plant_id=tomato_seed")],
                    },
                ],
            },
        },
    }

    ok, errs, hall = validate_bundle(snap, bundle, world)
    assert ok and not errs and not hall, f"Expected two-wave harvest-then-replant to pass, got errs={errs}, hall={hall}"

    # Only 5 seeds available for wave 2 -> must still fail [DM-02] seed supply mismatch
    short_seed_snap = copy.deepcopy(snap)
    short_seed_snap["players"][0]["inventory"]["tomato_seed"] = 5
    ok2, errs2, _ = validate_bundle(short_seed_snap, bundle, world)
    assert not ok2 and any("[DM-02] seed supply mismatch" in e for e in errs2), f"Expected seed shortage error, got {errs2}"
