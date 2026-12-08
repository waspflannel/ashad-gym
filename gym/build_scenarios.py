"""Stage 1 of Model 1 V2 Data Pipeline: generate thorough, realistic Agronauts scenarios.

Reads the live Agronauts Godot catalog (items, recipes, buildings, crops, saplings,
mills, shops, quests, islands, natural resources) and builds a diverse set of
`(goal, world_state)` snapshots matching `ashad.model1.snapshot()` across every gameplay
category, state permutation, multiplayer coordination pattern, and realistic escalation case.

Outputs:
  - `scenarios.jsonl` (canonical structured rows for Stage 2 `fill_plans.py`)
  - `scenarios.csv`   (readable spreadsheet view for human review before any LLM calls)
  - `scenarios_stats.json`
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
from typing import Any

from vendor import brain
from vendor.model1 import BASE_STATIONS
from .agronauts_catalog import AgronautsWorld, load_agronauts_world
from .review_csv import write_json, write_jsonl, write_review_csv
from .schema import snapshot_to_observations

MEADOW_SCENES = ("fillow_tree", "small_fillow_tree", "Rock", "big_rock")


def _pretty(ident: str) -> str:
    return ident.replace("_", " ")


def _item_phrase(world: AgronautsWorld, item_id: str, rng: random.Random, *, plural: bool = False) -> str:
    info = world.items_by_id.get(item_id) or {}
    display = str(info.get("name") or _pretty(item_id)).lower()
    raw = _pretty(item_id)
    base = rng.choice([display, raw, item_id]) if rng.random() < 0.2 else rng.choice([display, raw])
    if plural and not base.endswith("s") and "_" not in base:
        if base.endswith("y") and len(base) > 3:
            return base[:-1] + "ies"
        if base.endswith(("ch", "sh", "x", "o")):
            return base + "es"
        return base + "s"
    return base


def _default_tools(world: AgronautsWorld) -> dict[str, str]:
    preferred = {
        "tool_axe": "hatchet",
        "tool_pickaxe": "mattock",
        "tool_hoe": "worn_hoe",
        "tool_water_can": "watering_plate",
        "tool_fishing_rod": "string_on_a_stick",
    }
    picks: dict[str, str] = {}
    for use, cands in world.tools_by_use.items():
        if not cands:
            continue
        pref = preferred.get(use)
        picks[use] = pref if pref in cands else cands[0]
    return picks


def _has_island_shop(world: AgronautsWorld, item_id: str) -> bool:
    return any(bool(e.get("islands")) for e in (world.shops_by_item.get(item_id) or ()))


def _ensure_solvable_ingredients(
    world: AgronautsWorld,
    target_items: list[str],
    p1_inv: dict[str, int],
    farm: dict[str, Any],
    unlocked_islands: list[str],
    *,
    qty_scale: int = 2,
) -> None:
    """Walk transitive recipes/mills/crops/saplings and ensure sourceless items or seeds/saplings are supplied."""
    visited: set[str] = set()
    queue = list(target_items)
    planted = farm.get("crops_planted") or {}
    while queue:
        iid = queue.pop()
        if not iid or iid in visited:
            continue
        visited.add(iid)
        if iid in world.recipes_by_item:
            rec = world.recipes_by_item[iid][0]
            for ing, q in rec["ingredients"]:
                need = max(1, int(q) * qty_scale)
                has_route = (
                    ing in world.gather_by_item
                    or ing in world.recipes_by_item
                    or ing in world.mills_by_output
                    or _has_island_shop(world, ing)
                    or ing in world.crops_by_output
                    or ing in world.saplings_by_fruit
                )
                if not has_route and ing not in p1_inv:
                    p1_inv[ing] = need
                elif ing in world.crops_by_output:
                    seed_id = world.crops_by_output[ing]["seed"]
                    if seed_id != "wheat_seed" and not _has_island_shop(world, seed_id) and seed_id not in p1_inv and seed_id not in planted:
                        p1_inv[seed_id] = max(2, need)
                    elif _has_island_shop(world, seed_id):
                        for e in world.shops_by_item.get(seed_id) or ():
                            for isl in e.get("islands") or ():
                                if isl not in unlocked_islands:
                                    unlocked_islands.append(isl)
                elif ing in world.saplings_by_fruit:
                    sap_id = world.saplings_by_fruit[ing]["sapling"]
                    if not _has_island_shop(world, sap_id) and sap_id not in p1_inv and sap_id not in planted:
                        p1_inv[sap_id] = 1
                    elif _has_island_shop(world, sap_id):
                        for e in world.shops_by_item.get(sap_id) or ():
                            for isl in e.get("islands") or ():
                                if isl not in unlocked_islands:
                                    unlocked_islands.append(isl)
                elif _has_island_shop(world, ing):
                    for e in world.shops_by_item.get(ing) or ():
                        for isl in e.get("islands") or ():
                            if isl not in unlocked_islands:
                                unlocked_islands.append(isl)
                queue.append(ing)
        if iid in world.mills_by_output:
            in_item = world.mills_by_output[iid]["input_item"]
            if in_item in world.crops_by_output:
                seed_id = world.crops_by_output[in_item]["seed"]
                if seed_id != "wheat_seed" and not _has_island_shop(world, seed_id) and seed_id not in p1_inv and seed_id not in planted:
                    p1_inv[seed_id] = max(2, qty_scale)
                elif _has_island_shop(world, seed_id):
                    for e in world.shops_by_item.get(seed_id) or ():
                        for isl in e.get("islands") or ():
                            if isl not in unlocked_islands:
                                unlocked_islands.append(isl)
            queue.append(in_item)


def _needed_natural_scenes(world: AgronautsWorld, items: list[str]) -> set[str]:
    scenes: set[str] = set()
    visited: set[str] = set()

    def walk(iid: str) -> None:
        if not iid or iid in visited:
            return
        visited.add(iid)
        for src in world.gather_by_item.get(iid) or []:
            if not src.get("diggable") and src["scene"] in world.natural_resource_scenes:
                scenes.add(src["scene"])
        if iid in world.mills_by_output:
            walk(world.mills_by_output[iid]["input_item"])
        for rec in world.recipes_by_item.get(iid) or []:
            for ing, _ in rec["ingredients"]:
                walk(ing)
            st = rec.get("station")
            if st and st in world.buildings_by_scene:
                for ing, _ in world.buildings_by_scene[st]["ingredients"]:
                    walk(ing)

    for it in items:
        walk(it)
    return scenes


def _build_resource_map(
    world: AgronautsWorld,
    rng: random.Random,
    *,
    unlocked_islands: list[str],
    extra_scenes: set[str] | None = None,
    deplete_home_scenes: set[str] | None = None,
) -> dict[str, dict[str, int]]:
    rmap: dict[str, dict[str, int]] = {}
    deplete = deplete_home_scenes or set()
    alt_islands = [isl for isl in unlocked_islands if isl != "0,0"]
    all_scenes = list(dict.fromkeys([*MEADOW_SCENES, *sorted(extra_scenes or ())]))
    for sc in all_scenes:
        if sc not in world.natural_resource_scenes:
            continue
        by_isl: dict[str, int] = {}
        if sc in deplete:
            by_isl["0,0"] = 0
            for isl in (alt_islands or ["1,0"])[:2]:
                by_isl[isl] = rng.randint(2, 7)
        else:
            by_isl["0,0"] = rng.randint(2, 7)
            for isl in alt_islands[:2]:
                by_isl[isl] = rng.randint(1, 6)
        rmap[sc] = by_isl
    return rmap


def _make_snapshot(
    world: AgronautsWorld,
    rng: random.Random,
    *,
    goal: str,
    player_count: int,
    unlocked_islands: list[str] | None = None,
    money: int | None = None,
    island_tokens: int | None = None,
    unlocked_recipes: list[str] | None = None,
    completed_quests: list[str] | None = None,
    placed_stations: dict[str, int] | None = None,
    resource_map: dict[str, dict[str, int]] | None = None,
    farm: dict | None = None,
    containers: dict[str, dict[str, int]] | None = None,
    gates: dict[str, bool] | None = None,
    player_inventories: list[dict[str, int]] | None = None,
    player_islands: list[str] | None = None,
    backpack_only_items: list[set[str]] | None = None,
    omit_base_tools: bool = False,
) -> dict:
    tools = _default_tools(world)
    base_tools = [] if omit_base_tools else [t for k in ("tool_axe", "tool_pickaxe", "tool_hoe", "tool_water_can") if (t := tools.get(k))]
    if unlocked_islands is not None:
        unlocked = list(dict.fromkeys(unlocked_islands))
    elif rng.random() < 0.25:
        unlocked = ["0,0"] if rng.random() < 0.5 else ["0,0", "0,-1"]
    else:
        unlocked = ["0,0", "0,-1", "1,0"]
    p_islands = player_islands or ["0,0"] * player_count
    p_invs = player_inventories or [{} for _ in range(player_count)]
    bp_only = backpack_only_items or [set() for _ in range(player_count)]

    players = []
    for idx in range(player_count):
        pid = f"player-{idx + 1}"
        isl = p_islands[idx] if idx < len(p_islands) else "0,0"
        inv = {t: 1 for t in base_tools}
        for k, v in (p_invs[idx] if idx < len(p_invs) else {}).items():
            if int(v) > 0:
                inv[k] = int(v)
        hidden = bp_only[idx] if idx < len(bp_only) else set()
        hotbar = [t for t in base_tools if t not in hidden]
        for extra in inv:
            if extra not in hotbar and extra not in hidden and len(hotbar) < 9:
                hotbar.append(extra)
        in_range = [
            f"player-{j + 1}"
            for j in range(player_count)
            if j != idx and (p_islands[j] if j < len(p_islands) else "0,0") == isl and rng.random() < 0.4
        ]
        selected = (rng.choice(hotbar) if rng.random() < 0.85 else "") if hotbar else ""
        players.append({
            "id": pid,
            "name": f"Player {idx + 1}",
            "island": isl,
            "selected_item": selected,
            "hotbar": hotbar[:9],
            "inventory": inv,
            "in_range_players": in_range,
        })

    rmap = (
        _build_resource_map(world, rng, unlocked_islands=unlocked)
        if resource_map is None
        else resource_map
    )
    stations = dict(BASE_STATIONS)
    if placed_stations:
        stations.update({k: int(v) for k, v in placed_stations.items() if int(v) > 0})

    farm_state = {
        "tiles_tilled": 0,
        "tiles_watered": 0,
        "tiles_dry": {isl: 0 for isl in unlocked},
        "tiles_unplanted": {isl: 0 for isl in unlocked},
        "crops_planted": {},
        "crops_watered": {},
        "crops_harvestable": {},
    }
    if farm:
        farm_state.update(farm)

    if containers is not None:
        cont = containers
    elif rng.random() < 0.25:
        cont = {}
    else:
        cont = {"rocket_ship": {"wheat_seed": 10}}

    resolved_money = (0 if rng.random() < 0.25 else rng.randint(50, 600)) if money is None else int(money)
    resolved_tokens = (0 if rng.random() < 0.35 else rng.randint(0, 3)) if island_tokens is None else int(island_tokens)

    snap = {
        "goal": goal,
        "player_count": player_count,
        "mode": "solo" if player_count == 1 else "team",
        "players": players,
        "world": {
            "money": resolved_money,
            "island_tokens": resolved_tokens,
            "unlocked_islands": unlocked,
            "unlocked_recipes": sorted(set(unlocked_recipes or [])),
            "completed_quests": sorted(set(completed_quests or [])),
            "placed_stations": stations,
            "farm": farm_state,
            "containers": cont,
            "gates": {},
        },
        "resource_map": rmap,
    }
    _, observations = snapshot_to_observations(snap, world)
    gate_map = brain.gate_states(world.claims, observations[players[0]["id"]])
    if gates:
        gate_map.update(gates)
    snap["world"]["gates"] = gate_map
    return snap


def _scenario_row(
    seq: int,
    *,
    category: str,
    family: str,
    holdout_group: str,
    snapshot: dict,
    expect_escalate: bool = False,
    target_items: list[str] | None = None,
    target_buildings: list[str] | None = None,
    target_quests: list[str] | None = None,
    state_tag: str = "",
) -> dict:
    return {
        "id": f"scn_{seq:05d}",
        "category": category,
        "family": family,
        "holdout_group": holdout_group,
        "expect_escalate": expect_escalate,
        "state_tag": state_tag,
        "target_items": sorted(set(target_items or ())),
        "target_buildings": sorted(set(target_buildings or ())),
        "target_quests": sorted(set(target_quests or ())),
        "snapshot": snapshot,
    }


# ---------------------------------------------------------------------------
# Category scenario generators (full Agronauts catalog coverage)
# ---------------------------------------------------------------------------

def _gen_gather(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    gather_items = sorted({
        iid for info in world.natural_resource_scenes.values()
        for iid in info["drops"]
        if iid in world.valid_item_ids
    })
    if not gather_items:
        return None
    item_id = rng.choice(gather_items)
    sources = [s for s in world.gather_by_item.get(item_id, []) if not s.get("diggable")]
    if not sources:
        return None
    src = rng.choice(sources)
    scene = src["scene"]
    qty = rng.randint(3, 18)
    state_tag = rng.choice(["fresh", "partial_held", "depleted_home_has_bridge", "depleted_home_craft_bridge", "tool_in_backpack"])
    pcount = 2 if multiplayer else 1

    p1_inv: dict[str, int] = {}
    p2_inv: dict[str, int] = {}
    bp_only: list[set[str]] = [set() for _ in range(pcount)]
    placed: dict[str, int] = {}
    deplete: set[str] = set()

    if state_tag == "partial_held":
        held = rng.randint(1, max(1, qty - 1))
        if multiplayer and rng.random() < 0.5:
            p2_inv[item_id] = held
        else:
            p1_inv[item_id] = held
    elif state_tag == "depleted_home_has_bridge":
        deplete.add(scene)
        p1_inv["bridge"] = rng.randint(2, 4)
    elif state_tag == "depleted_home_craft_bridge":
        deplete.add(scene)
        placed.update({"crafter": 1, "fillow_loom": 1})
    elif state_tag == "tool_in_backpack":
        tools = _default_tools(world)
        req_tool = tools.get(src.get("tool_required") or "tool_axe")
        if req_tool:
            for idx in range(pcount):
                bp_only[idx].add(req_tool)

    unlocked = ["0,0", "0,-1", "1,0"]
    rmap = _build_resource_map(world, rng, unlocked_islands=unlocked, extra_scenes={scene}, deplete_home_scenes=deplete)
    name = _item_phrase(world, item_id, rng, plural=(qty > 1))
    solo_phrases = [
        f"Collect {qty} {name}",
        f"Grab {qty} {name} for me",
        f"I need at least {qty} {name} in inventory",
        f"Go gather {qty} {name}",
        f"Stock up on {qty} {name}",
    ]
    team_phrases = [
        f"Work together to gather {qty} {name}",
        f"Collect {qty} {name} as a team",
        f"Split up and get {qty} {name} total",
        f"We need {qty} {name} between both players",
    ]
    goal = rng.choice(team_phrases if multiplayer else solo_phrases)
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
        placed_stations=placed, resource_map=rmap,
        player_inventories=[p1_inv, p2_inv][:pcount], backpack_only_items=bp_only,
    )
    return {
        "category": "gather", "family": f"gather:{item_id}", "holdout_group": item_id,
        "snapshot": snap, "target_items": [item_id], "state_tag": state_tag,
    }


def _gen_farm(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    pcount = 2 if multiplayer else 1
    if world.saplings_by_fruit and rng.random() < 0.18:
        fruit = rng.choice(sorted(world.saplings_by_fruit))
        sap_id = world.saplings_by_fruit[fruit]["sapling"]
        qty = rng.choice([2, 3, 4, 6])
        state_tag = rng.choice(["fresh_buy_or_held", "has_sapling", "sapling_in_backpack", "planted", "ripe"])
        p1_inv: dict[str, int] = {}
        bp_only: list[set[str]] = [set() for _ in range(pcount)]
        farm: dict[str, Any] = {}
        placed: dict[str, int] = {}
        if state_tag == "has_sapling" or (state_tag == "fresh_buy_or_held" and not _has_island_shop(world, sap_id)):
            p1_inv[sap_id] = 1
        elif state_tag == "sapling_in_backpack":
            p1_inv[sap_id] = 1
            bp_only[0].add(sap_id)
        elif state_tag == "planted":
            farm["crops_planted"] = {sap_id: 1}
        elif state_tag == "ripe":
            farm["crops_planted"] = {sap_id: 1}
            farm["crops_harvestable"] = {sap_id: 1}
        else:
            placed.update({"crafter": 1, "fillow_loom": 1})
            p1_inv["bridge"] = 2

        fname = _item_phrase(world, fruit, rng, plural=(qty > 1))
        goal = rng.choice([
            f"Grow and harvest {qty} {fname}",
            f"Get {qty} {fname} from a {_pretty(sap_id)}",
            f"Harvest {qty} {fname} for me",
        ])
        unlocked_farm = ["0,0", "0,-1"] if (state_tag == "fresh_buy_or_held" and _has_island_shop(world, sap_id)) else None
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked_farm, money=rng.randint(350, 900),
            placed_stations=placed, farm=farm, player_inventories=[p1_inv, {}][:pcount], backpack_only_items=bp_only,
        )
        return {
            "category": "farm", "family": f"farm:{fruit}", "holdout_group": fruit,
            "snapshot": snap, "target_items": [fruit, sap_id], "state_tag": state_tag,
        }

    crops = sorted(world.crops_by_output)
    if not crops:
        return None
    crop_id = rng.choice(crops)
    cinfo = world.crops_by_output[crop_id]
    seed_id = cinfo["seed"]
    plants = rng.randint(2, 6)
    qty = plants * max(1, int(cinfo["average_drop"]))
    state_tag = rng.choice(["untilled_has_seeds", "untilled_buy_or_ship", "tilled_unplanted", "planted_dry", "watered_growing", "ripe"])

    p1_inv = {}
    farm = {}
    placed = {}
    if state_tag == "untilled_has_seeds":
        p1_inv[seed_id] = plants + rng.randint(0, 2)
    elif state_tag == "untilled_buy_or_ship":
        if seed_id != "wheat_seed" and not _has_island_shop(world, seed_id):
            p1_inv[seed_id] = plants
        else:
            p1_inv["bridge"] = 2
    elif state_tag == "tilled_unplanted":
        p1_inv[seed_id] = plants
        farm = {"tiles_tilled": plants, "tiles_unplanted": {"0,0": plants, "1,0": 0}, "tiles_dry": {"0,0": plants, "1,0": 0}}
    elif state_tag == "planted_dry":
        farm = {"tiles_tilled": plants, "tiles_dry": {"0,0": plants, "1,0": 0}, "crops_planted": {seed_id: plants}, "crops_watered": {seed_id: 0}}
    elif state_tag == "watered_growing":
        farm = {"tiles_tilled": plants, "tiles_watered": plants, "crops_planted": {seed_id: plants}, "crops_watered": {seed_id: plants}}
    elif state_tag == "ripe":
        farm = {
            "tiles_tilled": plants, "tiles_watered": plants,
            "crops_planted": {seed_id: plants}, "crops_watered": {seed_id: plants}, "crops_harvestable": {seed_id: plants},
        }

    water_only = state_tag in ("untilled_has_seeds", "tilled_unplanted", "planted_dry") and rng.random() < 0.25
    cname = _item_phrase(world, crop_id, rng, plural=(qty > 1))
    sname = _item_phrase(world, seed_id, rng, plural=(plants > 1))
    if water_only:
        goal = rng.choice([
            f"Plant and water {plants} {sname}",
            f"Get {plants} {sname} planted and watered on the farm",
        ])
    else:
        goal = rng.choice([
            f"Farm and harvest {qty} {cname}",
            f"Grow {cname} until we have {qty}",
            f"Harvest {qty} {cname} from the farm",
            f"We need {qty} {cname} — grow and harvest them",
        ])
    unlocked_crop = ["0,0", "0,-1"] if (state_tag == "untilled_buy_or_ship" and _has_island_shop(world, seed_id)) else None
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked_crop, money=rng.randint(250, 750),
        placed_stations=placed, farm=farm, player_inventories=[p1_inv, {}][:pcount],
    )
    return {
        "category": "farm", "family": f"farm:{crop_id}", "holdout_group": crop_id,
        "snapshot": snap, "target_items": [crop_id, seed_id], "state_tag": state_tag,
    }


def _gen_build(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    buildings = [b for b in world.buildings_by_scene.values() if b["ingredients"]]
    if not buildings:
        return None
    binfo = rng.choice(buildings)
    scene = binfo["scene"]
    pcount = 2 if multiplayer else 1
    state_tag = rng.choice(["fresh", "partial_mats", "ready_to_place", "depleted_home_mats"])

    p1_inv: dict[str, int] = {}
    p2_inv: dict[str, int] = {}
    unlocked_recipes = [binfo["recipe_id"]] if binfo["locked"] else []
    needed_ings = [i for i, _ in binfo["ingredients"]]
    extra_scenes = _needed_natural_scenes(world, needed_ings)
    deplete: set[str] = set()

    if state_tag == "ready_to_place":
        for ing, q in binfo["ingredients"]:
            p1_inv[ing] = q
    elif state_tag == "partial_mats":
        for ing, q in binfo["ingredients"]:
            if rng.random() < 0.6:
                amt = rng.randint(1, q)
                if multiplayer and rng.random() < 0.5:
                    p2_inv[ing] = amt
                else:
                    p1_inv[ing] = amt
    elif state_tag == "depleted_home_mats":
        if extra_scenes:
            deplete.add(rng.choice(sorted(extra_scenes)))
        p1_inv["bridge"] = 2

    # Ensure intermediate crafting stations exist if a building uses crafted ingredients
    placed: dict[str, int] = {}
    for ing, _ in binfo["ingredients"]:
        for rec in world.recipes_by_item.get(ing) or []:
            if rec.get("station"):
                placed[rec["station"]] = 1
                if rec["locked"]:
                    unlocked_recipes.append(rec["id"])

    unlocked_islands = ["0,0", "0,-1", "1,0"]
    rmap = _build_resource_map(world, rng, unlocked_islands=unlocked_islands, extra_scenes=extra_scenes, deplete_home_scenes=deplete)
    bname = rng.choice([binfo["display_name"].lower(), _pretty(scene)])
    goal = rng.choice([
        f"Build a {bname}",
        f"Construct and place a {bname} on the island",
        f"Set up 1 {bname} for us",
        f"Can you build a {bname}?",
    ])
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked_islands,
        money=rng.randint(300, 1200), unlocked_recipes=unlocked_recipes,
        placed_stations=placed, resource_map=rmap, player_inventories=[p1_inv, p2_inv][:pcount],
    )
    return {
        "category": "build", "family": f"build:{scene}", "holdout_group": scene,
        "snapshot": snap, "target_buildings": [scene], "target_items": needed_ings, "state_tag": state_tag,
    }


def _gen_craft(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    all_recipes = [
        rec for recs in world.recipes_by_item.values()
        for rec in recs
        if rec.get("station") and rec.get("ingredients")
    ]
    if not all_recipes:
        return None
    rec = rng.choice(all_recipes)
    item_id = rec["crafted_item"]
    station = rec["station"]
    qty = rng.choice([1, 1, 2, 3])
    pcount = 2 if multiplayer else 1
    state_tag = rng.choice(["station_missing", "station_placed", "partial_ingredients", "ingredients_ready", "farm_in_progress"])

    p1_inv: dict[str, int] = {}
    p2_inv: dict[str, int] = {}
    placed: dict[str, int] = {}
    farm: dict[str, Any] = {}
    unlocked_recipes: list[str] = []
    if rec["locked"]:
        unlocked_recipes.append(rec["id"])

    # Unlock any transitive locked ingredient recipes so the scenario is genuinely solvable
    def _collect_locked(iid: str, seen: set[str]) -> None:
        if iid in seen:
            return
        seen.add(iid)
        for r in world.recipes_by_item.get(iid) or []:
            if r["locked"]:
                unlocked_recipes.append(r["id"])
            st = r.get("station")
            if st and world.buildings_by_scene.get(st, {}).get("locked"):
                placed[st] = 1
            for ing, _ in r["ingredients"]:
                _collect_locked(ing, seen)

    _collect_locked(item_id, set())

    if state_tag != "station_missing" or world.buildings_by_scene.get(station, {}).get("locked"):
        placed[station] = 1
    for helper_st in ("crafter", "fillow_loom", "mill"):
        if helper_st != station and rng.random() < 0.4:
            placed[helper_st] = 1

    batches = max(1, (qty + rec["crafted_count"] - 1) // max(1, rec["crafted_count"]))
    for ing, ing_q in rec["ingredients"]:
        total_need = ing_q * batches
        if state_tag == "ingredients_ready":
            p1_inv[ing] = total_need
        elif state_tag == "partial_ingredients" and rng.random() < 0.65:
            amt = rng.randint(1, total_need)
            if multiplayer and rng.random() < 0.5:
                p2_inv[ing] = amt
            else:
                p1_inv[ing] = amt
        elif state_tag == "farm_in_progress":
            if ing in world.crops_by_output:
                s = world.crops_by_output[ing]["seed"]
                farm.setdefault("crops_planted", {})[s] = total_need
                farm.setdefault("crops_watered", {})[s] = total_need
                if rng.random() < 0.5:
                    farm.setdefault("crops_harvestable", {})[s] = total_need
            elif ing in world.saplings_by_fruit:
                sap = world.saplings_by_fruit[ing]["sapling"]
                farm.setdefault("crops_planted", {})[sap] = 1
                farm.setdefault("crops_harvestable", {})[sap] = 1
        # If an ingredient has no gather/recipe/shop/farm source in meadow, supply seeds or ingredient so it's solvable
        has_route = (
            ing in world.gather_by_item
            or ing in world.recipes_by_item
            or ing in world.mills_by_output
            or _has_island_shop(world, ing)
            or ing in world.crops_by_output
            or ing in world.saplings_by_fruit
        )
        if not has_route and ing not in p1_inv:
            p1_inv[ing] = total_need
        elif ing in world.crops_by_output:
            seed_id = world.crops_by_output[ing]["seed"]
            if seed_id != "wheat_seed" and not _has_island_shop(world, seed_id) and seed_id not in p1_inv and seed_id not in (farm.get("crops_planted") or {}):
                p1_inv[seed_id] = max(2, total_need)
        elif ing in world.saplings_by_fruit:
            sap_id = world.saplings_by_fruit[ing]["sapling"]
            if not _has_island_shop(world, sap_id) and sap_id not in p1_inv and sap_id not in (farm.get("crops_planted") or {}):
                p1_inv[sap_id] = 1

    unlocked_islands = sorted(world.island_info.keys())[: max(3, min(5, len(world.island_info)))]
    _ensure_solvable_ingredients(world, [item_id], p1_inv, farm, unlocked_islands, qty_scale=batches)
    if rng.random() < 0.45 or "0,-1" in unlocked_islands:
        p1_inv.setdefault("bridge", rng.randint(1, 3))
    extra_scenes = _needed_natural_scenes(world, [item_id])
    rmap = _build_resource_map(world, rng, unlocked_islands=unlocked_islands, extra_scenes=extra_scenes)

    iname = _item_phrase(world, item_id, rng, plural=(qty > 1))
    verb = "Bake" if "oven" in station else ("Smelt" if "furnace" in station else "Craft")
    goal = rng.choice([
        f"{verb} {qty} {iname}",
        f"Make {qty} {iname}",
        f"Produce {qty} {iname} at the {_pretty(station)}",
        f"Let's get {qty} {iname} crafted" if multiplayer else f"I need {qty} {iname} crafted",
    ])
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked_islands,
        money=rng.randint(400, 1500), unlocked_recipes=unlocked_recipes,
        placed_stations=placed, resource_map=rmap, farm=farm or None,
        player_inventories=[p1_inv, p2_inv][:pcount],
    )
    return {
        "category": "craft", "family": f"craft:{item_id}", "holdout_group": item_id,
        "snapshot": snap, "target_items": [item_id], "target_buildings": [station], "state_tag": state_tag,
    }


def _gen_mill(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    if not world.mills_by_output:
        return None
    out_item = rng.choice(sorted(world.mills_by_output))
    minfo = world.mills_by_output[out_item]
    in_item = minfo["input_item"]
    station = minfo["station"]
    qty = rng.choice([2, 3, 4, 6])
    pcount = 2 if multiplayer else 1
    state_tag = rng.choice(["mill_ready_has_input", "mill_ready_need_input", "build_mill_first"])

    p1_inv: dict[str, int] = {}
    placed: dict[str, int] = {}
    if state_tag in ("mill_ready_has_input", "mill_ready_need_input"):
        placed[station] = 1
    unlocked_mill: list[str] | None = None
    if state_tag == "mill_ready_has_input":
        p1_inv[in_item] = qty
    elif in_item in world.crops_by_output:
        seed_id = world.crops_by_output[in_item]["seed"]
        if seed_id != "wheat_seed" and not _has_island_shop(world, seed_id):
            p1_inv[seed_id] = qty
        elif _has_island_shop(world, seed_id):
            unlocked_mill = ["0,0", "0,-1"]
            p1_inv["bridge"] = 2

    oname = _item_phrase(world, out_item, rng, plural=(qty > 1))
    goal = rng.choice([
        f"Mill {qty} {oname}",
        f"Make {qty} {oname} using the {_pretty(station)}",
        f"Grind {_pretty(in_item)} into {qty} {oname}",
    ])
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked_mill,
        money=rng.randint(250, 700), placed_stations=placed,
        player_inventories=[p1_inv, {}][:pcount],
    )
    return {
        "category": "mill", "family": f"mill:{out_item}", "holdout_group": out_item,
        "snapshot": snap, "target_items": [out_item, in_item], "target_buildings": [station], "state_tag": state_tag,
    }


def _gen_shop(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    shop_items = [iid for iid in sorted(world.shops_by_item) if _has_island_shop(world, iid)]
    if not shop_items:
        return None
    item_id = rng.choice(shop_items)
    shop = rng.choice([e for e in world.shops_by_item[item_id] if e.get("islands")])
    qty = rng.choice([1, 2, 3, 5])
    cost = max(10, int(shop["cost"] or 10)) * qty
    pcount = 2 if multiplayer else 1
    state_tag = rng.choice(["has_money_same_island", "has_money_cross_island", "need_to_sell_first"])

    shop_islands = shop["islands"] or ["0,0"]
    unlocked = list(dict.fromkeys(["0,0", "0,-1", "1,0", *shop_islands]))
    p1_inv: dict[str, int] = {}
    if state_tag == "has_money_cross_island":
        p1_inv["bridge"] = 2
        money = cost + rng.randint(50, 300)
        p_islands = ["0,0"] * pcount
    elif state_tag == "need_to_sell_first":
        money = max(0, cost // 3)
        # Supply sellable items so player can barter for enough money
        sellables = [
            (iid, int(info["definition"]["worth"]))
            for iid, info in world.items_by_id.items()
            if type(info["definition"].get("worth")) is int and info["definition"]["worth"] >= 15
        ]
        if sellables:
            s_id, s_worth = rng.choice(sellables)
            p1_inv[s_id] = max(2, (cost // s_worth) + 2)
        p1_inv["bridge"] = 2
        p_islands = ["0,0"] * pcount
    else:
        money = cost + rng.randint(50, 400)
        p_islands = [shop_islands[0]] * pcount

    iname = _item_phrase(world, item_id, rng, plural=(qty > 1))
    goal = rng.choice([
        f"Buy {qty} {iname} from {shop['npc']}",
        f"Go purchase {qty} {iname} at the shop",
        f"Pick up {qty} {iname} from {shop['npc']}'s store",
    ])
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
        money=money, player_inventories=[p1_inv, {}][:pcount], player_islands=p_islands,
    )
    return {
        "category": "shop", "family": f"shop:{item_id}", "holdout_group": item_id,
        "snapshot": snap, "target_items": [item_id], "state_tag": state_tag,
    }


def _gen_quest_or_island(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    pcount = 2 if multiplayer else 1
    impossible_quests = {
        c["subject"].removeprefix("quest:")
        for c in world.claims
        if c.get("subject", "").startswith("quest:")
        and ("impossible_condition.gd" in (c.get("note") or "") or "no NPC or quest in the game's resources gives it" in (c.get("note") or ""))
    }
    quests = [
        g for g in (world.catalog.get("goals") or [])
        if g.get("kind") == "quest" and g.get("id") and g["id"] not in impossible_quests
        and not g["id"].startswith("demo_")
    ]
    if quests and rng.random() < 0.55:
        q = rng.choice(quests)
        qid = q["id"]
        qname = q.get("name") or _pretty(qid)
        completed = list(q.get("prerequisites") or [])
        unlocked = ["0,0", "0,-1", "1,0"]
        unlocked_recs = [r["id"] for recs in world.recipes_by_item.values() for r in recs if r["locked"]]
        p1_inv_q: dict[str, int] = {"bridge": 2}
        # Supply quest item ingredients if sourceless
        for req in q.get("requirements") or []:
            for m in re.finditer(r'&"(\w+)":\s*(\d+)', str(req.get("required_items") or "")):
                _ensure_solvable_ingredients(world, [m.group(1)], p1_inv_q, {}, unlocked, qty_scale=int(m.group(2)))
        goal = rng.choice([
            f"Complete the quest {qname}",
            f"Finish quest {qid}",
            f"Work on and complete the {qname} quest",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
            money=rng.randint(300, 1000), island_tokens=rng.randint(1, 4),
            unlocked_recipes=unlocked_recs, completed_quests=completed,
            player_inventories=[p1_inv_q, {}][:pcount],
        )
        return {
            "category": "quest_island", "family": f"quest:{qid}", "holdout_group": qid,
            "snapshot": snap, "target_quests": [qid], "state_tag": "quest",
        }

    # Island unlock / reach scenario
    unlockable = [
        (pos, info) for pos, info in sorted(world.island_info.items())
        if pos != "0,0"
    ]
    if not unlockable:
        return None
    pos, info = rng.choice(unlockable)
    state_tag = rng.choice(["bridge_to_unlocked", "buy_and_reach_island"])
    prereqs = list(dict.fromkeys(["0,0", "0,-1", *(info.get("prereqs") or [])]))
    if state_tag == "bridge_to_unlocked":
        unlocked = list(dict.fromkeys([*prereqs, pos]))
        p1_inv = {"bridge": rng.randint(1, 3)} if rng.random() < 0.6 else {}
        placed = {"crafter": 1, "fillow_loom": 1} if not p1_inv else {}
        goal = rng.choice([
            f"Bridge over to island {pos}",
            f"Cross over and stand on island {pos}",
            f"Travel to island {pos}",
        ])
        tokens = rng.randint(0, 2)
    else:
        unlocked = [u for u in prereqs if u != pos] or ["0,0"]
        p1_inv = {"bridge": 2}
        placed = {}
        tokens = max(1, int(info.get("cost") or 1)) + rng.randint(0, 2)
        goal = rng.choice([
            f"Unlock island {pos} and cross over to it",
            f"Buy island {pos} using island tokens",
        ])
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
        island_tokens=tokens, placed_stations=placed, player_inventories=[p1_inv, {}][:pcount],
    )
    return {
        "category": "quest_island", "family": f"island:{pos}", "holdout_group": f"island:{pos}",
        "snapshot": snap, "target_items": ["bridge"], "state_tag": state_tag,
    }


def _gen_multiplayer_transfer(world: AgronautsWorld, rng: random.Random) -> dict | None:
    giver, receiver = ("player-2", "player-1") if rng.random() < 0.5 else ("player-1", "player-2")
    g_label = "Player 2" if giver == "player-2" else "Player 1"
    r_label = "Player 1" if receiver == "player-1" else "Player 2"
    diff_islands = rng.random() < 0.4
    p_islands = ["0,0", "1,0"] if diff_islands else ["0,0", "0,0"]

    pipeline = rng.random() < 0.6
    if pipeline:
        use_build = rng.random() < 0.45
        if use_build:
            cands = [b for b in world.buildings_by_scene.values() if not b["locked"] and b["ingredients"]]
            if not cands:
                return None
            binfo = rng.choice(cands)
            xfer_item, xfer_cnt = rng.choice(binfo["ingredients"])
            target_name = binfo["scene"]
            giver_holds = rng.random() < 0.35
            g_inv = {xfer_item: xfer_cnt} if giver_holds else {}
            if diff_islands:
                g_inv["bridge"] = 2
            p_invs = [g_inv, {}] if giver == "player-1" else [{}, g_inv]
            goal = rng.choice([
                f"{g_label} gives {xfer_cnt} {_pretty(xfer_item)} to {r_label}, and {r_label} builds a {_pretty(target_name)}",
                f"Have {g_label} hand {xfer_cnt} {_pretty(xfer_item)} over to {r_label} so {r_label} can build a {_pretty(target_name)}",
            ])
            snap = _make_snapshot(
                world, rng, goal=goal, player_count=2, money=rng.randint(300, 900),
                resource_map=_build_resource_map(world, rng, unlocked_islands=["0,0", "0,-1", "1,0"], extra_scenes=_needed_natural_scenes(world, [i for i, _ in binfo["ingredients"]])),
                player_inventories=p_invs, player_islands=p_islands,
            )
            return {
                "category": "multiplayer_transfer", "family": f"xfer_build:{target_name}", "holdout_group": target_name,
                "snapshot": snap, "target_items": [i for i, _ in binfo["ingredients"]], "target_buildings": [target_name],
                "state_tag": "pipeline_build_" + ("diff_isl" if diff_islands else "same_isl"),
            }

        recs = [r for recs in world.recipes_by_item.values() for r in recs if r.get("station") and r.get("ingredients")]
        if not recs:
            return None
        rec = rng.choice(recs)
        xfer_item, xfer_cnt = rng.choice(rec["ingredients"])
        target_item = rec["crafted_item"]
        station = rec["station"]
        giver_holds = rng.random() < 0.35
        g_inv = {xfer_item: xfer_cnt} if giver_holds else {}
        if diff_islands:
            g_inv["bridge"] = 2
        p_invs = [g_inv, {}] if giver == "player-1" else [{}, g_inv]
        placed = {station: 1} if (world.buildings_by_scene.get(station, {}).get("locked") or rng.random() < 0.6) else {}
        unlocked_recs = [rec["id"]] if rec["locked"] else []
        unlocked_xfer = ["0,0", "0,-1", "1,0"]
        _ensure_solvable_ingredients(world, [target_item], g_inv, {}, unlocked_xfer)
        goal = rng.choice([
            f"{g_label} gives {xfer_cnt} {_pretty(xfer_item)} to {r_label}, then {r_label} crafts 1 {_pretty(target_item)}",
            f"Have {g_label} bring {xfer_cnt} {_pretty(xfer_item)} to {r_label} so {r_label} can make a {_pretty(target_item)}",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=2, unlocked_islands=unlocked_xfer, money=rng.randint(400, 1200),
            unlocked_recipes=unlocked_recs, placed_stations=placed,
            resource_map=_build_resource_map(world, rng, unlocked_islands=unlocked_xfer, extra_scenes=_needed_natural_scenes(world, [target_item])),
            player_inventories=p_invs, player_islands=p_islands,
        )
        return {
            "category": "multiplayer_transfer", "family": f"xfer_craft:{target_item}", "holdout_group": target_item,
            "snapshot": snap, "target_items": [target_item, xfer_item], "target_buildings": [station],
            "state_tag": "pipeline_craft_" + ("diff_isl" if diff_islands else "same_isl"),
        }

    # Direct transfer (only pick items obtainable in the snapshot when giver doesn't already hold them)
    giveable = sorted(
        {iid for info in world.natural_resource_scenes.values() for iid in info["drops"]}
        | {iid for iid in world.shops_by_item if _has_island_shop(world, iid)}
        | {iid for iid, c in world.crops_by_output.items() if c["seed"] == "wheat_seed" or _has_island_shop(world, c["seed"])}
    )
    giveable = [i for i in giveable if i in world.valid_item_ids]
    if not giveable:
        return None
    item_id = rng.choice(giveable)
    cnt = rng.randint(2, 6)
    giver_holds = rng.random() < 0.45
    g_inv = {item_id: cnt + rng.randint(0, 2)} if giver_holds else {}
    if diff_islands:
        g_inv["bridge"] = 2
    elif not giver_holds and (
        item_id in world.shops_by_item
        or (item_id in world.crops_by_output and _has_island_shop(world, world.crops_by_output[item_id]["seed"]))
    ):
        g_inv["bridge"] = 2
    p_invs = [g_inv, {}] if giver == "player-1" else [{}, g_inv]
    goal = rng.choice([
        f"{g_label} gives {cnt} {_pretty(item_id)} to {r_label}",
        f"Have {g_label} drop {cnt} {_pretty(item_id)} for {r_label} to pick up",
        f"{g_label} hands {r_label} {cnt} {_pretty(item_id)}",
    ])
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=2, money=rng.randint(300, 900),
        placed_stations={"crafter": 1, "fillow_loom": 1},
        resource_map=_build_resource_map(world, rng, unlocked_islands=["0,0", "0,-1", "1,0"], extra_scenes=_needed_natural_scenes(world, [item_id])),
        player_inventories=p_invs, player_islands=p_islands,
    )
    return {
        "category": "multiplayer_transfer", "family": f"xfer_direct:{item_id}", "holdout_group": item_id,
        "snapshot": snap, "target_items": [item_id],
        "state_tag": "direct_" + ("held" if giver_holds else "acquire") + ("_diff_isl" if diff_islands else ""),
    }


def _gen_multi_goal(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    pcount = 2 if multiplayer else 1
    gather_items = sorted({iid for info in world.natural_resource_scenes.values() for iid in info["drops"] if iid in world.valid_item_ids})
    unlocked_buildings = [b for b in world.buildings_by_scene.values() if not b["locked"] and b["ingredients"]]
    crops = sorted(world.crops_by_output)
    if not gather_items or not unlocked_buildings:
        return None

    item_a = rng.choice(gather_items)
    qty_a = rng.randint(3, 8)
    combo_kind = rng.choice(["gather_and_build", "gather_and_farm", "two_gathers"])
    target_items = [item_a]
    target_buildings: list[str] = []
    p1_inv: dict[str, int] = {}

    if combo_kind == "gather_and_build":
        binfo = rng.choice(unlocked_buildings)
        b_scene = binfo["scene"]
        target_buildings.append(b_scene)
        target_items.extend(i for i, _ in binfo["ingredients"])
        goal = (
            f"Work together to collect {qty_a} {_pretty(item_a)} and build a {_pretty(b_scene)}"
            if multiplayer
            else f"Collect {qty_a} {_pretty(item_a)} and build a {_pretty(b_scene)}"
        )
        holdout = b_scene
    elif combo_kind == "gather_and_farm" and crops:
        crop_id = rng.choice(crops)
        seed_id = world.crops_by_output[crop_id]["seed"]
        plants = rng.randint(2, 4)
        p1_inv[seed_id] = plants
        target_items.extend([crop_id, seed_id])
        goal = (
            f"As a team, gather {qty_a} {_pretty(item_a)} and plant and water {plants} {_pretty(seed_id)}"
            if multiplayer
            else f"Gather {qty_a} {_pretty(item_a)} and plant and water {plants} {_pretty(seed_id)}"
        )
        holdout = crop_id
    else:
        others = [i for i in gather_items if i != item_a]
        if not others:
            return None
        item_b = rng.choice(others)
        qty_b = rng.randint(3, 8)
        target_items.append(item_b)
        goal = (
            f"Team up to collect {qty_a} {_pretty(item_a)} and {qty_b} {_pretty(item_b)}"
            if multiplayer
            else f"Grab {qty_a} {_pretty(item_a)} and {qty_b} {_pretty(item_b)}"
        )
        holdout = item_a

    extra_scenes = _needed_natural_scenes(world, target_items)
    rmap = _build_resource_map(world, rng, unlocked_islands=["0,0", "0,-1", "1,0"], extra_scenes=extra_scenes)
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, resource_map=rmap,
        player_inventories=[p1_inv, {}][:pcount],
    )
    return {
        "category": "multi_goal", "family": f"multi:{combo_kind}:{holdout}", "holdout_group": holdout,
        "snapshot": snap, "target_items": target_items, "target_buildings": target_buildings, "state_tag": combo_kind,
    }


def _gen_escalation(world: AgronautsWorld, rng: random.Random) -> dict:
    subtype = rng.choice([
        "locked_recipe",
        "depleted_world",
        "no_bridge_crossing",
        "player_mismatch",
        "unknown_item",
        "ambiguous_goal",
        "insufficient_funds_or_locked_island",
    ])
    pcount = 1 if subtype == "player_mismatch" else rng.choice([1, 2])

    if subtype == "locked_recipe":
        locked_recs = [r for recs in world.recipes_by_item.values() for r in recs if r["locked"]]
        rec = rng.choice(locked_recs) if locked_recs else {"crafted_item": "apple_pie", "id": "recipe_apple_pie"}
        goal = rng.choice([
            f"Craft 1 {_pretty(rec['crafted_item'])}",
            f"Make 2 {_pretty(rec['crafted_item'])} right now",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=["0,0"],
            unlocked_recipes=[], money=0, island_tokens=0,
        )
    elif subtype == "depleted_world":
        item_id = rng.choice(["twig", "pebble", "fillow_fiber"])
        snap = _make_snapshot(
            world, rng, goal=f"Collect 10 {_pretty(item_id)}", player_count=pcount,
            unlocked_islands=["0,0"], money=0, island_tokens=0, resource_map={},
        )
    elif subtype == "no_bridge_crossing":
        item_id = rng.choice(["pebble", "twig", "fillow_fiber"])
        scene = "Rock" if item_id == "pebble" else "fillow_tree"
        snap = _make_snapshot(
            world, rng, goal=f"Gather 6 {_pretty(item_id)}", player_count=pcount,
            unlocked_islands=["0,0", "1,0"], money=0, island_tokens=0,
            resource_map={scene: {"0,0": 0, "1,0": rng.randint(3, 6)}},
        )
    elif subtype == "player_mismatch":
        item_id = rng.choice(["twig", "pebble", "wheat", "apple", "salt", "rope"])
        goal = rng.choice([
            f"Have Player 2 give 4 {_pretty(item_id)} to Player 1",
            f"Both players collect 5 {_pretty(item_id)} and trade",
            f"Player 2 builds a crafter while Player 1 gathers 8 {_pretty(item_id)}",
            f"Split up with your teammate and gather 10 {_pretty(item_id)}",
        ])
        snap = _make_snapshot(world, rng, goal=goal, player_count=1)
    elif subtype == "unknown_item":
        goal = rng.choice([
            "Craft an iron pickaxe",
            "Smelt 4 copper ingots at the furnace",
            "Build a windmill on the farm",
            "Bake 2 chocolate cakes",
            "Plant 5 pumpkin seeds and water them",
            "Collect 6 bamboo sticks",
            "Craft a leather backpack",
            "Catch 3 golden salmon",
        ])
        snap = _make_snapshot(world, rng, goal=goal, player_count=pcount)
    elif subtype == "insufficient_funds_or_locked_island":
        if rng.random() < 0.5 and world.shops_by_item:
            item_id = rng.choice(sorted(world.shops_by_item))
            snap = _make_snapshot(
                world, rng, goal=f"Buy 5 {_pretty(item_id)} right now without selling anything",
                player_count=pcount, money=0, island_tokens=0, unlocked_islands=["0,0", "0,-1"],
                resource_map={},
            )
        else:
            locked_islands = [pos for pos in sorted(world.island_info) if pos not in ("0,0", "0,-1")]
            pos = rng.choice(locked_islands) if locked_islands else "2,0"
            snap = _make_snapshot(
                world, rng, goal=f"Cross over to island {pos}",
                player_count=pcount, unlocked_islands=["0,0"], money=0, island_tokens=0,
                player_inventories=[{"bridge": 2}, {}][:pcount],
            )
    else:
        goal = rng.choice([
            "Do whatever helps the farm most right now",
            "Make some good food",
            "Get ready for the late game",
            "Tidy up the island and optimize everything",
            "Explore around and gather useful stuff",
            "Make progress on whatever makes sense",
        ])
        snap = _make_snapshot(world, rng, goal=goal, player_count=pcount)

    return {
        "category": "escalate", "family": f"escalate:{subtype}", "holdout_group": f"escalate:{subtype}",
        "expect_escalate": True, "snapshot": snap, "state_tag": subtype,
    }


CATEGORY_WEIGHTS = [
    ("craft", 0.24),
    ("farm", 0.18),
    ("build", 0.12),
    ("gather", 0.12),
    ("multiplayer_transfer", 0.12),
    ("multi_goal", 0.08),
    ("shop", 0.05),
    ("mill", 0.04),
    ("quest_island", 0.05),
]


def generate_scenarios(
    world: AgronautsWorld,
    *,
    count: int = 50,
    seed: int = 42,
    escalate_ratio: float = 0.10,
    multiplayer_ratio: float = 0.35,
) -> list[dict]:
    rng = random.Random(seed)
    target_esc = max(1, round(count * escalate_ratio)) if escalate_ratio > 0 and count >= 5 else 0
    target_normal = count - target_esc

    generators = {
        "gather": lambda mp: _gen_gather(world, rng, multiplayer=mp),
        "farm": lambda mp: _gen_farm(world, rng, multiplayer=mp),
        "build": lambda mp: _gen_build(world, rng, multiplayer=mp),
        "craft": lambda mp: _gen_craft(world, rng, multiplayer=mp),
        "mill": lambda mp: _gen_mill(world, rng, multiplayer=mp),
        "shop": lambda mp: _gen_shop(world, rng, multiplayer=mp),
        "quest_island": lambda mp: _gen_quest_or_island(world, rng, multiplayer=mp),
        "multi_goal": lambda mp: _gen_multi_goal(world, rng, multiplayer=mp),
        "multiplayer_transfer": lambda _mp: _gen_multiplayer_transfer(world, rng),
    }

    cats = [c for c, _ in CATEGORY_WEIGHTS]
    weights = [w for _, w in CATEGORY_WEIGHTS]

    # Guarantee every category appears at least once in small pilots when count allows
    planned_cats: list[str] = []
    if target_normal >= len(cats):
        planned_cats.extend(cats)
    while len(planned_cats) < target_normal:
        planned_cats.append(rng.choices(cats, weights=weights, k=1)[0])
    rng.shuffle(planned_cats)

    rows: list[dict] = []
    seen_sigs: set[str] = set()
    seq = 0

    for cat in planned_cats:
        for _ in range(12):
            mp = True if cat == "multiplayer_transfer" else (rng.random() < multiplayer_ratio)
            item = generators[cat](mp)
            if not item:
                continue
            sig = f"{item['snapshot']['mode']}|{item['snapshot']['goal'].casefold()}|{item.get('state_tag', '')}"
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            seq += 1
            rows.append(_scenario_row(seq, **item))
            break

    for _ in range(target_esc):
        for _ in range(12):
            item = _gen_escalation(world, rng)
            sig = f"esc|{item['snapshot']['mode']}|{item['snapshot']['goal'].casefold()}|{item.get('state_tag', '')}"
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            seq += 1
            rows.append(_scenario_row(seq, **item))
            break

    rng.shuffle(rows)
    for idx, row in enumerate(rows, 1):
        row["id"] = f"scn_{idx:05d}"
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 1: Build thorough Agronauts (goal, world_state) scenarios for Model 1 V2.")
    p.add_argument("--output-dir", type=Path, default=Path("work"), help="Output directory for scenarios.jsonl and scenarios.csv.")
    p.add_argument("--count", type=int, default=50, help="Number of scenarios to generate (default: 50 pilot).")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p.add_argument("--escalate-ratio", type=float, default=0.10, help="Fraction of realistic escalation scenarios (default: 0.10).")
    p.add_argument("--multiplayer-ratio", type=float, default=0.35, help="Fraction of 2-player scenarios (default: 0.35).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    world = load_agronauts_world()
    rows = generate_scenarios(
        world,
        count=args.count,
        seed=args.seed,
        escalate_ratio=args.escalate_ratio,
        multiplayer_ratio=args.multiplayer_ratio,
    )

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "scenarios.jsonl", rows)
    write_review_csv(out_dir / "scenarios.csv", rows)

    stats = {
        "build": world.build,
        "count": len(rows),
        "seed": args.seed,
        "categories": dict(sorted(Counter(r["category"] for r in rows).items())),
        "modes": dict(sorted(Counter(r["snapshot"]["mode"] for r in rows).items())),
        "expect_escalate": sum(1 for r in rows if r["expect_escalate"]),
        "unique_holdout_groups": len({r["holdout_group"] for r in rows}),
        "catalog_summary": {
            "items": len(world.valid_item_ids),
            "recipes": len(world.valid_recipe_ids),
            "buildings": len(world.buildings_by_scene),
            "crops": len(world.crops_by_output),
            "saplings": len(world.saplings_by_fruit),
            "mills": len(world.mills_by_output),
            "shops": len(world.shops_by_item),
            "islands": len(world.island_info),
        },
    }
    write_json(out_dir / "scenarios_stats.json", stats)
    print(f"Built {len(rows)} scenarios -> {out_dir / 'scenarios.jsonl'} (+ scenarios.csv)")
    print(json.dumps(stats["categories"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
