"""Stage 1 of Model 1 v3 Data Pipeline (df555005): 11-bucket live-faithful Agronauts scenario generator.

Fixes all v2/old-v3 distribution bugs:
  - Real starter loadouts (bridge: 10, string_on_a_stick, worn_hoe, mattock, hatchet, watering_plate)
  - Real unlocked_recipes populated from catalog defaults (never empty [])
  - Real df555005 starting island_tokens (0 on cold start) and distance costs (1,1,2,4,4,4,5)
  - Real df555005 fields: difficulty, player_class, onboarding_step, kiosk_unlocked, energy,
    quota (840 cal solo / 1260 cal 2P * difficulty with randomized 25-43% macro split),
    demo_phase/demo_handler, -1,-1 revealed handler camps, 6 shops (moar/don/ruberry/serpent/tock/trade),
    reputation, world_hp/world_lost, island_ransom, skill_points/perks/buildings, 4 automation machines + 8 UpgradeItems
  - Strict ~6% true <|escalate|> + ~2% paired solvable hard negatives
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from vendor import brain
from vendor.model1 import BASE_STATIONS
from .agronauts_catalog import AgronautsWorld, load_agronauts_world
from .review_csv import read_jsonl, write_json, write_jsonl, write_review_csv
from .schema import snapshot_dedup_key, snapshot_to_observations

DIFFICULTIES = ("easy", "medium", "hard", "hardcore")
DIFF_WEIGHTS = (0.45, 0.25, 0.20, 0.10)
DIFF_QUOTA_MULT = {"easy": 1.0, "medium": 1.5, "hard": 2.0, "hardcore": 2.0}
PLAYER_CLASSES = ("merchant", "farmer", "tinkerer", "nutritionist", "angler")
CLASS_WEIGHTS = (0.36, 0.16, 0.16, 0.16, 0.16)
HANDLERS_SOLVABLE = ("don", "ruberry", "tock", "serpent")
HANDLERS_ALL = ("don", "ruberry", "tock", "serpent")
OUTER_MEADOW_ISLANDS: list[tuple[str, int, list[str]]] = [
    ("1,0", 1, ["0,0", "0,-1"]),
    ("0,1", 2, ["0,0", "0,-1"]),
    ("1,1", 4, ["0,0", "0,-1", "1,0", "0,1"]),
    ("-1,1", 4, ["0,0", "0,-1", "0,1"]),
    ("2,0", 4, ["0,0", "0,-1", "1,0"]),
    ("1,2", 5, ["0,0", "0,-1", "1,0", "0,1", "1,1"]),
]
MEADOW_FISH_TIER0 = ("bass", "twig_fish")
MEADOW_FISH_ALL = ("bass", "twig_fish", "carp", "salmon", "pike", "catfish", "tilapia", "sturgeon")
PERK_UNLOCK_SPECS: list[tuple[str, str, dict[str, int], list[str]]] = [
    ("seeds_from_tilling_i", "Seeds From Tilling I", {"red": 25, "green": 80}, []),
    ("unlocks_fertilizer", "Enhanced Farming (unlocks_fertilizer)", {"red": 140, "green": 60}, ["seeds_from_tilling_i"]),
    ("higher_yield_chance", "Higher Yield", {"red": 45, "blue": 30, "green": 180}, ["seeds_from_tilling_i"]),
    ("more_nutritious_crops", "More Nutritious Crops", {"blue": 55, "green": 150}, ["seeds_from_tilling_i"]),
    ("seeds_from_tilling_ii", "Seeds From Tilling II", {"red": 45, "green": 180}, ["seeds_from_tilling_i"]),
    ("more_drops", "More Drops", {"red": 100, "blue": 100, "green": 450}, ["seeds_from_tilling_i", "unlocks_fertilizer"]),
    ("meat_seeds", "Meat Seeds", {"red": 90, "blue": 120, "green": 350}, ["seeds_from_tilling_i", "unlocks_fertilizer"]),
]

BUCKET_WEIGHTS: list[tuple[str, float]] = [
    ("b1_cold_start", 0.16),
    ("b2_station_craft", 0.16),
    ("b3_farm_container_delivery", 0.10),
    ("b4_spawner_clay_berry", 0.08),
    ("b5_baseline_vs_hold", 0.07),
    ("b6_quests_quota_vote", 0.09),
    ("b7_coop_2p", 0.08),
    ("b8_escalate_and_hard_neg", 0.08),
    ("b9_difficulty_classes_ransom", 0.06),
    ("b10_onboarding_handlers_shops", 0.06),
    ("b11_machines_upgrades_perks_energy", 0.06),
]

MEADOW_SCENES = ("fillow_tree", "small_fillow_tree", "Rock", "big_rock", "small_berry_bush", "big_berry_bush")
STARTER_TOOLS = ("worn_hoe", "mattock", "string_on_a_stick", "hatchet", "watering_plate")

MOAR_AFFORDABLE_SEEDS = (
    "wheat_seed", "potato_seed", "garlic_seed", "sugar_beet_seed",
    "onion_seed", "aubergine_seed", "tomato_seed", "apple_sapling",
)
FARM_CROPS = ("wheat", "potato", "garlic", "sugar_beet", "onion", "aubergine", "tomato")
COOK_DISHES_UNLOCKED = (
    "baked_potato", "mashed_potato", "baked_aubergine", "flatbread",
    "ketchup", "tomato_breadsticks", "aubergine_lasagna",
)
COOK_DISHES_QUEST = ("apple_pie", "aubergine_pie", "stuffed_tomato")
CRAFT_ITEMS_UNLOCKED = (
    "fillow_twine", "fillow_rope", "fired_clay",
    "bridge", "dough", "tomato_paste",
    "basic_watering_pot", "basic_fishing_pole", "basic_pickaxe", "camping_axe",
)
UPGRADE_ITEMS = (
    "battery_upgrade_1", "battery_upgrade_2",
    "range_upgrade_1", "range_upgrade_2",
    "speed_upgrade_1", "speed_upgrade_2",
    "wifi_upgrade_1", "wifi_upgrade_2",
)
AUTOMATION_MACHINES = ("draft_plough", "sowing_machine", "dinkler", "crank_thresher")
BASE_STATIONS_BUILDABLE = ("fillow_loom", "bloomery_furnace", "crafter", "mill", "cowboy_oven", "fiberous_chest")


def _pretty(ident: str) -> str:
    return ident.replace("_", " ")


def _random_quota_macros(rng: random.Random, player_count: int, difficulty: str) -> dict[str, int]:
    """Match df555005 QuotaManager.split_macros(840 * (1 + 0.5*(p-1)) * diff_mult)."""
    base_cal = round(840 * (1.0 + 0.5 * max(0, player_count - 1)) * DIFF_QUOTA_MULT.get(difficulty, 1.0))
    w1, w2, w3 = rng.uniform(0.25, 0.43), rng.uniform(0.25, 0.43), rng.uniform(0.25, 0.43)
    tot = w1 + w2 + w3
    p = round(base_cal * w1 / tot)
    c = round(base_cal * w2 / tot)
    f = max(1, base_cal - p - c)
    return {"calories": base_cal, "protein": p, "carbs": c, "fats": f}


def _meadow_resource_map(rng: random.Random, unlocked_islands: list[str], *, low_t0: bool = False, empty: bool = False) -> dict[str, dict[str, int]]:
    if empty:
        return {}
    rmap: dict[str, dict[str, int]] = {}
    usable_islands = [isl for isl in unlocked_islands if isl != "-1,-1"]
    for sc in ("Rock", "big_rock", "fillow_tree", "small_fillow_tree", "small_berry_bush", "big_berry_bush"):
        by_isl: dict[str, int] = {}
        for isl in usable_islands[:3]:
            if isl == "0,-1":
                continue
            if low_t0:
                cnt = rng.randint(1, 3) if sc in ("Rock", "small_fillow_tree") else rng.randint(0, 1)
            else:
                cnt = rng.randint(1, 6) if sc in ("Rock", "small_fillow_tree") else rng.randint(0, 3)
            if cnt > 0:
                by_isl[isl] = cnt
        if by_isl:
            rmap[sc] = by_isl
    return rmap


def make_v3_snapshot(
    world: AgronautsWorld,
    rng: random.Random,
    *,
    goal: str,
    player_count: int = 1,
    difficulty: str | None = None,
    player_classes: list[str] | None = None,
    onboarding_steps: list[str] | None = None,
    player_energies: list[int] | None = None,
    player_islands: list[str] | None = None,
    player_inventories: list[dict[str, int]] | None = None,
    bridges_per_player: int = 10,
    backpack_only: list[set[str]] | None = None,
    unlocked_islands: list[str] | None = None,
    extra_unlocked_recipes: list[str] | None = None,
    omit_recipes: set[str] | None = None,
    completed_quests: list[str] | None = None,
    placed_stations: dict[str, int] | None = None,
    money: int | None = None,
    island_tokens: int | None = None,
    demo_phase: str = "not_started",
    demo_handler: str = "",
    world_hp: int | None = None,
    world_lost: bool = False,
    reputation: dict[str, int] | None = None,
    island_ransom: dict[str, int] | None = None,
    salesman_island: str = "",
    skill_points: dict[str, int] | None = None,
    unlocked_perks: list[str] | None = None,
    unlocked_buildings: list[str] | None = None,
    quota: dict[str, Any] | None = None,
    farm: dict[str, Any] | None = None,
    containers: dict[str, dict[str, int]] | None = None,
    resource_map: dict[str, dict[str, int]] | None = None,
    spawners_disabled: bool = False,
    gates_override: dict[str, bool] | None = None,
) -> dict[str, Any]:
    diff = difficulty or rng.choices(DIFFICULTIES, weights=DIFF_WEIGHTS, k=1)[0]
    unlocked = list(dict.fromkeys(unlocked_islands or ["0,0"]))
    p_islands = player_islands or ["0,0"] * player_count
    p_classes = player_classes or [rng.choices(PLAYER_CLASSES, weights=CLASS_WEIGHTS, k=1)[0] for _ in range(player_count)]
    default_onb = "done" if "0,-1" in unlocked else "waiting_for_launch"
    p_onb = onboarding_steps or [default_onb] * player_count
    p_energy = player_energies or [rng.randint(750, 1000) for _ in range(player_count)]
    p_invs = player_inventories or [{} for _ in range(player_count)]
    bp_only = backpack_only or [set() for _ in range(player_count)]

    players = []
    for idx in range(player_count):
        pid = f"player-{idx + 1}"
        isl = p_islands[idx] if idx < len(p_islands) else "0,0"
        inv: dict[str, int] = {t: 1 for t in STARTER_TOOLS}
        if bridges_per_player > 0:
            inv["bridge"] = bridges_per_player
        for k, v in (p_invs[idx] if idx < len(p_invs) else {}).items():
            if int(v) <= 0:
                inv.pop(k, None)
            else:
                inv[k] = int(v)
        hidden = bp_only[idx] if idx < len(bp_only) else set()
        hotbar = [t for t in (*STARTER_TOOLS, "bridge") if t in inv and t not in hidden]
        for extra in inv:
            if extra not in hotbar and extra not in hidden and len(hotbar) < 9:
                hotbar.append(extra)
        in_range = [
            f"player-{j + 1}"
            for j in range(player_count)
            if j != idx and (p_islands[j] if j < len(p_islands) else "0,0") == isl and rng.random() < 0.45
        ]
        onb = p_onb[idx] if idx < len(p_onb) else default_onb
        players.append({
            "id": pid,
            "name": f"Player {idx + 1}",
            "island": isl,
            "player_class": p_classes[idx] if idx < len(p_classes) else "merchant",
            "onboarding_step": onb,
            "kiosk_unlocked": onb in ("visit_kiosk", "return_to_moar", "done"),
            "energy": int(p_energy[idx] if idx < len(p_energy) else 1000),
            "selected_item": (rng.choice(hotbar) if rng.random() < 0.85 else "") if hotbar else "",
            "hotbar": hotbar[:9],
            "inventory": inv,
            "in_range_players": in_range,
        })

    recipes_set = set(world.default_unlocked_recipes)
    if extra_unlocked_recipes:
        recipes_set.update(extra_unlocked_recipes)
    if omit_recipes:
        recipes_set -= omit_recipes

    stations = dict(BASE_STATIONS)
    if placed_stations:
        stations.update({k: int(v) for k, v in placed_stations.items() if int(v) > 0})

    farm_state = {
        "tiles_tilled": 0,
        "tiles_watered": 0,
        "tiles_dry": {isl: 0 for isl in unlocked if isl != "-1,-1"},
        "tiles_unplanted": {isl: 0 for isl in unlocked if isl != "-1,-1"},
        "crops_planted": {},
        "crops_watered": {},
        "crops_harvestable": {},
    }
    if farm:
        farm_state.update(farm)

    cont = {"rocket_ship": {"wheat_seed": 10}} if containers is None else containers
    rmap = _meadow_resource_map(rng, unlocked) if resource_map is None else resource_map

    hp_enabled = diff == "hard"
    resolved_max_hp = 3 if hp_enabled else 0
    resolved_hp = (world_hp if world_hp is not None else (rng.randint(1, 3) if hp_enabled else 0))
    ransoms = dict(island_ransom or {})
    rep = dict(reputation or {})
    if not rep and diff in ("medium", "hard") and rng.random() < 0.45:
        rep = {"moar": rng.choice([-30, -15, 0, 15, 30, 50])}
        if rep["moar"] == 0:
            rep = {}

    q_state = {
        "phase": "none",
        "complete": False,
        "ship_available": True,
        "time_left": 0,
        "ultimatum": "",
        "required": {},
        "submitted": {},
    }
    if quota:
        q_state.update(quota)

    default_money = 500 if unlocked == ["0,0"] else rng.randint(250, 900)
    default_tokens = 0 if unlocked == ["0,0"] else rng.choice([0, 0, 1, 2])
    world_dict: dict[str, Any] = {
        "difficulty": diff,
        "money": default_money if money is None else int(money),
        "island_tokens": default_tokens if island_tokens is None else int(island_tokens),
        "demo_phase": demo_phase,
        "demo_handler": demo_handler,
        "world_hp": resolved_hp,
        "world_max_hp": resolved_max_hp,
        "world_hp_enabled": hp_enabled,
        "world_lost": bool(world_lost),
        "reputation": rep,
        "island_ransom": ransoms,
        "ransom_total_owed": sum(ransoms.values()),
        "salesman_island": salesman_island,
        "skill_points": dict(skill_points or {"red": 50, "green": 50, "blue": 50}),
        "unlocked_perks": sorted(set(unlocked_perks or ())),
        "unlocked_buildings": sorted(set(unlocked_buildings or ())),
        "quota": q_state,
        "unlocked_islands": unlocked,
        "unlocked_recipes": sorted(recipes_set),
        "completed_quests": sorted(set(completed_quests or ())),
        "placed_stations": stations,
        "farm": farm_state,
        "containers": cont,
        "gates": {},
    }
    if spawners_disabled:
        world_dict["spawners_disabled"] = True

    snap = {
        "goal": goal,
        "player_count": player_count,
        "mode": "solo" if player_count == 1 else "team",
        "players": players,
        "world": world_dict,
        "resource_map": rmap,
    }
    _, observations = snapshot_to_observations(snap, world)
    gate_map = brain.gate_states(world.claims, observations[players[0]["id"]])
    if gates_override:
        gate_map.update(gates_override)
    snap["world"]["gates"] = gate_map
    return snap


def _row(
    bucket: str,
    family: str,
    holdout_group: str,
    snapshot: dict,
    *,
    expect_escalate: bool = False,
    target_items: list[str] | None = None,
    target_buildings: list[str] | None = None,
    target_quests: list[str] | None = None,
    state_tag: str = "",
) -> dict:
    return {
        "category": bucket,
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
# Bucket Generators (B1 - B11)
# ---------------------------------------------------------------------------

def _gen_b1_cold_start(world: AgronautsWorld, rng: random.Random) -> dict:
    sub = rng.choices(["shop", "farm", "mill", "craft", "cook"], weights=[0.22, 0.28, 0.16, 0.16, 0.18], k=1)[0]
    # 75% strict cold start (0,0 only, rocketship_tutorial incomplete); 25% partial/unlocked pair
    cold_state = rng.choices(["cold_fresh", "cold_tile_done", "cold_wheat_held", "unlocked_0m1"], weights=[0.50, 0.15, 0.10, 0.25], k=1)[0]
    unlocked = ["0,0"] if cold_state != "unlocked_0m1" else ["0,0", "0,-1"]
    completed = ["rocketship_tutorial"] if cold_state == "unlocked_0m1" else []
    onb = "talk_to_moar" if (cold_state == "unlocked_0m1" and rng.random() < 0.4) else ("done" if cold_state == "unlocked_0m1" else "waiting_for_launch")
    p_inv: dict[str, int] = {}
    farm: dict[str, Any] = {}
    gates_ov: dict[str, bool] = {}
    containers: dict[str, dict[str, int]] = {"rocket_ship": {"wheat_seed": 10}}
    if cold_state == "cold_tile_done":
        farm = {"tiles_tilled": 1, "tiles_watered": 1, "crops_planted": {"wheat_seed": 1}, "crops_watered": {"wheat_seed": 1}}
        containers = {"rocket_ship": {"wheat_seed": 9}}
        gates_ov = {"gate:requirement:rocketship_tutorial:Resource_farm": True}
    elif cold_state == "cold_wheat_held":
        p_inv["wheat"] = 10
        containers = {}
        gates_ov = {"gate:requirement:rocketship_tutorial:Resource_farm": True}

    money = rng.randint(450, 750)
    if sub == "shop":
        item = rng.choice(["potato_seed", "tomato_seed", "aubergine_seed", "onion_seed", "garlic_seed", "sugar_beet_seed", "apple_sapling", "salt"])
        qty = rng.randint(1, 2) if item == "apple_sapling" else rng.randint(2, 8)
        goal = rng.choice([f"Buy {qty} {_pretty(item)} from Moar", f"Purchase {qty} {_pretty(item)} at Moar's shop"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=unlocked, completed_quests=completed, onboarding_steps=[onb], player_inventories=[p_inv], farm=farm, containers=containers, money=money, island_tokens=0, gates_override=gates_ov)
        return _row("b1_cold_start", f"b1_shop_{cold_state}", f"b1_shop_{item}", snap, target_items=[item], target_quests=["rocketship_tutorial"], state_tag=cold_state)
    if sub == "farm":
        crop = rng.choice(["potato", "tomato", "aubergine", "onion", "garlic", "apple"])
        qty = rng.randint(2, 6) if crop == "apple" else rng.randint(3, 12)
        goal = rng.choice([f"Grow {qty} {_pretty(crop)}", f"Farm and harvest {qty} {_pretty(crop)}"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=unlocked, completed_quests=completed, onboarding_steps=[onb], player_inventories=[p_inv], farm=farm, containers=containers, money=money, island_tokens=0, gates_override=gates_ov)
        return _row("b1_cold_start", f"b1_farm_{cold_state}", f"b1_farm_{crop}", snap, target_items=[crop], target_quests=["rocketship_tutorial"], state_tag=cold_state)
    if sub == "mill":
        item = rng.choice(["flour", "sugar", "starch"])
        qty = rng.randint(2, 6)
        goal = rng.choice([f"Mill {qty} {_pretty(item)}", f"Produce {qty} {_pretty(item)} at a mill"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=unlocked, completed_quests=completed, onboarding_steps=[onb], player_inventories=[p_inv], farm=farm, containers=containers, money=money, island_tokens=0, gates_override=gates_ov)
        return _row("b1_cold_start", f"b1_mill_{cold_state}", f"b1_mill_{item}", snap, target_items=[item], target_buildings=["mill"], target_quests=["rocketship_tutorial"], state_tag=cold_state)
    if sub == "craft":
        item = rng.choice(["dough", "tomato_paste", "fillow_twine", "fillow_rope", "fired_clay", "basic_watering_pot"])
        qty = 1 if item == "basic_watering_pot" else rng.randint(2, 4)
        goal = rng.choice([f"Craft {qty} {_pretty(item)}", f"Make {qty} {_pretty(item)}"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=unlocked, completed_quests=completed, onboarding_steps=[onb], player_inventories=[p_inv], farm=farm, containers=containers, money=money, island_tokens=0, gates_override=gates_ov)
        return _row("b1_cold_start", f"b1_craft_{cold_state}", f"b1_craft_{item}", snap, target_items=[item], target_quests=["rocketship_tutorial"], state_tag=cold_state)
    # cook
    dish = rng.choice(COOK_DISHES_UNLOCKED)
    qty = 1 if dish in ("aubergine_lasagna", "flatbread") else rng.randint(1, 3)
    placed = {}
    if dish in ("aubergine_lasagna", "tomato_breadsticks") and cold_state == "cold_fresh":
        # Keep cold-start complex dishes cleanly within <=28 tasks by giving 1 pre-built station on some runs
        if rng.random() < 0.5:
            placed["mill"] = 1
    goal = rng.choice([f"Cook {qty} {_pretty(dish)}", f"Prepare {qty} {_pretty(dish)} at a cowboy oven"])
    snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=unlocked, completed_quests=completed, onboarding_steps=[onb], placed_stations=placed, player_inventories=[p_inv], farm=farm, containers=containers, money=rng.randint(500, 900), island_tokens=0, gates_override=gates_ov)
    return _row("b1_cold_start", f"b1_cook_{cold_state}", f"b1_cook_{dish}", snap, target_items=[dish], target_buildings=["cowboy_oven"], target_quests=["rocketship_tutorial"], state_tag=cold_state)


def _gen_b2_station_craft(world: AgronautsWorld, rng: random.Random) -> dict:
    pool = rng.choices(["craft", "mill", "cook_unlocked", "cook_quest"], weights=[0.38, 0.16, 0.34, 0.12], k=1)[0]
    unlocked = ["0,0", "0,-1"] if rng.random() < 0.75 else ["0,0"]
    completed = ["rocketship_tutorial"] if "0,-1" in unlocked else []
    extra_recipes: list[str] = []
    placed: dict[str, int] = {}

    if pool == "craft":
        item = rng.choice(CRAFT_ITEMS_UNLOCKED)
        if item in ("dough", "tomato_paste") and unlocked == ["0,0"]:
            unlocked = ["0,0", "0,-1"]
            completed = ["rocketship_tutorial"]
        qty = 1 if item.startswith(("basic_", "camping_")) else rng.randint(2, 6)
        station_needed = (world.recipes_by_item.get(item) or [{}])[0].get("station", "")
        st_tag = rng.choice(["no_station", "station_placed", "partial_stations"])
        if st_tag == "station_placed" and station_needed:
            placed[station_needed] = 1
        elif st_tag == "partial_stations":
            placed[rng.choice(["fillow_loom", "bloomery_furnace", "mill"])] = 1
        goal = rng.choice([f"Craft {qty} {_pretty(item)}", f"Make {qty} {_pretty(item)}", f"Smelt {qty} {_pretty(item)}" if item == "fired_clay" else f"Produce {qty} {_pretty(item)}"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=unlocked, completed_quests=completed, placed_stations=placed, money=rng.randint(400, 900))
        return _row("b2_station_craft", f"b2_craft_{st_tag}", f"b2_{item}", snap, target_items=[item], target_buildings=[station_needed] if station_needed else [], state_tag=st_tag)

    if pool == "mill":
        item = rng.choice(["flour", "sugar", "starch"])
        if item in ("sugar", "starch"):
            unlocked = ["0,0", "0,-1"]
            completed = ["rocketship_tutorial"]
        qty = rng.randint(2, 6)
        st_tag = rng.choice(["no_mill", "mill_placed"])
        if st_tag == "mill_placed":
            placed["mill"] = 1
        goal = rng.choice([f"Mill {qty} {_pretty(item)}", f"Grind {qty} {_pretty(item)} in a mill"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=unlocked, completed_quests=completed, placed_stations=placed, money=rng.randint(400, 800))
        return _row("b2_station_craft", f"b2_mill_{st_tag}", f"b2_mill_{item}", snap, target_items=[item], target_buildings=["mill"], state_tag=st_tag)

    unlocked = ["0,0", "0,-1"]
    completed = ["rocketship_tutorial"]
    if pool == "cook_quest":
        dish = rng.choice(COOK_DISHES_QUEST)
        extra_recipes = [f"recipe_{dish}"]
        completed.append("demo_m1_don")
        qty = rng.randint(1, 2)
    else:
        dish = rng.choice(COOK_DISHES_UNLOCKED)
        qty = 1 if dish == "aubergine_lasagna" else rng.randint(1, 3)

    st_tag = rng.choice(["no_stations", "oven_placed", "crafter_mill_placed"])
    if st_tag == "oven_placed":
        placed["cowboy_oven"] = 1
    elif st_tag == "crafter_mill_placed":
        placed["crafter"] = 1
        placed["mill"] = 1
    goal = rng.choice([f"Cook {qty} {_pretty(dish)}", f"Bake {qty} {_pretty(dish)}" if "pie" in dish or "baked" in dish else f"Make {qty} {_pretty(dish)} at the cowboy oven"])
    snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=unlocked, completed_quests=completed, extra_unlocked_recipes=extra_recipes, placed_stations=placed, money=rng.randint(500, 1100))
    return _row("b2_station_craft", f"b2_cook_{st_tag}", f"b2_cook_{dish}", snap, target_items=[dish], target_buildings=["cowboy_oven"], state_tag=st_tag)


def _gen_b3_farm_container_delivery(world: AgronautsWorld, rng: random.Random) -> dict:
    sub = rng.choices(["withdraw", "farm_state", "deliver", "sell_barter"], weights=[0.24, 0.30, 0.24, 0.22], k=1)[0]
    if sub == "sell_barter":
        if rng.random() < 0.60:
            item, qty, unit_w = rng.choice([
                ("bass", rng.randint(3, 6), 100),
                ("carp", rng.randint(3, 6), 116),
                ("catfish", rng.randint(2, 5), 183),
                ("baked_potato", rng.randint(4, 8), 80),
                ("wheat", rng.randint(8, 15), 15),
                ("apple", rng.randint(4, 8), 40),
            ])
            start_money = rng.randint(20, 120)
            target_money = start_money + max(50, int(qty * unit_w * 0.7))
            goal = rng.choice([
                f"Sell {qty} {_pretty(item)} to Moar to reach at least {target_money} coins",
                f"Bridge to island 0,-1 and sell {qty} {_pretty(item)} to Moar",
            ])
            snap = make_v3_snapshot(
                world, rng, goal=goal, unlocked_islands=["0,0", "0,-1"],
                completed_quests=["rocketship_tutorial"], onboarding_steps=["done"],
                money=start_money, player_inventories=[{item: qty + rng.randint(0, 2)}],
            )
            return _row("b3_farm_container_delivery", "b3_sell_moar", f"b3_sell_{item}", snap, target_items=[item], state_tag=f"sell_{qty}")
        # Sell held fish/crops to afford buying seeds from Moar
        sell_item = rng.choice(["bass", "carp", "catfish", "pike"])
        buy_seed = rng.choice(["potato_seed", "tomato_seed", "aubergine_seed", "apple_sapling"])
        buy_qty = rng.randint(2, 4)
        goal = f"Sell {_pretty(sell_item)} to Moar and buy {buy_qty} {_pretty(buy_seed)}"
        snap = make_v3_snapshot(
            world, rng, goal=goal, unlocked_islands=["0,0", "0,-1"],
            completed_quests=["rocketship_tutorial"], onboarding_steps=["done"],
            money=rng.randint(10, 40), player_inventories=[{sell_item: rng.randint(4, 6)}],
        )
        return _row("b3_farm_container_delivery", "b3_sell_to_buy", f"b3_s2b_{sell_item}_{buy_seed}", snap, target_items=[sell_item, buy_seed], state_tag="sell_to_buy")
    if sub == "withdraw":
        container = rng.choice(["rocket_ship", "fiberous_chest"])
        item = "wheat_seed" if container == "rocket_ship" else rng.choice(["wheat_seed", "pebble", "twig", "clay", "coal", "potato"])
        avail = rng.randint(6, 15)
        qty = rng.randint(2, min(10, avail))
        placed = {"fiberous_chest": 1} if container == "fiberous_chest" else {}
        goal = rng.choice([
            f"Withdraw {qty} {_pretty(item)} from the {_pretty(container)}",
            f"Take {qty} {_pretty(item)} out of {container}",
        ])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], placed_stations=placed, containers={container: {item: avail}})
        return _row("b3_farm_container_delivery", f"b3_withdraw_{container}", f"b3_w_{container}_{item}", snap, target_items=[item], state_tag=container)

    if sub == "farm_state":
        stage = rng.choice(["untilled", "tilled", "planted_dry", "watered_ripening", "harvestable", "sapling"])
        if stage == "sapling":
            sap_planted = rng.random() < 0.5
            p_inv = {} if sap_planted else {"apple_sapling": 1}
            farm = {"crops_planted": {"apple_sapling": 1}, "crops_harvestable": {"apple_sapling": 1 if rng.random() < 0.4 else 0}} if sap_planted else {}
            qty = rng.randint(2, 6)
            goal = f"Harvest {qty} apple from an apple tree"
            snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], player_inventories=[p_inv], farm=farm)
            return _row("b3_farm_container_delivery", "b3_farm_sapling", "b3_sapling_apple", snap, target_items=["apple", "apple_sapling"], state_tag=f"sap_{sap_planted}")
        crop = rng.choice(["wheat", "potato", "tomato", "aubergine", "garlic", "onion"])
        seed = f"{crop}_seed"
        qty = rng.randint(4, 10)
        p_inv = {}
        farm = {}
        if stage == "untilled":
            p_inv[seed] = qty
        elif stage == "tilled":
            p_inv[seed] = qty
            farm = {"tiles_tilled": qty, "tiles_unplanted": {"0,0": qty}, "tiles_dry": {"0,0": qty}}
        elif stage == "planted_dry":
            farm = {"tiles_tilled": qty, "tiles_dry": {"0,0": qty}, "crops_planted": {seed: qty}}
        elif stage == "watered_ripening":
            farm = {"tiles_tilled": qty, "tiles_watered": qty, "crops_planted": {seed: qty}, "crops_watered": {seed: qty}}
        else:
            farm = {"tiles_tilled": qty, "tiles_watered": qty, "crops_planted": {seed: qty}, "crops_watered": {seed: qty}, "crops_harvestable": {seed: qty}}
        goal = rng.choice([f"Harvest {qty} {_pretty(crop)}", f"Grow and harvest {qty} {_pretty(crop)}"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], player_inventories=[p_inv], farm=farm, containers={})
        return _row("b3_farm_container_delivery", f"b3_farm_{stage}", f"b3_farm_{crop}_{stage}", snap, target_items=[crop, seed], state_tag=stage)

    # deliver
    d_kind = rng.choice(["rocket_ship_wheat", "chest_deposit", "compound_farm_deliver"])
    if d_kind == "rocket_ship_wheat":
        held = rng.choice([0, 10])
        p_inv = {"wheat": 10} if held == 10 else {}
        goal = rng.choice(["Deliver 10 wheat to the RocketShip", "Deposit 10 wheat into rocket_ship"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], player_inventories=[p_inv])
        return _row("b3_farm_container_delivery", "b3_deliver_rocket", "b3_deliver_rocket", snap, target_items=["wheat"], state_tag=f"held_{held}")
    if d_kind == "chest_deposit":
        item = rng.choice(["pebble", "twig", "clay", "wheat", "berry"])
        qty = rng.randint(5, 15)
        p_inv = {item: qty} if rng.random() < 0.5 else {}
        goal = f"Deposit {qty} {_pretty(item)} into the Fiberous Chest"
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], placed_stations={"fiberous_chest": 1}, player_inventories=[p_inv])
        return _row("b3_farm_container_delivery", "b3_deliver_chest", f"b3_chest_{item}", snap, target_items=[item], target_buildings=["fiberous_chest"], state_tag="chest")
    qty = rng.choice([5, 10])
    goal = f"Farm {qty} wheat and deliver them to the RocketShip"
    snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"])
    return _row("b3_farm_container_delivery", "b3_compound_farm_deliver", "b3_compound_wheat", snap, target_items=["wheat", "wheat_seed"], state_tag=f"q_{qty}")


def _gen_b4_spawner_clay_berry(world: AgronautsWorld, rng: random.Random) -> dict:
    sub = rng.choices(["spawner_gather", "spawner_build", "clay_dig", "berry_harvest", "fishing"], weights=[0.27, 0.19, 0.17, 0.15, 0.22], k=1)[0]
    rmap = _meadow_resource_map(rng, ["0,0"], low_t0=True)
    if sub == "fishing":
        on_fishing_isl = rng.random() < 0.45
        unlocked = ["0,0", "0,-1", "1,0"] if on_fishing_isl else ["0,0"]
        completed = ["rocketship_tutorial"] if on_fishing_isl else []
        fish = rng.choice(MEADOW_FISH_ALL if on_fishing_isl else MEADOW_FISH_TIER0)
        qty = rng.randint(2, 6)
        has_pole = fish not in MEADOW_FISH_TIER0 and rng.random() < 0.7
        p_inv = {"basic_fishing_pole": 1} if has_pole else {}
        isl_str = "island 1,0" if on_fishing_isl else "island 0,0"
        goal = rng.choice([
            f"Fish {qty} {_pretty(fish)} on {isl_str}",
            f"Catch {qty} {_pretty(fish)} with a fishing pole on {isl_str}",
        ])
        snap = make_v3_snapshot(
            world, rng, goal=goal, unlocked_islands=unlocked, completed_quests=completed,
            player_inventories=[p_inv], resource_map=_meadow_resource_map(rng, unlocked, low_t0=True),
        )
        return _row("b4_spawner_clay_berry", f"b4_fish_{fish}", f"b4_fish_{fish}", snap, target_items=[fish, "string_on_a_stick", "basic_fishing_pole"], state_tag=f"isl_{unlocked[-1]}")
    if sub == "spawner_gather":
        item = rng.choice(["pebble", "twig", "fillow_fiber", "coal"])
        qty = rng.choice([12, 18, 25, 35, 45])
        goal = rng.choice([f"Gather {qty} {_pretty(item)}", f"Collect {qty} {_pretty(item)} on island 0,0"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], resource_map=rmap)
        return _row("b4_spawner_clay_berry", f"b4_spawner_{item}", f"b4_{item}", snap, target_items=[item], state_tag=f"low_t0_q{qty}")
    if sub == "spawner_build":
        bld = rng.choice(BASE_STATIONS_BUILDABLE)
        disp = world.buildings_by_scene.get(bld, {}).get("display_name") or _pretty(bld)
        goal = rng.choice([f"Build a {disp}", f"Construct 1 {_pretty(bld)} on island 0,0"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], resource_map=rmap)
        return _row("b4_spawner_clay_berry", f"b4_build_{bld}", f"b4_build_{bld}", snap, target_buildings=[bld], state_tag="low_t0_build")
    if sub == "clay_dig":
        qty = rng.choice([8, 12, 15, 20, 25])
        goal = rng.choice([f"Gather {qty} clay", f"Dig {qty} clay on island 0,0"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], resource_map=rmap)
        return _row("b4_spawner_clay_berry", "b4_meadow_clay_dig", "b4_clay", snap, target_items=["clay"], state_tag=f"clay_{qty}")
    qty = rng.choice([8, 10, 15, 20])
    goal = rng.choice([f"Gather {qty} berry", f"Harvest {qty} berries on island 0,0"])
    snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], resource_map=rmap)
    return _row("b4_spawner_clay_berry", "b4_berry_harvest", "b4_berry", snap, target_items=["berry"], state_tag=f"berry_{qty}")


def _gen_b5_baseline_vs_hold(world: AgronautsWorld, rng: random.Random) -> dict:
    is_2p = rng.random() < 0.25
    is_acq = rng.random() < 0.55
    item = rng.choice(["bridge", "pebble", "twig", "fillow_fiber", "clay", "flour", "fillow_twine", "baked_potato"])
    held = 10 if item == "bridge" else rng.randint(2, 12)
    delta = rng.randint(2, 8)
    total = held + delta
    placed = {}
    unlocked = ["0,0"]
    completed: list[str] = []
    if item == "flour":
        placed["mill"] = 1
    elif item == "fillow_twine":
        placed["fillow_loom"] = 1
    elif item == "baked_potato":
        placed["cowboy_oven"] = 1
        unlocked = ["0,0", "0,-1"]
        completed = ["rocketship_tutorial"]
    elif item == "bridge":
        placed["crafter"] = 1
        placed["fillow_loom"] = 1

    p_invs = [{item: held}] + ([{item: rng.randint(1, 5)}] if is_2p else [])
    team_held = sum(inv.get(item, 0) for inv in p_invs)
    if is_acq:
        verb = "Craft" if item in ("bridge", "fillow_twine") else ("Mill" if item == "flour" else ("Cook" if item == "baked_potato" else "Gather"))
        goal = f"Team up to {verb.lower()} {delta} more {_pretty(item)}" if is_2p else f"{verb} {delta} more {_pretty(item)}"
        fam = "b5_acq_2p" if is_2p else "b5_acq_1p"
    else:
        tgt = team_held + delta if is_2p else total
        goal = f"End with at least {tgt} {_pretty(item)} total as a team" if is_2p else rng.choice([f"End with at least {tgt} {_pretty(item)} total", f"Hold {tgt} {_pretty(item)} in inventory"])
        fam = "b5_hold_2p" if is_2p else "b5_hold_1p"

    snap = make_v3_snapshot(
        world, rng, goal=goal, player_count=2 if is_2p else 1,
        unlocked_islands=unlocked, completed_quests=completed, placed_stations=placed,
        player_inventories=p_invs, bridges_per_player=10,
    )
    return _row("b5_baseline_vs_hold", fam, f"b5_{item}_{'acq' if is_acq else 'hold'}", snap, target_items=[item], state_tag=f"h{held}_d{delta}")


def _gen_b6_quests_quota_vote(world: AgronautsWorld, rng: random.Random) -> dict:
    sub = rng.choices(["tutorial", "first_quota", "quota_vote", "make_a_friend", "demo_m1", "trade_cake"], weights=[0.20, 0.22, 0.18, 0.16, 0.16, 0.08], k=1)[0]
    if sub == "tutorial":
        goal = rng.choice(["Complete the rocketship_tutorial quest", "Finish rocketship_tutorial and unlock island 0,-1"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], island_tokens=0)
        return _row("b6_quests_quota_vote", "b6_rocketship_tutorial", "b6_tutorial", snap, target_quests=["rocketship_tutorial"], state_tag="cold")

    diff = rng.choices(DIFFICULTIES, weights=DIFF_WEIGHTS, k=1)[0]
    macros = _random_quota_macros(rng, 1, diff)
    if sub == "first_quota":
        kiosk_open = rng.random() < 0.65
        onb = "visit_kiosk" if kiosk_open else "talk_to_moar"
        has_food = rng.random() < 0.55
        p_inv = {"baked_potato": 8, "carp": 6, "catfish": 6} if has_food else {}
        q_dict = {"phase": "active" if kiosk_open and rng.random() < 0.5 else "none", "required": macros if kiosk_open else {}, "submitted": {}}
        goal = rng.choice(["Complete the first quota at the MOAR Kiosk", "Submit balanced food to complete first_quota"])
        snap = make_v3_snapshot(world, rng, goal=goal, difficulty=diff, unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], onboarding_steps=[onb], player_inventories=[p_inv], quota=q_dict, placed_stations={"cowboy_oven": 1} if not has_food else {})
        return _row("b6_quests_quota_vote", f"b6_first_quota_{diff}", f"b6_quota_{onb}", snap, state_tag=f"{diff}_{onb}_food{has_food}")

    handler = rng.choice(HANDLERS_SOLVABLE)
    if sub == "quota_vote":
        onb = rng.choice(["visit_kiosk", "talk_to_moar"])
        p_inv = {"baked_potato": 10, "catfish": 8, "carp": 6}
        goal = f"Complete the first quota and vote for {handler.title()} as demo handler"
        snap = make_v3_snapshot(world, rng, goal=goal, difficulty=diff, unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], onboarding_steps=[onb], player_inventories=[p_inv], quota={"phase": "none", "required": macros})
        return _row("b6_quests_quota_vote", f"b6_quota_vote_{handler}", f"b6_vote_{handler}", snap, state_tag=f"{diff}_{onb}")

    if sub == "make_a_friend":
        qid = f"make_a_friend_{handler}"
        onb = rng.choice(["done", "return_to_moar"])
        goal = f"Complete the {qid} quest"
        snap = make_v3_snapshot(world, rng, goal=goal, difficulty=diff, unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], onboarding_steps=[onb], demo_phase="voted", demo_handler=handler, quota={"phase": "completed", "complete": True})
        return _row("b6_quests_quota_vote", f"b6_{qid}", f"b6_{qid}", snap, target_quests=[qid], state_tag=f"{diff}_{onb}")

    if sub == "demo_m1":
        qid = f"demo_m1_{handler}"
        goal = f"Complete the {qid} quest"
        snap = make_v3_snapshot(world, rng, goal=goal, difficulty=diff, unlocked_islands=["0,0", "0,-1", "-1,-1"], completed_quests=["rocketship_tutorial", f"make_a_friend_{handler}"], onboarding_steps=["done"], demo_phase="revealed", demo_handler=handler, quota={"phase": "completed", "complete": True}, money=rng.randint(500, 900))
        return _row("b6_quests_quota_vote", f"b6_{qid}", f"b6_{qid}", snap, target_quests=[qid], target_items=["potato", "wheat", "twig"], state_tag=f"{diff}_revealed")

    # tutorial_trade_cake (1 apple_pie after demo_m1)
    goal = "Complete the tutorial_trade_cake quest"
    snap = make_v3_snapshot(world, rng, goal=goal, difficulty=diff, unlocked_islands=["0,0", "0,-1", "-1,-1"], completed_quests=["rocketship_tutorial", f"make_a_friend_{handler}", f"demo_m1_{handler}"], extra_unlocked_recipes=["recipe_apple_pie"], onboarding_steps=["done"], demo_phase="revealed", demo_handler=handler, placed_stations={"cowboy_oven": 1, "mill": 1, "crafter": 1}, money=rng.randint(600, 1200))
    return _row("b6_quests_quota_vote", "b6_tutorial_trade_cake", "b6_trade_cake", snap, target_quests=["tutorial_trade_cake"], target_items=["apple_pie"], state_tag=diff)


def _gen_b7_coop_2p(world: AgronautsWorld, rng: random.Random) -> dict:
    sub = rng.choices(["team_sum", "coop_tutorial", "transfer", "coop_quota_vote", "coop_m1"], weights=[0.25, 0.20, 0.27, 0.16, 0.12], k=1)[0]
    if sub == "team_sum":
        item = rng.choice(["pebble", "twig", "clay", "berry", "fillow_fiber"])
        qty = rng.choice([16, 20, 30, 40])
        goal = f"Team up to gather {qty} {_pretty(item)}"
        snap = make_v3_snapshot(world, rng, goal=goal, player_count=2, unlocked_islands=["0,0"])
        return _row("b7_coop_2p", f"b7_team_sum_{item}", f"b7_ts_{item}", snap, target_items=[item], state_tag=f"q{qty}")
    if sub == "coop_tutorial":
        goal = "Team up to complete the rocketship_tutorial quest"
        snap = make_v3_snapshot(world, rng, goal=goal, player_count=2, unlocked_islands=["0,0"])
        return _row("b7_coop_2p", "b7_coop_tutorial", "b7_tut", snap, target_quests=["rocketship_tutorial"], state_tag="cold_2p")
    if sub == "transfer":
        giver, receiver = rng.choice([("player-1", "player-2"), ("player-2", "player-1")])
        g_name = "Player 1" if giver == "player-1" else "Player 2"
        r_name = "Player 2" if receiver == "player-2" else "Player 1"
        item = rng.choice(["pebble", "twig", "clay", "fillow_fiber", "wheat", "potato", "flour"])
        qty = rng.randint(4, 12)
        cross = rng.random() < 0.45
        p_isls = ["0,0", "0,-1"] if cross else ["0,0", "0,0"]
        unlocked = ["0,0", "0,-1"] if cross else ["0,0"]
        held_already = rng.random() < 0.5 or item in ("potato", "flour", "wheat")
        invs = [{}, {}]
        if held_already:
            invs[0 if giver == "player-1" else 1][item] = qty + rng.randint(0, 4)
        goal = f"{g_name} gives {r_name} {qty} {_pretty(item)}"
        snap = make_v3_snapshot(world, rng, goal=goal, player_count=2, unlocked_islands=unlocked, player_islands=p_isls, player_inventories=invs)
        return _row("b7_coop_2p", "b7_transfer_cross" if cross else "b7_transfer_same", f"b7_xf_{item}", snap, target_items=[item], state_tag=f"cross{cross}_held{held_already}")
    diff = rng.choices(DIFFICULTIES, weights=DIFF_WEIGHTS, k=1)[0]
    handler = rng.choice(HANDLERS_SOLVABLE)
    if sub == "coop_quota_vote":
        macros = _random_quota_macros(rng, 2, diff)
        invs = [{"baked_potato": 8, "catfish": 6}, {"baked_potato": 8, "carp": 8}]
        goal = f"Team up to complete the first quota and vote for {handler.title()} as demo handler"
        snap = make_v3_snapshot(world, rng, goal=goal, player_count=2, difficulty=diff, unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], onboarding_steps=["visit_kiosk", "visit_kiosk"], player_inventories=invs, quota={"phase": "none", "required": macros})
        return _row("b7_coop_2p", f"b7_coop_quota_vote_{handler}", f"b7_qv_{handler}", snap, state_tag=diff)
    qid = f"demo_m1_{handler}"
    goal = f"Team up to complete the {qid} quest"
    snap = make_v3_snapshot(world, rng, goal=goal, player_count=2, difficulty=diff, unlocked_islands=["0,0", "0,-1", "-1,-1"], completed_quests=["rocketship_tutorial", f"make_a_friend_{handler}"], onboarding_steps=["done", "done"], demo_phase="revealed", demo_handler=handler, quota={"phase": "completed", "complete": True}, money=700)
    return _row("b7_coop_2p", f"b7_coop_{qid}", f"b7_{qid}", snap, target_quests=[qid], state_tag=diff)


def _gen_b8_escalate_and_hard_neg(world: AgronautsWorld, rng: random.Random) -> dict:
    # 75% true <|escalate|> (6% of total dataset) / 25% paired solvable hard negatives (2% of total dataset)
    if rng.random() < 0.75:
        trig = rng.choice([
            "marathon_demo", "locked_recipe", "unobtainable_resource", "spawners_disabled",
            "unknown_entity", "player_mismatch", "dynamic_event", "world_lost_elite", "rival_handler_locked", "unaffordable_stone_hoe",
        ])
        if trig == "marathon_demo":
            q = rng.choice(["demo_m2_don", "demo_m2_ruberry", "demo_m2_tock", "demo_m3_don", "demo_m4_don", "demo_m5_don", "demo_wrapup_moar"])
            goal = f"Complete the {q} quest"
            snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], island_tokens=0)
            return _row("b8_escalate_and_hard_neg", f"b8_esc_marathon_{q}", f"b8_esc_{q}", snap, expect_escalate=True, target_quests=[q], state_tag="marathon")
        if trig == "locked_recipe":
            rec_item = rng.choice(["apple_pie", "aubergine_pie", "stuffed_tomato", "sha_warm_a", "brrr_pepper_risotto"])
            goal = f"Cook 2 {_pretty(rec_item)}"
            snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], omit_recipes={f"recipe_{rec_item}"})
            return _row("b8_escalate_and_hard_neg", "b8_esc_locked_recipe", f"b8_esc_lock_{rec_item}", snap, expect_escalate=True, target_items=[rec_item], state_tag="locked_recipe")
        if trig == "unobtainable_resource":
            item = rng.choice(["obsidian", "quartz_crystal", "red_quartz", "ball_of_wiring"])
            goal = f"Gather {rng.randint(5, 20)} {_pretty(item)}"
            snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0", "0,-1"], island_tokens=0)
            return _row("b8_escalate_and_hard_neg", f"b8_esc_unobtainable_{item}", f"b8_esc_unob_{item}", snap, expect_escalate=True, target_items=[item], state_tag="0_tokens")
        if trig == "spawners_disabled":
            item = rng.choice(["pebble", "twig", "fillow_fiber"])
            goal = f"Gather {rng.choice([25, 35, 50])} {_pretty(item)}"
            snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], resource_map={}, spawners_disabled=True)
            return _row("b8_escalate_and_hard_neg", f"b8_esc_depleted_{item}", f"b8_esc_dep_{item}", snap, expect_escalate=True, target_items=[item], state_tag="spawners_disabled")
        if trig == "unknown_entity":
            fake = rng.choice(["plasma furnace", "dragon fruit", "quantum hoe", "moonberry pie"])
            goal = f"Craft {rng.randint(1, 3)} {fake}"
            snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0", "0,-1"])
            return _row("b8_escalate_and_hard_neg", "b8_esc_unknown_entity", f"b8_esc_unk_{fake.replace(' ', '_')}", snap, expect_escalate=True, state_tag="unknown")
        if trig == "player_mismatch":
            goal = rng.choice(["Player 2 gives Player 1 8 pebble", "Team up to gather 20 clay", "Player 1 gives Player 2 5 twig"])
            snap = make_v3_snapshot(world, rng, goal=goal, player_count=1, unlocked_islands=["0,0"])
            return _row("b8_escalate_and_hard_neg", "b8_esc_player_mismatch", "b8_esc_pmis", snap, expect_escalate=True, state_tag="1p_2p_goal")
        if trig == "dynamic_event":
            goal = rng.choice(["Wait for the travelling salesman Trade to spawn on a random unvisited island and buy mango_sapling", "Find the next random meteor event and mine its drop"])
            snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], salesman_island="")
            return _row("b8_escalate_and_hard_neg", "b8_esc_dynamic_event", "b8_esc_dyn", snap, expect_escalate=True, state_tag="no_salesman")
        if trig == "world_lost_elite":
            goal = rng.choice(["Complete the first quota at the MOAR Kiosk", "Gather 10 pebble", "Cook 2 baked potato"])
            snap = make_v3_snapshot(world, rng, goal=goal, difficulty="hardcore", world_lost=True, unlocked_islands=["0,0", "0,-1"])
            return _row("b8_escalate_and_hard_neg", "b8_esc_world_lost", "b8_esc_world_lost", snap, expect_escalate=True, state_tag="world_lost")
        if trig == "rival_handler_locked":
            active, rival = rng.choice([("don", "tock"), ("tock", "ruberry"), ("ruberry", "don"), ("serpent", "don"), ("don", "serpent")])
            goal = rng.choice([f"Complete the demo_m1_{rival} quest", f"Buy 3 salt from {rival.title()}" if rival in ("don", "serpent") else f"Buy 3 flour from {rival.title()}"])
            snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0", "0,-1", "-1,-1"], demo_phase="revealed", demo_handler=active, completed_quests=["rocketship_tutorial", f"make_a_friend_{active}"])
            return _row("b8_escalate_and_hard_neg", "b8_esc_rival_handler", f"b8_esc_rival_{active}_{rival}", snap, expect_escalate=True, state_tag=f"active_{active}")
        # unaffordable_stone_hoe ($11,250 in df555005 with $500 cash & no sellables)
        goal = "Buy 1 stone hoe from Moar"
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], money=rng.randint(100, 500))
        return _row("b8_escalate_and_hard_neg", "b8_esc_unaffordable_stone_hoe", "b8_esc_stone_hoe", snap, expect_escalate=True, target_items=["stone_hoe"], state_tag="low_money")

    # Paired solvable hard negatives (MUST bundle, NEVER escalate!)
    hn = rng.choice(["spawner_solvable", "locked_0m1_solvable", "baseline_delta_solvable"])
    if hn == "spawner_solvable":
        item = rng.choice(["pebble", "twig", "fillow_fiber"])
        qty = rng.choice([25, 35, 40])
        rmap = _meadow_resource_map(rng, ["0,0"], low_t0=True)
        goal = f"Gather {qty} {_pretty(item)}"
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], resource_map=rmap, spawners_disabled=False)
        return _row("b8_escalate_and_hard_neg", "b8_hard_neg_spawner_solvable", f"b8_hn_sp_{item}", snap, expect_escalate=False, target_items=[item], state_tag=f"solvable_q{qty}")
    if hn == "locked_0m1_solvable":
        item = rng.choice(["potato_seed", "garlic_seed", "sugar_beet_seed", "aubergine_seed"])
        qty = rng.randint(2, 6)
        goal = f"Buy {qty} {_pretty(item)} from Moar"
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], bridges_per_player=10, money=500, containers={"rocket_ship": {"wheat_seed": 10}})
        return _row("b8_escalate_and_hard_neg", "b8_hard_neg_locked_0m1_solvable", f"b8_hn_0m1_{item}", snap, expect_escalate=False, target_items=[item], target_quests=["rocketship_tutorial"], state_tag="solvable_0m1")
    delta = rng.randint(2, 4)
    goal = f"Craft {delta} more bridges"
    snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], placed_stations={"crafter": 1, "fillow_loom": 1}, bridges_per_player=10)
    return _row("b8_escalate_and_hard_neg", "b8_hard_neg_baseline_delta", "b8_hn_bridge_delta", snap, expect_escalate=False, target_items=["bridge"], state_tag=f"d{delta}")


def _gen_b9_difficulty_classes_ransom(world: AgronautsWorld, rng: random.Random) -> dict:
    sub = rng.choice([
        "diff_quota", "tinkerer_build", "farmer_composter", "merchant_barter",
        "merchant_sell", "angler_fishing", "nutritionist_quota", "reputation_buy",
        "veteran_ransom_sell", "veteran_ransom_ultimatum",
    ])
    if sub == "diff_quota":
        diff = rng.choice(["medium", "hard", "hardcore"])
        macros = _random_quota_macros(rng, 1, diff)
        p_inv = {"baked_potato": 14, "catfish": 12, "carp": 10}
        goal = f"Complete the {diff}-difficulty first quota at MOAR Kiosk"
        snap = make_v3_snapshot(world, rng, goal=goal, difficulty=diff, unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], onboarding_steps=["visit_kiosk"], player_inventories=[p_inv], quota={"phase": "active", "required": macros, "time_left": rng.randint(600, 2200)})
        return _row("b9_difficulty_classes_ransom", f"b9_diff_quota_{diff}", f"b9_dq_{diff}", snap, state_tag=diff)
    if sub == "tinkerer_build":
        bld = rng.choice(["cowboy_oven", "bloomery_furnace", "mill", "crafter", "draft_plough"])
        goal = f"Build a {_pretty(bld)} as a Tinkerer"
        snap = make_v3_snapshot(world, rng, goal=goal, player_classes=["tinkerer"], unlocked_islands=["0,0"])
        return _row("b9_difficulty_classes_ransom", "b9_tinkerer_build", f"b9_tink_{bld}", snap, target_buildings=[bld], state_tag="tinkerer")
    if sub == "farmer_composter":
        goal = "Build a composter on island 0,0"
        snap = make_v3_snapshot(world, rng, goal=goal, player_classes=["farmer"], unlocked_islands=["0,0"], unlocked_buildings=["composter"])
        return _row("b9_difficulty_classes_ransom", "b9_farmer_composter", "b9_farmer_comp", snap, target_buildings=["composter"], state_tag="farmer")
    if sub == "merchant_barter":
        item = rng.choice(["tomato_seed", "apple_sapling", "onion_seed", "potato_seed"])
        qty = rng.randint(2, 6)
        goal = f"Buy {qty} {_pretty(item)} from Moar"
        snap = make_v3_snapshot(world, rng, goal=goal, player_classes=["merchant"], unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], money=rng.randint(300, 600))
        return _row("b9_difficulty_classes_ransom", "b9_merchant_barter", f"b9_merch_{item}", snap, target_items=[item], state_tag="merchant")
    if sub == "merchant_sell":
        item, qty = rng.choice([("catfish", 4), ("salmon", 5), ("bass", 6), ("baked_potato", 6)])
        goal = f"Sell {qty} {_pretty(item)} to Moar as a Merchant"
        snap = make_v3_snapshot(
            world, rng, goal=goal, player_classes=["merchant"], difficulty=rng.choice(["easy", "medium"]),
            reputation={"moar": rng.choice([0, 20, 40])}, unlocked_islands=["0,0", "0,-1"],
            completed_quests=["rocketship_tutorial"], onboarding_steps=["done"],
            money=rng.randint(50, 200), player_inventories=[{item: qty}],
        )
        return _row("b9_difficulty_classes_ransom", "b9_merchant_sell", f"b9_msell_{item}", snap, target_items=[item], state_tag="merchant_sell")
    if sub == "angler_fishing":
        fish = rng.choice(["salmon", "pike", "catfish", "carp", "sturgeon", "bass"])
        qty = rng.randint(2, 5)
        goal = f"Fish {qty} {_pretty(fish)} on island 1,0 as an Angler"
        snap = make_v3_snapshot(
            world, rng, goal=goal, player_classes=["angler"], unlocked_islands=["0,0", "0,-1", "1,0"],
            completed_quests=["rocketship_tutorial"], onboarding_steps=["done"],
            player_inventories=[{"basic_fishing_pole": 1}],
        )
        return _row("b9_difficulty_classes_ransom", "b9_angler_fishing", f"b9_angler_{fish}", snap, target_items=[fish, "basic_fishing_pole"], state_tag="angler_1_0")
    if sub == "nutritionist_quota":
        diff = rng.choice(["easy", "medium", "hard"])
        macros = _random_quota_macros(rng, 1, diff)
        p_inv = {"baked_potato": 10, "catfish": 10, "carp": 8}
        goal = "Complete the first quota at MOAR Kiosk"
        snap = make_v3_snapshot(world, rng, goal=goal, difficulty=diff, player_classes=["nutritionist"], unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], onboarding_steps=["visit_kiosk"], player_inventories=[p_inv], quota={"phase": "active", "required": macros})
        return _row("b9_difficulty_classes_ransom", "b9_nutritionist_quota", f"b9_nutr_{diff}", snap, state_tag=f"nutr_{diff}")
    if sub == "reputation_buy":
        rep = rng.choice([-40, -20, 25, 60])
        item = rng.choice(["potato_seed", "aubergine_seed", "tomato_seed", "apple_sapling"])
        qty = rng.randint(2, 5)
        goal = f"Buy {qty} {_pretty(item)} from Moar"
        snap = make_v3_snapshot(world, rng, goal=goal, difficulty="medium", reputation={"moar": rep}, unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], money=rng.randint(450, 900))
        return _row("b9_difficulty_classes_ransom", "b9_reputation_buy", f"b9_rep_{item}", snap, target_items=[item], state_tag=f"rep_{rep}")
    if sub == "veteran_ransom_sell":
        r_isl = rng.choice(["1,0", "0,1"])
        item, qty = rng.choice([("sturgeon", 4), ("catfish", 6), ("pike", 6), ("salmon", 6)])
        goal = f"Sell {qty} {_pretty(item)} to Moar to earn money and pay down the island {r_isl} ransom"
        snap = make_v3_snapshot(
            world, rng, goal=goal, difficulty="hard", world_hp=2,
            island_ransom={r_isl: 1250}, unlocked_islands=["0,0", "0,-1", r_isl],
            completed_quests=["rocketship_tutorial"], onboarding_steps=["done"],
            money=rng.randint(100, 300), player_inventories=[{item: qty}],
        )
        return _row("b9_difficulty_classes_ransom", "b9_veteran_ransom_sell", f"b9_ransom_{item}", snap, target_items=[item], state_tag=f"ransom_{r_isl}")
    # veteran_ransom_ultimatum
    macros = _random_quota_macros(rng, 1, "hard")
    p_inv = {"baked_potato": 14, "catfish": 14, "carp": 10}
    goal = "Complete the active quota at MOAR Kiosk before world HP runs out"
    snap = make_v3_snapshot(world, rng, goal=goal, difficulty="hard", world_hp=1, island_ransom={"1,0": 1250}, unlocked_islands=["0,0", "0,-1", "1,0"], completed_quests=["rocketship_tutorial"], onboarding_steps=["done"], player_inventories=[p_inv], quota={"phase": "active", "required": macros, "ultimatum": "active", "time_left": 1200})
    return _row("b9_difficulty_classes_ransom", "b9_veteran_ultimatum", "b9_vet_ult", snap, state_tag="hp1_ransom")


def _gen_b10_onboarding_handlers_shops(world: AgronautsWorld, rng: random.Random) -> dict:
    sub = rng.choice(["onboarding_kiosk", "onboarding_moar_shop", "handler_shop", "handler_m1_bridge", "trade_salesman", "unlock_outer_island"])
    if sub == "onboarding_kiosk":
        goal = "Unlock the MOAR Kiosk by talking to Moar on island 0,-1"
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], onboarding_steps=["talk_to_moar"])
        return _row("b10_onboarding_handlers_shops", "b10_onboarding_kiosk", "b10_onb_kiosk", snap, state_tag="talk_to_moar")
    if sub == "onboarding_moar_shop":
        item = rng.choice(["potato_seed", "garlic_seed", "onion_seed", "aubergine_seed"])
        qty = rng.randint(2, 5)
        onb = rng.choice(["talk_to_moar", "return_to_moar"])
        goal = f"Buy {qty} {_pretty(item)} from Moar"
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0", "0,-1"], completed_quests=["rocketship_tutorial"], onboarding_steps=[onb], money=500)
        return _row("b10_onboarding_handlers_shops", f"b10_onb_shop_{onb}", f"b10_onb_{item}", snap, target_items=[item], state_tag=onb)
    if sub == "handler_shop":
        handler, item, cost_need = rng.choice([
            ("don", "salt", 100), ("don", "fired_clay", 300), ("don", "flatbread", 500),
            ("ruberry", "flour", 300), ("ruberry", "dough", 400), ("ruberry", "sugar", 500),
            ("tock", "pebble", 200), ("tock", "fillow_twine", 300), ("tock", "fillow_rope", 300),
            ("serpent", "salt", 100), ("serpent", "starch", 400), ("serpent", "bass", 500), ("serpent", "salmon", 600),
        ])
        qty = rng.randint(1, 3)
        goal = f"Bridge to island -1,-1 and buy {qty} {_pretty(item)} from {handler.title()}"
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0", "0,-1", "-1,-1"], completed_quests=["rocketship_tutorial", f"make_a_friend_{handler}"], onboarding_steps=["done"], demo_phase="revealed", demo_handler=handler, money=max(600, cost_need * qty))
        return _row("b10_onboarding_handlers_shops", f"b10_shop_{handler}", f"b10_shop_{handler}_{item}", snap, target_items=[item], state_tag=f"h_{handler}")
    if sub == "handler_m1_bridge":
        handler = rng.choice(HANDLERS_SOLVABLE)
        goal = f"Cross to {handler.title()}'s camp on -1,-1 and turn in demo_m1_{handler}"
        p_inv = {"potato": 15, "wheat": 10, "twig": 10}
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0", "0,-1", "-1,-1"], completed_quests=["rocketship_tutorial", f"make_a_friend_{handler}"], onboarding_steps=["done"], demo_phase="revealed", demo_handler=handler, player_inventories=[p_inv])
        return _row("b10_onboarding_handlers_shops", f"b10_turnin_{handler}", f"b10_m1_{handler}", snap, target_quests=[f"demo_m1_{handler}"], state_tag="ready_turnin")
    if sub == "unlock_outer_island":
        target_isl, cost, prereqs = rng.choice(OUTER_MEADOW_ISLANDS)
        goal = f"Unlock island {target_isl} at the MOAR Station"
        snap = make_v3_snapshot(
            world, rng, goal=goal, unlocked_islands=list(prereqs),
            island_tokens=cost + rng.randint(0, 2),
            completed_quests=["rocketship_tutorial"], onboarding_steps=["done"],
        )
        return _row("b10_onboarding_handlers_shops", f"b10_unlock_{target_isl.replace(',', '_')}", f"b10_isl_{target_isl}", snap, state_tag=f"tok_{cost}")
    # trade_salesman active on an empty unlocked outer Meadow island!
    item = rng.choice(["rice_pod_seed", "spice_berry_seed", "spring_onion_seed", "garbanzoghum_seed", "artishroom_seed"])
    qty = rng.randint(2, 5)
    t_isl, _, prereqs = rng.choice(OUTER_MEADOW_ISLANDS[:5])
    unlocked = list(dict.fromkeys([*prereqs, t_isl]))
    goal = f"Buy {qty} {_pretty(item)} from Trade on island {t_isl}"
    snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=unlocked, completed_quests=["rocketship_tutorial"], onboarding_steps=["done"], salesman_island=t_isl, money=rng.randint(400, 900))
    return _row("b10_onboarding_handlers_shops", "b10_trade_salesman", f"b10_trade_{item}", snap, target_items=[item], state_tag=f"trade_{t_isl}")


def _gen_b11_machines_upgrades_perks_energy(world: AgronautsWorld, rng: random.Random) -> dict:
    sub = rng.choice(["build_machine", "craft_upgrade", "unlock_perk", "composter_perk", "low_energy_work"])
    if sub == "build_machine":
        machine = rng.choice(AUTOMATION_MACHINES)
        placed = {"fillow_loom": 1, "bloomery_furnace": 1} if machine == "crank_thresher" else ({"fillow_loom": 1} if rng.random() < 0.5 else {})
        goal = rng.choice([f"Build a {_pretty(machine)}", f"Construct 1 {_pretty(machine)} on island 0,0"])
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], placed_stations=placed)
        return _row("b11_machines_upgrades_perks_energy", f"b11_machine_{machine}", f"b11_m_{machine}", snap, target_buildings=[machine], state_tag="machine")
    if sub == "craft_upgrade":
        upg = rng.choice(UPGRADE_ITEMS)
        # Supply tier-2 rare ingredients if any are off-meadow so it's solvable
        rec = (world.recipes_by_item.get(upg) or [None])[0]
        p_inv: dict[str, int] = {}
        extra_rec: list[str] = []
        if rec:
            if rec.get("locked"):
                extra_rec.append(rec["id"])
            for ing, q in rec["ingredients"]:
                if ing not in ("twig", "pebble", "fillow_fiber", "clay", "coal", "fillow_twine", "fillow_rope", "fired_clay"):
                    p_inv[ing] = q + rng.randint(0, 2)
        placed = {"crafter": 1} if rng.random() < 0.6 else {}
        goal = f"Craft 1 {_pretty(upg)}"
        snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], extra_unlocked_recipes=extra_rec, placed_stations=placed, player_inventories=[p_inv])
        return _row("b11_machines_upgrades_perks_energy", f"b11_upgrade_{upg}", f"b11_u_{upg}", snap, target_items=[upg], target_buildings=["crafter"], state_tag="upgrade")
    if sub == "unlock_perk":
        perk_id, perk_disp, pts, prereqs = rng.choice(PERK_UNLOCK_SPECS)
        if perk_id == "unlocks_fertilizer" and rng.random() < 0.45:
            goal = "Unlock the unlocks_fertilizer perk in the tablet Skills tab and build a composter"
            snap = make_v3_snapshot(
                world, rng, goal=goal, player_classes=["merchant"], unlocked_islands=["0,0"],
                skill_points=dict(pts), unlocked_perks=list(prereqs),
            )
            return _row("b11_machines_upgrades_perks_energy", "b11_perk_and_composter", "b11_perk_comp", snap, target_buildings=["composter"], state_tag="perk_composter")
        goal = f"Unlock the {perk_disp} perk in the player tablet Skills tab"
        snap = make_v3_snapshot(
            world, rng, goal=goal, unlocked_islands=["0,0"],
            skill_points=dict(pts), unlocked_perks=list(prereqs),
        )
        return _row("b11_machines_upgrades_perks_energy", f"b11_perk_{perk_id}", f"b11_perk_{perk_id}", snap, state_tag=perk_id)
    if sub == "composter_perk":
        is_farmer = rng.random() < 0.5
        goal = "Build a composter on island 0,0"
        snap = make_v3_snapshot(
            world, rng, goal=goal,
            player_classes=["farmer" if is_farmer else "merchant"],
            unlocked_islands=["0,0"],
            unlocked_perks=[] if is_farmer else ["seeds_from_tilling_i", "unlocks_fertilizer"],
            unlocked_buildings=["composter"],
        )
        return _row("b11_machines_upgrades_perks_energy", "b11_composter", "b11_composter", snap, target_buildings=["composter"], state_tag=f"farmer_{is_farmer}")
    # low_energy_work
    item = rng.choice(["pebble", "twig", "clay"])
    qty = rng.choice([10, 15, 20])
    food = rng.choice(["berry", "baked_potato", "apple"])
    goal = f"Eat food to restore energy and gather {qty} {_pretty(item)}"
    snap = make_v3_snapshot(world, rng, goal=goal, unlocked_islands=["0,0"], player_energies=[rng.randint(10, 120)], player_inventories=[{food: 5}])
    return _row("b11_machines_upgrades_perks_energy", "b11_low_energy", f"b11_energy_{item}", snap, target_items=[item, food], state_tag=f"e_low_{food}")


def generate_v3_scenarios(
    world: AgronautsWorld,
    *,
    count: int = 500,
    seed: int = 2000,
    exclude_hashes: set[str] | None = None,
) -> list[dict]:
    rng = random.Random(seed)
    blocked = set(exclude_hashes or ())
    generators = {
        "b1_cold_start": lambda: _gen_b1_cold_start(world, rng),
        "b2_station_craft": lambda: _gen_b2_station_craft(world, rng),
        "b3_farm_container_delivery": lambda: _gen_b3_farm_container_delivery(world, rng),
        "b4_spawner_clay_berry": lambda: _gen_b4_spawner_clay_berry(world, rng),
        "b5_baseline_vs_hold": lambda: _gen_b5_baseline_vs_hold(world, rng),
        "b6_quests_quota_vote": lambda: _gen_b6_quests_quota_vote(world, rng),
        "b7_coop_2p": lambda: _gen_b7_coop_2p(world, rng),
        "b8_escalate_and_hard_neg": lambda: _gen_b8_escalate_and_hard_neg(world, rng),
        "b9_difficulty_classes_ransom": lambda: _gen_b9_difficulty_classes_ransom(world, rng),
        "b10_onboarding_handlers_shops": lambda: _gen_b10_onboarding_handlers_shops(world, rng),
        "b11_machines_upgrades_perks_energy": lambda: _gen_b11_machines_upgrades_perks_energy(world, rng),
    }

    buckets = [b for b, _ in BUCKET_WEIGHTS]
    weights = [w for _, w in BUCKET_WEIGHTS]
    planned: list[str] = []
    for b, w in BUCKET_WEIGHTS:
        planned.extend([b] * max(1, round(count * w)))
    while len(planned) > count:
        planned.pop()
    while len(planned) < count:
        planned.append(rng.choices(buckets, weights=weights, k=1)[0])
    rng.shuffle(planned)

    rows: list[dict] = []
    seen_hashes: set[str] = set(blocked)
    for bucket in planned:
        for _ in range(300):
            item = generators[bucket]()
            h = snapshot_dedup_key(item["snapshot"])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            rows.append(item)
            break

    for idx, row in enumerate(rows, 1):
        row["seed"] = seed
        row["id"] = f"v3s{seed}_scn_{idx:05d}"
    return rows


HOLDOUT_HASHES_PATH = Path(__file__).resolve().parent / "holdout_hashes.json"


def load_default_holdout_hashes() -> set[str]:
    if not HOLDOUT_HASHES_PATH.is_file():
        return set()
    data = json.loads(HOLDOUT_HASHES_PATH.read_text(encoding="utf-8"))
    return {str(h) for h in data.get("hashes") or () if h}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--count", type=int, default=500)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--exclude-jsonl", type=Path, nargs="*", default=[])
    args = p.parse_args(argv)

    world = load_agronauts_world()
    exclude: set[str] = load_default_holdout_hashes()
    for ex_path in args.exclude_jsonl:
        if ex_path.is_file():
            for rec in read_jsonl(ex_path):
                if "messages" in rec:
                    exclude.add(snapshot_dedup_key(json.loads(rec["messages"][1]["content"])))
                elif "snapshot" in rec:
                    exclude.add(snapshot_dedup_key(rec["snapshot"]))

    rows = generate_v3_scenarios(world, count=args.count, seed=args.seed, exclude_hashes=exclude)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "scenarios.jsonl", rows)
    write_review_csv(args.output_dir / "scenarios.csv", rows)

    stats = {
        "build": world.build,
        "count": len(rows),
        "seed": args.seed,
        "buckets": dict(sorted(Counter(r["category"] for r in rows).items())),
        "modes": dict(sorted(Counter(r["snapshot"]["mode"] for r in rows).items())),
        "difficulties": dict(sorted(Counter(r["snapshot"]["world"]["difficulty"] for r in rows).items())),
        "player_classes": dict(sorted(Counter(p["player_class"] for r in rows for p in r["snapshot"]["players"]).items())),
        "expect_escalate": sum(1 for r in rows if r["expect_escalate"]),
        "expect_escalate_pct": round(100.0 * sum(1 for r in rows if r["expect_escalate"]) / max(1, len(rows)), 2),
        "unlocked_recipes_nonempty": sum(1 for r in rows if r["snapshot"]["world"]["unlocked_recipes"]),
        "unique_snapshot_hashes": len({snapshot_dedup_key(r["snapshot"]) for r in rows}),
    }
    write_json(args.output_dir / "scenarios_stats.json", stats)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
