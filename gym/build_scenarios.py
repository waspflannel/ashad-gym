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
from .schema import snapshot_dedup_key, snapshot_to_observations

MEADOW_SCENES = ("fillow_tree", "small_fillow_tree", "Rock", "big_rock")

ISLAND_LAYOUTS: tuple[tuple[str, list[str]], ...] = (
    ("home_only", ["0,0"]),
    ("home_moar", ["0,0", "0,-1"]),
    ("home_east", ["0,0", "1,0"]),
    ("home_south", ["0,0", "0,1"]),
    ("hub_3", ["0,0", "0,-1", "1,0"]),
    ("hub_4", ["0,0", "0,-1", "1,0", "0,1"]),
    ("east_wing", ["0,0", "0,-1", "1,0", "2,0"]),
    ("south_wing", ["0,0", "0,-1", "0,1", "-1,1"]),
    ("quad_cluster", ["0,0", "0,-1", "1,0", "0,1", "1,1"]),
    ("full_8", ["0,0", "0,-1", "0,1", "1,0", "-1,1", "1,1", "1,2", "2,0"]),
)

HOLDOUT_BUCKETS = 12
MAX_CONSECUTIVE_MISSES = 250


def _pretty(ident: str) -> str:
    return ident.replace("_", " ")


def _holdout_bucket(name: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name)) % HOLDOUT_BUCKETS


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


def _pick_layout(world: AgronautsWorld, rng: random.Random, *, min_islands: int = 1, require_islands: list[str] | None = None) -> tuple[str, list[str]]:
    req = set(require_islands or ())
    valid_layouts = [
        (tag, [isl for isl in cells if isl in world.island_info])
        for tag, cells in ISLAND_LAYOUTS
    ]
    cands = [
        (tag, cells)
        for tag, cells in valid_layouts
        if len(cells) >= min_islands and req.issubset(cells)
    ]
    if not cands:
        merged = list(dict.fromkeys(["0,0", *sorted(req), "0,-1", "1,0"]))
        return "custom", [isl for isl in merged if isl in world.island_info]
    return rng.choice(cands)


def _pick_player_starts(unlocked: list[str], pcount: int, rng: random.Random) -> tuple[list[str], str]:
    if pcount == 1:
        isl = rng.choice(unlocked)
        return [isl], f"p1@{isl}"
    p1 = rng.choice(unlocked)
    p2 = rng.choice(unlocked)
    return [p1, p2], f"p1@{p1}_p2@{p2}"


def _supply_item_source(
    world: AgronautsWorld,
    iid: str,
    need: int,
    p1_inv: dict[str, int],
    farm: dict[str, Any],
    unlocked_islands: list[str],
    other_held: dict[str, int] | None = None,
) -> None:
    """Ensure a needed item/crop/fruit has a solvable route in inventory, shop, or planted farm."""
    planted = farm.get("crops_planted") or {}
    held_elsewhere = int((other_held or {}).get(iid, 0))
    if iid in world.crops_by_output:
        seed_id = world.crops_by_output[iid]["seed"]
        if seed_id != "wheat_seed" and not _has_island_shop(world, seed_id):
            seed_held = p1_inv.get(seed_id, 0) + int((other_held or {}).get(seed_id, 0)) + int(planted.get(seed_id, 0))
            if seed_held < max(2, need):
                p1_inv[seed_id] = p1_inv.get(seed_id, 0) + (max(2, need) - seed_held)
        elif _has_island_shop(world, seed_id):
            for e in world.shops_by_item.get(seed_id) or ():
                for isl in e.get("islands") or ():
                    if isl not in unlocked_islands:
                        unlocked_islands.append(isl)
        return
    if iid in world.saplings_by_fruit:
        sap_id = world.saplings_by_fruit[iid]["sapling"]
        if not _has_island_shop(world, sap_id) and sap_id not in p1_inv and sap_id not in planted and sap_id not in (other_held or {}):
            p1_inv[sap_id] = 1
        elif _has_island_shop(world, sap_id):
            for e in world.shops_by_item.get(sap_id) or ():
                for isl in e.get("islands") or ():
                    if isl not in unlocked_islands:
                        unlocked_islands.append(isl)
        return
    has_route = (
        iid in world.gather_by_item
        or any(r.get("station") for r in (world.recipes_by_item.get(iid) or ()))
        or iid in world.mills_by_output
        or _has_island_shop(world, iid)
    )
    if not has_route:
        already = p1_inv.get(iid, 0) + held_elsewhere
        if already < need:
            p1_inv[iid] = p1_inv.get(iid, 0) + (need - already)
    elif _has_island_shop(world, iid):
        for e in world.shops_by_item.get(iid) or ():
            for isl in e.get("islands") or ():
                if isl not in unlocked_islands:
                    unlocked_islands.append(isl)


def _ensure_solvable_ingredients(
    world: AgronautsWorld,
    target_items: list[str],
    p1_inv: dict[str, int],
    farm: dict[str, Any],
    unlocked_islands: list[str],
    *,
    qty_scale: int = 2,
    explicit_needs: list[tuple[str, int]] | None = None,
    other_held: dict[str, int] | None = None,
    placed: dict[str, int] | None = None,
) -> None:
    """Walk transitive recipes/mills/crops/saplings and ensure sourceless items, seeds/saplings, and unbuildable stations are supplied."""
    visited: set[str] = set()
    queue: list[tuple[str, int]] = [(iid, max(1, qty_scale)) for iid in target_items]
    if explicit_needs:
        queue.extend((iid, max(1, int(q))) for iid, q in explicit_needs)
    while queue:
        iid, need = queue.pop()
        if not iid or iid in visited:
            continue
        visited.add(iid)
        _supply_item_source(world, iid, max(1, need), p1_inv, farm, unlocked_islands, other_held)
        recs = [r for r in (world.recipes_by_item.get(iid) or []) if r.get("station")]
        if recs:
            rec = recs[0]
            if placed is not None:
                st = rec.get("station")
                if st and (st not in world.buildings_by_scene or world.buildings_by_scene.get(st, {}).get("locked")):
                    placed[st] = 1
            batches = max(1, (need + rec["crafted_count"] - 1) // max(1, rec["crafted_count"]))
            for ing, q in rec["ingredients"]:
                ing_need = max(1, int(q) * batches)
                _supply_item_source(world, ing, ing_need, p1_inv, farm, unlocked_islands, other_held)
                queue.append((ing, ing_need))
        if iid in world.mills_by_output:
            in_item = world.mills_by_output[iid]["input_item"]
            _supply_item_source(world, in_item, max(1, need), p1_inv, farm, unlocked_islands, other_held)
            queue.append((in_item, max(1, need)))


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
    deplete_islands: set[str] | None = None,
    deplete_scenes: set[str] | None = None,
    only_island_for_extra: str | None = None,
) -> dict[str, dict[str, int]]:
    rmap: dict[str, dict[str, int]] = {}
    deplete_isl = deplete_islands or set()
    deplete_sc = deplete_scenes or set()
    all_scenes = list(dict.fromkeys([*MEADOW_SCENES, *sorted(extra_scenes or ())]))
    for sc in all_scenes:
        if sc not in world.natural_resource_scenes:
            continue
        by_isl: dict[str, int] = {}
        if only_island_for_extra and sc in (extra_scenes or set()):
            for isl in unlocked_islands:
                by_isl[isl] = rng.randint(2, 7) if isl == only_island_for_extra else 0
        elif sc in deplete_sc and deplete_isl:
            alt_islands = [isl for isl in unlocked_islands if isl not in deplete_isl]
            for isl in deplete_isl:
                by_isl[isl] = 0
            for isl in (alt_islands or ["1,0"])[:3]:
                by_isl[isl] = rng.randint(2, 7)
        else:
            for isl in unlocked_islands[:4]:
                by_isl[isl] = rng.randint(2, 7) if isl == "0,0" else rng.randint(1, 6)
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
    else:
        _, unlocked = _pick_layout(world, rng)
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


def _item_has_valid_route(world: AgronautsWorld, iid: str, seen: set[str] | None = None) -> bool:
    """Return True if `iid` has an obtainable route without relying on dead `station=''` recipes."""
    seen = seen or set()
    if iid in seen:
        return True
    seen.add(iid)
    if (
        iid in world.gather_by_item
        or iid in world.mills_by_output
        or iid in world.crops_by_output
        or iid in world.saplings_by_fruit
        or _has_island_shop(world, iid)
    ):
        return True
    recs = world.recipes_by_item.get(iid) or []
    if not recs:
        return True
    valid_recs = [r for r in recs if r.get("station")]
    if not valid_recs:
        return False
    return any(all(_item_has_valid_route(world, ing, set(seen)) for ing, _ in r["ingredients"]) for r in valid_recs)


def _solvable_quests(world: AgronautsWorld) -> list[dict]:
    """Return catalog quests that are genuinely completable when prerequisites are satisfied."""
    blocked_notes = ("impossible_condition.gd", "no NPC or quest in the game's resources gives it", "delivery_requirement.gd")
    blocked_ids = {
        c["subject"].removeprefix("quest:")
        for c in world.claims
        if c.get("subject", "").startswith("quest:")
        and any(tok in (c.get("note") or "") for tok in blocked_notes)
    }
    return [
        g for g in (world.catalog.get("goals") or [])
        if g.get("kind") == "quest"
        and g.get("id")
        and g["id"] not in blocked_ids
        and all(_item_has_valid_route(world, iid) for iid, _ in _quest_required_items(g, world))
    ]


def _quest_prereqs_for(qid: str) -> list[str]:
    """Return completed_quests needed to unlock `qid` cleanly in snapshot."""
    m = re.fullmatch(r"demo_m([1-5])_([a-z]+)", qid)
    if m:
        tier = int(m.group(1))
        npc = m.group(2)
        done = [f"make_a_friend_{npc}"]
        for prev in range(1, tier):
            done.append(f"demo_m{prev}_{npc}")
        return done
    if qid == "demo_wrapup_moar":
        return ["make_a_friend_don", "demo_m1_don", "demo_m2_don", "demo_m3_don", "demo_m4_don", "demo_m5_don"]
    return []


def _quest_required_items(q: dict, world: AgronautsWorld) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for req in q.get("requirements") or []:
        for m in re.finditer(r'&"(\w+)":\s*(\d+)', str(req.get("required_items") or "")):
            out.append((m.group(1), int(m.group(2))))
        if (req.get("script_source") or "").endswith("deliver_wheat_requirement.gd"):
            out.append(("wheat", 10))
        if req.get("required_plant"):
            desc = str(req.get("description") or "").casefold()
            for crop_id in world.crops_by_output:
                if crop_id.replace("_", " ") in desc or crop_id in desc:
                    out.append((crop_id, int(req.get("required_plant_count") or 1)))
                    break
    return out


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
    pcount = 2 if multiplayer else 1
    variant = rng.choice(["standard", "increment", "specific_island"])
    state_tag = rng.choice([
        "fresh", "partial_held", "depleted_home_has_bridge",
        "depleted_home_craft_bridge", "tool_in_backpack", "partial_in_container",
    ])
    layout_tag, unlocked = _pick_layout(
        world, rng, min_islands=2 if "depleted" in state_tag or variant == "specific_island" else 1
    )
    p_islands, p_start_tag = _pick_player_starts(unlocked, pcount, rng)

    qty = rng.randint(3, 18)
    p1_inv: dict[str, int] = {}
    p2_inv: dict[str, int] = {}
    bp_only: list[set[str]] = [set() for _ in range(pcount)]
    placed: dict[str, int] = {}
    containers: dict[str, dict[str, int]] | None = None
    deplete_isl: set[str] = set()
    deplete_sc: set[str] = set()
    only_isl: str | None = None

    if variant == "increment":
        held = rng.randint(2, 6)
        p1_inv[item_id] = held
        delta = rng.randint(3, 10)
        goal = (
            f"Collect {delta} more {_item_phrase(world, item_id, rng, plural=True)} between both players"
            if multiplayer
            else f"Collect {delta} more {_item_phrase(world, item_id, rng, plural=True)}"
        )
        fam = f"gather_more:{item_id}"
    elif variant == "specific_island":
        target_isl = rng.choice([isl for isl in unlocked if isl != "0,0"] or unlocked)
        only_isl = target_isl
        if target_isl != p_islands[0]:
            p1_inv["bridge"] = rng.randint(1, 3)
        goal = f"Travel to island {target_isl} and gather {qty} {_item_phrase(world, item_id, rng, plural=(qty > 1))}"
        fam = f"gather_island:{item_id}:{target_isl}"
    else:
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
        fam = f"gather:{item_id}"

    if state_tag == "partial_held" and variant != "increment":
        held = rng.randint(1, max(1, qty - 1))
        if multiplayer and rng.random() < 0.5:
            p2_inv[item_id] = held
        else:
            p1_inv[item_id] = held
    elif state_tag == "depleted_home_has_bridge" and len(unlocked) >= 2:
        deplete_sc.add(scene)
        deplete_isl.add(p_islands[0])
        p1_inv.setdefault("bridge", rng.randint(2, 4))
    elif state_tag == "depleted_home_craft_bridge" and len(unlocked) >= 2:
        deplete_sc.add(scene)
        deplete_isl.add(p_islands[0])
        placed.update({"crafter": 1, "fillow_loom": 1})
    elif state_tag == "tool_in_backpack":
        tools = _default_tools(world)
        req_tool = tools.get(src.get("tool_required") or "tool_axe")
        if req_tool:
            for idx in range(pcount):
                bp_only[idx].add(req_tool)
    elif state_tag == "partial_in_container":
        containers = {"rocket_ship": {item_id: rng.randint(1, max(1, qty // 2))}}

    rmap = _build_resource_map(
        world, rng, unlocked_islands=unlocked, extra_scenes={scene},
        deplete_islands=deplete_isl, deplete_scenes=deplete_sc, only_island_for_extra=only_isl,
    )
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
        placed_stations=placed, resource_map=rmap, containers=containers,
        player_inventories=[p1_inv, p2_inv][:pcount], player_islands=p_islands, backpack_only_items=bp_only,
    )
    return {
        "category": "gather", "family": fam, "holdout_group": item_id,
        "snapshot": snap, "target_items": [item_id], "state_tag": f"{variant}|{state_tag}|{layout_tag}|{p_start_tag}",
    }


def _gen_farm(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    pcount = 2 if multiplayer else 1
    if world.saplings_by_fruit and rng.random() < 0.16:
        fruit = rng.choice(sorted(world.saplings_by_fruit))
        sap_id = world.saplings_by_fruit[fruit]["sapling"]
        qty = rng.choice([2, 3, 4, 6])
        plant_only = rng.random() < 0.25
        state_tag = rng.choice(["fresh_buy_or_held", "has_sapling", "sapling_in_backpack", "sapling_in_container", "planted", "ripe"])
        if plant_only and state_tag in ("planted", "ripe"):
            state_tag = "has_sapling"
        layout_tag, unlocked_farm = _pick_layout(
            world, rng, require_islands=["0,-1"] if (state_tag == "fresh_buy_or_held" and _has_island_shop(world, sap_id)) else None
        )
        p_islands, p_start_tag = _pick_player_starts(unlocked_farm, pcount, rng)

        p1_inv: dict[str, int] = {}
        bp_only: list[set[str]] = [set() for _ in range(pcount)]
        farm: dict[str, Any] = {}
        placed: dict[str, int] = {}
        containers: dict[str, dict[str, int]] | None = None
        if state_tag == "has_sapling" or (state_tag == "fresh_buy_or_held" and not _has_island_shop(world, sap_id)):
            p1_inv[sap_id] = 1
        elif state_tag == "sapling_in_backpack":
            p1_inv[sap_id] = 1
            bp_only[0].add(sap_id)
        elif state_tag == "sapling_in_container":
            containers = {"rocket_ship": {sap_id: 1}}
        elif state_tag == "planted":
            farm["crops_planted"] = {sap_id: 1}
        elif state_tag == "ripe":
            farm["crops_planted"] = {sap_id: 1}
            farm["crops_harvestable"] = {sap_id: 1}
        else:
            placed.update({"crafter": 1, "fillow_loom": 1})
            p1_inv["bridge"] = 2

        fname = _item_phrase(world, fruit, rng, plural=(qty > 1))
        if plant_only:
            goal = rng.choice([
                f"Plant 1 {_pretty(sap_id)} on the island",
                f"Get 1 {_pretty(sap_id)} planted on untilled ground",
            ])
            fam = f"plant_sapling:{sap_id}"
        else:
            goal = rng.choice([
                f"Grow and harvest {qty} {fname}",
                f"Get {qty} {fname} from a {_pretty(sap_id)}",
                f"Harvest {qty} {fname} for me",
            ])
            fam = f"farm:{fruit}"
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked_farm, money=rng.randint(350, 900),
            placed_stations=placed, farm=farm, containers=containers,
            player_inventories=[p1_inv, {}][:pcount], player_islands=p_islands, backpack_only_items=bp_only,
        )
        return {
            "category": "farm", "family": fam, "holdout_group": fruit,
            "snapshot": snap, "target_items": [fruit, sap_id],
            "state_tag": f"{state_tag}|{layout_tag}|{p_start_tag}",
        }

    crops = sorted(world.crops_by_output)
    if not crops:
        return None
    crop_id = rng.choice(crops)
    cinfo = world.crops_by_output[crop_id]
    seed_id = cinfo["seed"]
    plants = rng.randint(2, 6)
    qty = plants * max(1, int(cinfo["average_drop"]))
    state_tag = rng.choice([
        "untilled_has_seeds", "untilled_buy_or_ship", "seeds_in_backpack",
        "seeds_in_container", "tilled_unplanted", "planted_dry", "watered_growing", "ripe", "partial_held",
    ])
    layout_tag, unlocked_crop = _pick_layout(
        world, rng, require_islands=["0,-1"] if (state_tag == "untilled_buy_or_ship" and _has_island_shop(world, seed_id)) else None
    )
    p_islands, p_start_tag = _pick_player_starts(unlocked_crop, pcount, rng)

    p1_inv: dict[str, int] = {}
    bp_only: list[set[str]] = [set() for _ in range(pcount)]
    farm: dict[str, Any] = {}
    containers: dict[str, dict[str, int]] | None = None
    if state_tag == "untilled_has_seeds":
        p1_inv[seed_id] = plants + rng.randint(0, 2)
    elif state_tag == "seeds_in_backpack":
        p1_inv[seed_id] = plants
        bp_only[0].add(seed_id)
    elif state_tag == "seeds_in_container":
        containers = {"rocket_ship": {seed_id: plants}}
        if p_islands[0] != "0,0":
            p1_inv["bridge"] = 2
    elif state_tag == "untilled_buy_or_ship":
        if seed_id != "wheat_seed" and not _has_island_shop(world, seed_id):
            p1_inv[seed_id] = plants
        else:
            p1_inv["bridge"] = 2
    elif state_tag == "tilled_unplanted":
        p1_inv[seed_id] = plants
        farm = {"tiles_tilled": plants, "tiles_unplanted": {p_islands[0]: plants}, "tiles_dry": {p_islands[0]: plants}}
    elif state_tag == "planted_dry":
        farm = {"tiles_tilled": plants, "tiles_dry": {p_islands[0]: plants}, "crops_planted": {seed_id: plants}, "crops_watered": {seed_id: 0}}
    elif state_tag == "watered_growing":
        farm = {"tiles_tilled": plants, "tiles_watered": plants, "crops_planted": {seed_id: plants}, "crops_watered": {seed_id: plants}}
    elif state_tag == "ripe":
        farm = {
            "tiles_tilled": plants, "tiles_watered": plants,
            "crops_planted": {seed_id: plants}, "crops_watered": {seed_id: plants}, "crops_harvestable": {seed_id: plants},
        }
    elif state_tag == "partial_held":
        p1_inv[crop_id] = max(1, qty // 2)
        p1_inv[seed_id] = plants

    goal_kind = rng.choice(["harvest", "plant_water", "till_only"]) if state_tag in ("untilled_has_seeds", "tilled_unplanted", "planted_dry") else "harvest"
    cname = _item_phrase(world, crop_id, rng, plural=(qty > 1))
    sname = _item_phrase(world, seed_id, rng, plural=(plants > 1))
    if goal_kind == "plant_water":
        goal = rng.choice([
            f"Plant and water {plants} {sname}",
            f"Get {plants} {sname} planted and watered on the farm",
        ])
        fam = f"plant_water:{seed_id}"
    elif goal_kind == "till_only" and state_tag == "untilled_has_seeds":
        goal = f"Till {plants} farm tiles and plant {plants} {sname}"
        fam = f"till_plant:{seed_id}"
    else:
        goal = rng.choice([
            f"Farm and harvest {qty} {cname}",
            f"Grow {cname} until we have {qty}",
            f"Harvest {qty} {cname} from the farm",
            f"We need {qty} {cname} — grow and harvest them",
        ])
        fam = f"farm:{crop_id}"
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked_crop, money=rng.randint(250, 750),
        farm=farm, containers=containers, player_inventories=[p1_inv, {}][:pcount],
        player_islands=p_islands, backpack_only_items=bp_only,
    )
    return {
        "category": "farm", "family": fam, "holdout_group": crop_id,
        "snapshot": snap, "target_items": [crop_id, seed_id],
        "state_tag": f"{goal_kind}|{state_tag}|{layout_tag}|{p_start_tag}",
    }


def _gen_build(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    buildings = [b for b in world.buildings_by_scene.values() if b["ingredients"]]
    if not buildings:
        return None
    binfo = rng.choice(buildings)
    scene = binfo["scene"]
    pcount = 2 if multiplayer else 1
    state_tag = rng.choice([
        "fresh", "partial_mats", "ready_to_place", "depleted_home_mats",
        "mats_in_container", "mats_split_p1_p2" if multiplayer else "partial_mats",
    ])
    layout_tag, unlocked_islands = _pick_layout(world, rng, min_islands=2)
    p_islands, p_start_tag = _pick_player_starts(unlocked_islands, pcount, rng)

    p1_inv: dict[str, int] = {}
    p2_inv: dict[str, int] = {}
    containers: dict[str, dict[str, int]] | None = None
    unlocked_recipes = [binfo["recipe_id"]] if binfo["locked"] else []
    needed_ings = [i for i, _ in binfo["ingredients"]]
    extra_scenes = _needed_natural_scenes(world, needed_ings)
    deplete_sc: set[str] = set()
    deplete_isl: set[str] = set()

    if state_tag == "ready_to_place":
        for ing, q in binfo["ingredients"]:
            p1_inv[ing] = q
    elif state_tag == "partial_mats":
        for ing, q in binfo["ingredients"]:
            if rng.random() < 0.65:
                amt = rng.randint(1, q)
                if multiplayer and rng.random() < 0.5:
                    p2_inv[ing] = amt
                else:
                    p1_inv[ing] = amt
    elif state_tag == "mats_split_p1_p2" and multiplayer:
        for idx_i, (ing, q) in enumerate(binfo["ingredients"]):
            if idx_i % 2 == 0:
                p1_inv[ing] = q
            else:
                p2_inv[ing] = q
    elif state_tag == "mats_in_container":
        containers = {"rocket_ship": {ing: q for ing, q in binfo["ingredients"]}}
        if p_islands[0] != "0,0":
            p1_inv["bridge"] = 2
    elif state_tag == "depleted_home_mats":
        if extra_scenes:
            deplete_sc.add(rng.choice(sorted(extra_scenes)))
            deplete_isl.add(p_islands[0])
        p1_inv["bridge"] = 2

    placed: dict[str, int] = {}
    for ing, _ in binfo["ingredients"]:
        for rec in world.recipes_by_item.get(ing) or []:
            if rec.get("station"):
                placed[rec["station"]] = 1
                if rec["locked"]:
                    unlocked_recipes.append(rec["id"])

    other_held: dict[str, int] = dict(p2_inv)
    for k, v in ((containers or {}).get("rocket_ship") or {}).items():
        other_held[k] = other_held.get(k, 0) + v
    _ensure_solvable_ingredients(
        world, needed_ings, p1_inv, {}, unlocked_islands, qty_scale=1,
        explicit_needs=binfo["ingredients"], other_held=other_held, placed=placed,
    )
    rmap = _build_resource_map(
        world, rng, unlocked_islands=unlocked_islands, extra_scenes=extra_scenes,
        deplete_islands=deplete_isl, deplete_scenes=deplete_sc,
    )
    bname = rng.choice([binfo["display_name"].lower(), _pretty(scene)])
    on_island = rng.random() < 0.25 and len(unlocked_islands) >= 2
    if on_island:
        dest = rng.choice([isl for isl in unlocked_islands if isl != p_islands[0]] or unlocked_islands)
        if dest != p_islands[0]:
            p1_inv.setdefault("bridge", 2)
        goal = f"Travel to island {dest} and build a {bname}"
        fam = f"build_on:{scene}:{dest}"
    else:
        goal = rng.choice([
            f"Build a {bname}",
            f"Construct and place a {bname} on the island",
            f"Set up 1 {bname} for us",
            f"Can you build a {bname}?",
        ])
        fam = f"build:{scene}"
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked_islands,
        money=rng.randint(300, 1200), unlocked_recipes=unlocked_recipes,
        placed_stations=placed, resource_map=rmap, containers=containers,
        player_inventories=[p1_inv, p2_inv][:pcount], player_islands=p_islands,
    )
    return {
        "category": "build", "family": fam, "holdout_group": scene,
        "snapshot": snap, "target_buildings": [scene], "target_items": needed_ings,
        "state_tag": f"{state_tag}|{layout_tag}|{p_start_tag}",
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
    state_tag = rng.choice([
        "station_missing", "station_placed", "partial_ingredients",
        "ingredients_ready", "farm_in_progress", "intermediate_held", "ingredients_in_container",
    ])
    layout_tag, unlocked_islands = _pick_layout(world, rng, min_islands=3)
    p_islands, p_start_tag = _pick_player_starts(unlocked_islands, pcount, rng)

    p1_inv: dict[str, int] = {}
    p2_inv: dict[str, int] = {}
    placed: dict[str, int] = {}
    farm: dict[str, Any] = {}
    containers: dict[str, dict[str, int]] | None = None
    unlocked_recipes: list[str] = []
    if rec["locked"]:
        unlocked_recipes.append(rec["id"])

    def _collect_locked(iid: str, seen: set[str]) -> None:
        if iid in seen:
            return
        seen.add(iid)
        for r in world.recipes_by_item.get(iid) or []:
            if r["locked"]:
                unlocked_recipes.append(r["id"])
            st = r.get("station")
            if st and (st not in world.buildings_by_scene or world.buildings_by_scene.get(st, {}).get("locked")):
                placed[st] = 1
            for ing, _ in r["ingredients"]:
                _collect_locked(ing, seen)

    _collect_locked(item_id, set())

    if station not in world.buildings_by_scene or world.buildings_by_scene.get(station, {}).get("locked"):
        placed[station] = 1
        if state_tag == "station_missing":
            state_tag = "station_placed"
    elif state_tag != "station_missing":
        placed[station] = 1
    for helper_st in ("crafter", "fillow_loom", "mill"):
        if helper_st != station and rng.random() < 0.4:
            placed[helper_st] = 1

    batches = max(1, (qty + rec["crafted_count"] - 1) // max(1, rec["crafted_count"]))
    for ing, ing_q in rec["ingredients"]:
        total_need = ing_q * batches
        if state_tag == "ingredients_ready":
            p1_inv[ing] = total_need
        elif state_tag == "ingredients_in_container":
            containers = containers or {"rocket_ship": {}}
            containers["rocket_ship"][ing] = total_need
        elif state_tag == "partial_ingredients" and rng.random() < 0.65:
            amt = rng.randint(1, total_need)
            if multiplayer and rng.random() < 0.5:
                p2_inv[ing] = amt
            else:
                p1_inv[ing] = amt
        elif state_tag == "intermediate_held" and (ing in world.recipes_by_item or ing in world.mills_by_output):
            p1_inv[ing] = total_need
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

    other_held: dict[str, int] = dict(p2_inv)
    for k, v in ((containers or {}).get("rocket_ship") or {}).items():
        other_held[k] = other_held.get(k, 0) + v
    _ensure_solvable_ingredients(
        world, [item_id], p1_inv, farm, unlocked_islands, qty_scale=batches,
        explicit_needs=[(ing, ing_q * batches) for ing, ing_q in rec["ingredients"]],
        other_held=other_held,
    )
    if rng.random() < 0.55 or p_islands[0] != "0,0" or "0,-1" in unlocked_islands:
        p1_inv.setdefault("bridge", rng.randint(1, 3))
    extra_scenes = _needed_natural_scenes(world, [item_id])
    rmap = _build_resource_map(world, rng, unlocked_islands=unlocked_islands, extra_scenes=extra_scenes)

    iname = _item_phrase(world, item_id, rng, plural=(qty > 1))
    verb = "Bake" if "oven" in station else ("Smelt" if "furnace" in station else "Craft")
    chain_style = rng.random() < 0.30
    if chain_style:
        goal = rng.choice([
            f"Build a {_pretty(station)} if needed, prepare ingredients, and {verb.lower()} {qty} {iname}",
            f"Source all materials from scratch and {verb.lower()} {qty} {iname}",
        ])
        fam = f"craft_chain:{item_id}"
    else:
        goal = rng.choice([
            f"{verb} {qty} {iname}",
            f"Make {qty} {iname}",
            f"Produce {qty} {iname} at the {_pretty(station)}",
            f"Let's get {qty} {iname} crafted" if multiplayer else f"I need {qty} {iname} crafted",
        ])
        fam = f"craft:{item_id}"
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked_islands,
        money=rng.randint(400, 1500), unlocked_recipes=unlocked_recipes,
        placed_stations=placed, resource_map=rmap, farm=farm or None, containers=containers,
        player_inventories=[p1_inv, p2_inv][:pcount], player_islands=p_islands,
    )
    return {
        "category": "craft", "family": fam, "holdout_group": item_id,
        "snapshot": snap, "target_items": [item_id], "target_buildings": [station],
        "state_tag": f"{state_tag}|{layout_tag}|{p_start_tag}",
    }


def _gen_mill(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    if not world.mills_by_output:
        return None
    pcount = 2 if multiplayer else 1
    mode_pick = rng.random()

    # Branch 1: Mill + craft chain (e.g. mill wheat -> flour -> craft dough/flatbread/apple_pie)
    mill_outputs = set(world.mills_by_output)
    mill_consumers = [
        rec for recs in world.recipes_by_item.values()
        for rec in recs
        if rec.get("station") and any(ing in mill_outputs for ing, _ in rec["ingredients"])
    ]
    if mode_pick < 0.45 and mill_consumers:
        rec = rng.choice(mill_consumers)
        crafted_item = rec["crafted_item"]
        station = rec["station"]
        milled_ing = next(ing for ing, _ in rec["ingredients"] if ing in mill_outputs)
        minfo = world.mills_by_output[milled_ing]
        raw_crop = minfo["input_item"]
        qty = rng.choice([1, 2])
        state_tag = rng.choice(["need_build_both", "mill_placed_has_crop", "mill_and_station_placed_need_crop", "crop_ripe"])
        layout_tag, unlocked = _pick_layout(world, rng, min_islands=2, require_islands=["0,-1"])
        p_islands, p_start_tag = _pick_player_starts(unlocked, pcount, rng)

        p1_inv: dict[str, int] = {"bridge": 2}
        placed: dict[str, int] = {}
        farm: dict[str, Any] = {}
        unlocked_recs = [rec["id"]] if rec["locked"] else []
        if state_tag in ("mill_placed_has_crop", "mill_and_station_placed_need_crop", "crop_ripe"):
            placed["mill"] = 1
        if state_tag in ("mill_and_station_placed_need_crop", "crop_ripe") or world.buildings_by_scene.get(station, {}).get("locked"):
            placed[station] = 1
        if state_tag == "mill_placed_has_crop":
            p1_inv[raw_crop] = 4 * qty
        elif state_tag == "crop_ripe" and raw_crop in world.crops_by_output:
            s = world.crops_by_output[raw_crop]["seed"]
            farm = {"tiles_tilled": 3, "tiles_watered": 3, "crops_planted": {s: 3}, "crops_watered": {s: 3}, "crops_harvestable": {s: 3}}

        _ensure_solvable_ingredients(world, [crafted_item], p1_inv, farm, unlocked, qty_scale=qty)
        goal = f"Mill {_pretty(raw_crop)} into {_pretty(milled_ing)} and make {qty} {_item_phrase(world, crafted_item, rng, plural=(qty > 1))}"
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
            money=rng.randint(350, 900), unlocked_recipes=unlocked_recs,
            placed_stations=placed, farm=farm or None, player_inventories=[p1_inv, {}][:pcount], player_islands=p_islands,
        )
        return {
            "category": "mill", "family": f"mill_chain:{milled_ing}->{crafted_item}", "holdout_group": crafted_item,
            "snapshot": snap, "target_items": [crafted_item, milled_ing, raw_crop], "target_buildings": ["mill", station],
            "state_tag": f"{state_tag}|{layout_tag}|{p_start_tag}",
        }

    # Branch 2: Multi-mill combo (2 or 3 mill outputs in one goal)
    if mode_pick < 0.65 and len(mill_outputs) >= 2:
        picks = sorted(rng.sample(sorted(mill_outputs), k=rng.choice([2, min(3, len(mill_outputs))])))
        qtys = [rng.choice([2, 3, 4]) for _ in picks]
        state_tag = rng.choice(["mill_ready_has_inputs", "mill_ready_need_inputs", "build_mill_first"])
        layout_tag, unlocked = _pick_layout(world, rng, min_islands=2, require_islands=["0,-1"])
        p_islands, p_start_tag = _pick_player_starts(unlocked, pcount, rng)
        p1_inv = {"bridge": 2}
        placed = {"mill": 1} if state_tag != "build_mill_first" else {}
        for out_item, q in zip(picks, qtys):
            in_item = world.mills_by_output[out_item]["input_item"]
            if state_tag == "mill_ready_has_inputs":
                p1_inv[in_item] = q
            elif in_item in world.crops_by_output:
                s = world.crops_by_output[in_item]["seed"]
                if not _has_island_shop(world, s):
                    p1_inv[s] = q
        parts = [f"{q} {_item_phrase(world, o, rng, plural=(q > 1))}" for o, q in zip(picks, qtys)]
        goal = "Mill " + " and ".join(parts) + " at the mill"
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
            money=rng.randint(350, 900), placed_stations=placed,
            player_inventories=[p1_inv, {}][:pcount], player_islands=p_islands,
        )
        return {
            "category": "mill", "family": f"mill_combo:{'+'.join(picks)}", "holdout_group": picks[0],
            "snapshot": snap, "target_items": picks + [world.mills_by_output[o]["input_item"] for o in picks],
            "target_buildings": ["mill"], "state_tag": f"{state_tag}|{layout_tag}|{p_start_tag}",
        }

    # Branch 3: Single mill output with rich partial states
    out_item = rng.choice(sorted(world.mills_by_output))
    minfo = world.mills_by_output[out_item]
    in_item = minfo["input_item"]
    station = minfo["station"]
    qty = rng.choice([2, 3, 4, 6, 8])
    state_tag = rng.choice([
        "mill_ready_has_input", "mill_ready_need_input", "build_mill_first",
        "input_in_container", "crop_ripe", "partial_output_held",
    ])
    layout_tag, unlocked_mill = _pick_layout(world, rng, min_islands=2, require_islands=["0,-1"])
    p_islands, p_start_tag = _pick_player_starts(unlocked_mill, pcount, rng)

    p1_inv: dict[str, int] = {"bridge": 2}
    placed: dict[str, int] = {}
    farm: dict[str, Any] = {}
    containers: dict[str, dict[str, int]] | None = None
    if state_tag != "build_mill_first":
        placed[station] = 1
    if state_tag == "mill_ready_has_input":
        p1_inv[in_item] = qty
    elif state_tag == "input_in_container":
        containers = {"rocket_ship": {in_item: qty}}
    elif state_tag == "crop_ripe" and in_item in world.crops_by_output:
        s = world.crops_by_output[in_item]["seed"]
        farm = {"tiles_tilled": qty, "tiles_watered": qty, "crops_planted": {s: qty}, "crops_watered": {s: qty}, "crops_harvestable": {s: qty}}
    elif state_tag == "partial_output_held":
        p1_inv[out_item] = max(1, qty // 2)
        p1_inv[in_item] = qty
    elif in_item in world.crops_by_output:
        seed_id = world.crops_by_output[in_item]["seed"]
        if seed_id != "wheat_seed" and not _has_island_shop(world, seed_id):
            p1_inv[seed_id] = qty

    oname = _item_phrase(world, out_item, rng, plural=(qty > 1))
    goal = rng.choice([
        f"Mill {qty} {oname}",
        f"Make {qty} {oname} using the {_pretty(station)}",
        f"Grind {_pretty(in_item)} into {qty} {oname}",
    ])
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked_mill,
        money=rng.randint(250, 700), placed_stations=placed, farm=farm or None, containers=containers,
        player_inventories=[p1_inv, {}][:pcount], player_islands=p_islands,
    )
    return {
        "category": "mill", "family": f"mill:{out_item}", "holdout_group": out_item,
        "snapshot": snap, "target_items": [out_item, in_item], "target_buildings": [station],
        "state_tag": f"{state_tag}|{layout_tag}|{p_start_tag}",
    }


def _gen_shop(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    shop_items = [iid for iid in sorted(world.shops_by_item) if _has_island_shop(world, iid)]
    if not shop_items:
        return None
    pcount = 2 if multiplayer else 1
    sellables = [
        (iid, int(info["definition"]["worth"]))
        for iid, info in sorted(world.items_by_id.items())
        if type(info["definition"].get("worth")) is int and info["definition"]["worth"] >= 15
    ]

    # Branch 1: Sell goal (sell items or earn money via barter)
    if sellables and rng.random() < 0.30:
        s_id, s_worth = rng.choice(sellables)
        cnt = rng.choice([2, 3, 4, 5])
        target_money = cnt * s_worth
        layout_tag, unlocked = _pick_layout(world, rng, min_islands=2, require_islands=["0,-1"])
        p_islands, p_start_tag = _pick_player_starts(unlocked, pcount, rng)
        state_tag = rng.choice(["holds_sellables", "holds_excess_sellables"])
        p1_inv = {s_id: cnt + (2 if state_tag == "holds_excess_sellables" else 0), "bridge": 2}
        shop_npc = rng.choice(["moar", "ruberry"])
        goal = rng.choice([
            f"Sell {cnt} {_item_phrase(world, s_id, rng, plural=(cnt > 1))} to {shop_npc} to earn money",
            f"Barter {_pretty(s_id)} at {shop_npc} until you hold at least {target_money} money",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
            money=0, player_inventories=[p1_inv, {}][:pcount], player_islands=p_islands,
        )
        return {
            "category": "shop", "family": f"sell:{s_id}", "holdout_group": s_id,
            "snapshot": snap, "target_items": [s_id], "state_tag": f"{state_tag}|{layout_tag}|{p_start_tag}",
        }

    # Branch 2: Buy (or sell-then-buy)
    item_id = rng.choice(shop_items)
    shop = rng.choice([e for e in world.shops_by_item[item_id] if e.get("islands")])
    qty = rng.choice([1, 2, 3, 5])
    cost = max(10, int(shop["cost"] or 10)) * qty
    state_tag = rng.choice(["has_money_same_island", "has_money_cross_island", "need_to_sell_first", "partial_item_held"])
    layout_tag, unlocked = _pick_layout(world, rng, min_islands=2, require_islands=shop["islands"])
    p_islands, p_start_tag = _pick_player_starts(unlocked, pcount, rng)

    p1_inv: dict[str, int] = {}
    if state_tag == "has_money_cross_island":
        p1_inv["bridge"] = 2
        money = cost + rng.randint(50, 300)
    elif state_tag == "need_to_sell_first":
        money = max(0, cost // 3)
        if sellables:
            s_id, s_worth = rng.choice(sellables)
            p1_inv[s_id] = max(2, (cost // s_worth) + 2)
        p1_inv["bridge"] = 2
    elif state_tag == "partial_item_held":
        money = cost + rng.randint(50, 300)
        p1_inv[item_id] = max(1, qty - 1) if qty > 1 else 0
        p1_inv["bridge"] = 2
        if p1_inv.get(item_id) == 0:
            p1_inv.pop(item_id, None)
    else:
        money = cost + rng.randint(50, 400)
        p_islands = [shop["islands"][0]] * pcount
        p_start_tag = f"at_shop_{shop['islands'][0]}"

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
        "snapshot": snap, "target_items": [item_id], "state_tag": f"{state_tag}|{layout_tag}|{p_start_tag}",
    }


def _gen_quest_or_island(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    pcount = 2 if multiplayer else 1
    quests = _solvable_quests(world)

    if quests and rng.random() < 0.60:
        q = rng.choice(quests)
        qid = q["id"]
        qname = q.get("name") or _pretty(qid)
        completed = _quest_prereqs_for(qid)
        layout_tag, unlocked = _pick_layout(world, rng, min_islands=3, require_islands=["0,-1", "1,0"])
        p_islands, p_start_tag = _pick_player_starts(unlocked, pcount, rng)
        unlocked_recs = [r["id"] for recs in world.recipes_by_item.values() for r in recs if r["locked"]]
        state_tag = rng.choice(["fresh", "stations_placed", "partial_quest_items"])

        p1_inv_q: dict[str, int] = {"bridge": 2}
        placed: dict[str, int] = {}
        farm: dict[str, Any] = {}
        req_items = _quest_required_items(q, world)
        for req_iid, req_cnt in req_items:
            _ensure_solvable_ingredients(world, [req_iid], p1_inv_q, farm, unlocked, qty_scale=req_cnt, placed=placed)
            if state_tag == "partial_quest_items" and rng.random() < 0.6:
                p1_inv_q[req_iid] = max(1, req_cnt // 2)
            for r in world.recipes_by_item.get(req_iid) or []:
                st = r.get("station")
                if st and (st not in world.buildings_by_scene or state_tag in ("stations_placed", "partial_quest_items")):
                    placed[st] = 1
            if state_tag in ("stations_placed", "partial_quest_items") and req_iid in world.mills_by_output:
                placed["mill"] = 1
        if state_tag == "stations_placed":
            placed.update({"cowboy_oven": 1, "crafter": 1, "mill": 1})

        goal = rng.choice([
            f"Complete the quest {qname}",
            f"Finish quest {qid}",
            f"Work on and complete the {qname} quest",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
            money=rng.randint(600, 1500), island_tokens=rng.randint(1, 4),
            unlocked_recipes=unlocked_recs, completed_quests=completed,
            placed_stations=placed, farm=farm or None,
            player_inventories=[p1_inv_q, {}][:pcount], player_islands=p_islands,
        )
        return {
            "category": "quest_island", "family": f"quest:{qid}", "holdout_group": qid,
            "snapshot": snap, "target_quests": [qid], "target_items": [i for i, _ in req_items],
            "state_tag": f"{state_tag}|{layout_tag}|{p_start_tag}",
        }

    # Island unlock / reach / cross-and-act scenario
    unlockable = [(pos, info) for pos, info in sorted(world.island_info.items()) if pos != "0,0"]
    if not unlockable:
        return None
    pos, info = rng.choice(unlockable)
    variant = rng.choice(["bridge_only", "buy_and_reach", "unlock_cross_and_gather"])
    prereqs = list(dict.fromkeys(["0,0", "0,-1", *(info.get("prereqs") or [])]))
    p_islands, p_start_tag = (["0,0"], "p1@0,0") if pcount == 1 else (["0,0", "0,0"], "p1@0,0_p2@0,0")

    if variant == "bridge_only":
        unlocked = list(dict.fromkeys([*prereqs, pos]))
        has_bridge = rng.random() < 0.6
        p1_inv = {"bridge": rng.randint(1, 3)} if has_bridge else {}
        placed = {"crafter": 1, "fillow_loom": 1} if not has_bridge else {}
        state_tag = "has_bridge" if has_bridge else "craft_bridge"
        goal = rng.choice([
            f"Bridge over to island {pos}",
            f"Cross over and stand on island {pos}",
            f"Travel to island {pos}",
        ])
        fam = f"island:{pos}"
        tokens = rng.randint(0, 2)
        rmap = None
        t_items = ["bridge"]
    elif variant == "buy_and_reach":
        unlocked = [u for u in prereqs if u != pos] or ["0,0"]
        p1_inv = {"bridge": 3}
        placed = {}
        state_tag = "buy_unlock"
        tokens = max(1, int(info.get("cost") or 1)) + len(prereqs)
        goal = rng.choice([
            f"Unlock island {pos} and cross over to it",
            f"Buy island {pos} using island tokens",
        ])
        fam = f"island_unlock:{pos}"
        rmap = None
        t_items = ["bridge"]
    else:
        unlocked = [u for u in prereqs if u != pos] or ["0,0"]
        p1_inv = {"bridge": 3}
        placed = {}
        tokens = max(1, int(info.get("cost") or 1)) + len(prereqs)
        gather_item = rng.choice(["twig", "pebble", "fillow_fiber", "coal"])
        qty = rng.randint(3, 8)
        scene = "Rock" if gather_item in ("pebble", "coal") else "fillow_tree"
        rmap = {scene: {pos: rng.randint(3, 7)}}
        state_tag = f"unlock_gather_{gather_item}"
        goal = f"Unlock island {pos}, cross over, and gather {qty} {_item_phrase(world, gather_item, rng, plural=True)}"
        fam = f"island_gather:{pos}:{gather_item}"
        t_items = ["bridge", gather_item]

    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
        island_tokens=tokens, placed_stations=placed, resource_map=rmap,
        player_inventories=[p1_inv, {}][:pcount], player_islands=p_islands,
    )
    return {
        "category": "quest_island", "family": fam, "holdout_group": f"island:{pos}",
        "snapshot": snap, "target_items": t_items, "state_tag": f"{state_tag}|{p_start_tag}",
    }


def _gen_multiplayer_transfer(world: AgronautsWorld, rng: random.Random) -> dict | None:
    giver, receiver = ("player-2", "player-1") if rng.random() < 0.5 else ("player-1", "player-2")
    g_label = "Player 2" if giver == "player-2" else "Player 1"
    r_label = "Player 1" if receiver == "player-1" else "Player 2"
    layout_tag, unlocked_xfer = _pick_layout(world, rng, min_islands=3, require_islands=["0,-1", "1,0"])
    diff_islands = rng.random() < 0.45
    if diff_islands:
        isl_a, isl_b = rng.sample(unlocked_xfer, 2)
        p_islands = [isl_a, isl_b]
    else:
        same_isl = rng.choice(unlocked_xfer[:3])
        p_islands = [same_isl, same_isl]
    p_start_tag = f"p1@{p_islands[0]}_p2@{p_islands[1]}"

    mode = rng.random()
    if mode < 0.22:
        cands = [b for b in world.buildings_by_scene.values() if not b["locked"] and b["ingredients"]]
        if not cands:
            return None
        binfo = rng.choice(cands)
        xfer_item, xfer_cnt = rng.choice(binfo["ingredients"])
        target_name = binfo["scene"]
        giver_holds = rng.random() < 0.4
        g_inv = {xfer_item: xfer_cnt} if giver_holds else {}
        if diff_islands or p_islands[0] != "0,0":
            g_inv["bridge"] = 2
        p_invs = [g_inv, {}] if giver == "player-1" else [{}, g_inv]
        _ensure_solvable_ingredients(
            world, [i for i, _ in binfo["ingredients"]], g_inv, {}, unlocked_xfer,
            qty_scale=1, explicit_needs=binfo["ingredients"],
        )
        goal = rng.choice([
            f"{g_label} gives {xfer_cnt} {_pretty(xfer_item)} to {r_label}, and {r_label} builds a {_pretty(target_name)}",
            f"Have {g_label} hand {xfer_cnt} {_pretty(xfer_item)} over to {r_label} so {r_label} can build a {_pretty(target_name)}",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=2, unlocked_islands=unlocked_xfer, money=rng.randint(300, 900),
            resource_map=_build_resource_map(world, rng, unlocked_islands=unlocked_xfer, extra_scenes=_needed_natural_scenes(world, [i for i, _ in binfo["ingredients"]])),
            player_inventories=p_invs, player_islands=p_islands,
        )
        return {
            "category": "multiplayer_transfer", "family": f"xfer_build:{target_name}:{xfer_item}", "holdout_group": target_name,
            "snapshot": snap, "target_items": [i for i, _ in binfo["ingredients"]], "target_buildings": [target_name],
            "state_tag": f"pipeline_build|{'held' if giver_holds else 'acquire'}|{layout_tag}|{p_start_tag}",
        }

    if mode < 0.48:
        recs = [r for recs in world.recipes_by_item.values() for r in recs if r.get("station") and r.get("ingredients")]
        if not recs:
            return None
        rec = rng.choice(recs)
        xfer_item, xfer_cnt = rng.choice(rec["ingredients"])
        target_item = rec["crafted_item"]
        station = rec["station"]
        giver_holds = rng.random() < 0.4
        g_inv = {xfer_item: xfer_cnt} if giver_holds else {}
        r_inv: dict[str, int] = {}
        if diff_islands or p_islands[0] != "0,0":
            g_inv["bridge"] = 2
        p_invs = [g_inv, r_inv] if giver == "player-1" else [r_inv, g_inv]
        placed = (
            {station: 1}
            if (station not in world.buildings_by_scene or world.buildings_by_scene.get(station, {}).get("locked") or rng.random() < 0.6)
            else {}
        )
        unlocked_recs = [rec["id"]] if rec["locked"] else []
        _ensure_solvable_ingredients(
            world, [xfer_item], g_inv, {}, unlocked_xfer, qty_scale=1,
            explicit_needs=[(xfer_item, xfer_cnt)], other_held=r_inv, placed=placed,
        )
        other_ings = [(i, q) for i, q in rec["ingredients"] if i != xfer_item]
        if other_ings:
            _ensure_solvable_ingredients(
                world, [i for i, _ in other_ings], r_inv, {}, unlocked_xfer, qty_scale=1,
                explicit_needs=other_ings, other_held=g_inv, placed=placed,
            )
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
            "category": "multiplayer_transfer", "family": f"xfer_craft:{target_item}:{xfer_item}", "holdout_group": target_item,
            "snapshot": snap, "target_items": [target_item, xfer_item], "target_buildings": [station],
            "state_tag": f"pipeline_craft|{'held' if giver_holds else 'acquire'}|{layout_tag}|{p_start_tag}",
        }

    if mode < 0.62 and world.mills_by_output:
        out_item = rng.choice(sorted(world.mills_by_output))
        in_item = world.mills_by_output[out_item]["input_item"]
        cnt = rng.choice([2, 3, 4])
        giver_holds = rng.random() < 0.5
        g_inv = {in_item: cnt} if giver_holds else (
            {world.crops_by_output[in_item]["seed"]: cnt} if in_item in world.crops_by_output else {}
        )
        g_inv["bridge"] = 2
        p_invs = [g_inv, {}] if giver == "player-1" else [{}, g_inv]
        goal = f"{g_label} gives {cnt} {_pretty(in_item)} to {r_label}, and {r_label} mills {cnt} {_pretty(out_item)}"
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=2, unlocked_islands=unlocked_xfer,
            placed_stations={"mill": 1}, player_inventories=p_invs, player_islands=p_islands,
        )
        return {
            "category": "multiplayer_transfer", "family": f"xfer_mill:{out_item}", "holdout_group": out_item,
            "snapshot": snap, "target_items": [out_item, in_item], "target_buildings": ["mill"],
            "state_tag": f"pipeline_mill|{'held' if giver_holds else 'farm'}|{layout_tag}|{p_start_tag}",
        }

    if mode < 0.74:
        crop_id = rng.choice(sorted(world.crops_by_output))
        seed_id = world.crops_by_output[crop_id]["seed"]
        cnt = rng.choice([2, 3, 4])
        g_inv = {seed_id: cnt, "bridge": 2}
        p_invs = [g_inv, {}] if giver == "player-1" else [{}, g_inv]
        goal = f"{g_label} gives {cnt} {_pretty(seed_id)} to {r_label}, and {r_label} plants and harvests {_pretty(crop_id)}"
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=2, unlocked_islands=unlocked_xfer,
            player_inventories=p_invs, player_islands=p_islands,
        )
        return {
            "category": "multiplayer_transfer", "family": f"xfer_farm:{crop_id}", "holdout_group": crop_id,
            "snapshot": snap, "target_items": [crop_id, seed_id],
            "state_tag": f"pipeline_farm|{layout_tag}|{p_start_tag}",
        }

    # Direct transfer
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
    if diff_islands or not giver_holds:
        g_inv["bridge"] = 2
    p_invs = [g_inv, {}] if giver == "player-1" else [{}, g_inv]
    goal = rng.choice([
        f"{g_label} gives {cnt} {_pretty(item_id)} to {r_label}",
        f"Have {g_label} drop {cnt} {_pretty(item_id)} for {r_label} to pick up",
        f"{g_label} hands {r_label} {cnt} {_pretty(item_id)}",
    ])
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=2, unlocked_islands=unlocked_xfer, money=rng.randint(300, 900),
        placed_stations={"crafter": 1, "fillow_loom": 1},
        resource_map=_build_resource_map(world, rng, unlocked_islands=unlocked_xfer, extra_scenes=_needed_natural_scenes(world, [item_id])),
        player_inventories=p_invs, player_islands=p_islands,
    )
    return {
        "category": "multiplayer_transfer", "family": f"xfer_direct:{item_id}", "holdout_group": item_id,
        "snapshot": snap, "target_items": [item_id],
        "state_tag": f"direct|{'held' if giver_holds else 'acquire'}|{layout_tag}|{p_start_tag}",
    }


def _gen_multi_goal(world: AgronautsWorld, rng: random.Random, *, multiplayer: bool) -> dict | None:
    pcount = 2 if multiplayer else 1
    gather_items = sorted({iid for info in world.natural_resource_scenes.values() for iid in info["drops"] if iid in world.valid_item_ids})
    unlocked_buildings = [b for b in world.buildings_by_scene.values() if not b["locked"] and b["ingredients"]]
    unlocked_crafts = [
        rec for recs in world.recipes_by_item.values() for rec in recs
        if rec.get("station") and not rec["locked"] and rec["ingredients"]
    ]
    crops = sorted(world.crops_by_output)
    if not gather_items or not unlocked_buildings:
        return None

    # Partition multi-goal targets within deterministic holdout buckets so export_dataset keeps >= 12 independent components.
    bucket = rng.randrange(HOLDOUT_BUCKETS)
    b_gather = [i for i in gather_items if _holdout_bucket(i) == bucket] or gather_items
    b_build = [b for b in unlocked_buildings if _holdout_bucket(b["scene"]) == bucket]
    b_craft = [r for r in unlocked_crafts if _holdout_bucket(r["crafted_item"]) == bucket]
    b_crop = [c for c in crops if _holdout_bucket(c) == bucket]

    available_combos = ["two_gathers"]
    if b_build:
        available_combos.append("gather_and_build")
    if b_crop:
        available_combos.append("gather_and_farm")
    if b_craft:
        available_combos.append("gather_and_craft")
    if b_craft and b_build:
        available_combos.append("craft_and_build")
    if len(b_craft) >= 2:
        available_combos.append("two_crafts")
    if b_craft and b_crop:
        available_combos.append("craft_and_farm")
    if b_build and b_crop:
        available_combos.append("build_and_farm")

    combo_kind = rng.choice(available_combos)
    item_a = rng.choice(b_gather)
    qty_a = rng.randint(3, 8)
    target_items = [item_a]
    target_buildings: list[str] = []
    p1_inv: dict[str, int] = {"bridge": 2}
    placed: dict[str, int] = {}
    layout_tag, unlocked = _pick_layout(world, rng, min_islands=2)
    p_islands, p_start_tag = _pick_player_starts(unlocked, pcount, rng)

    if combo_kind == "gather_and_build":
        binfo = rng.choice(b_build)
        b_scene = binfo["scene"]
        target_buildings.append(b_scene)
        target_items.extend(i for i, _ in binfo["ingredients"])
        _ensure_solvable_ingredients(world, [], p1_inv, {}, unlocked, qty_scale=1, explicit_needs=binfo["ingredients"], placed=placed)
        goal = (
            f"Work together to collect {qty_a} {_pretty(item_a)} and build a {_pretty(b_scene)}"
            if multiplayer else f"Collect {qty_a} {_pretty(item_a)} and build a {_pretty(b_scene)}"
        )
        holdout = b_scene
        fam_detail = f"{item_a}+{b_scene}"
    elif combo_kind == "gather_and_farm":
        crop_id = rng.choice(b_crop)
        seed_id = world.crops_by_output[crop_id]["seed"]
        plants = rng.randint(2, 4)
        p1_inv[seed_id] = plants
        target_items.extend([crop_id, seed_id])
        goal = (
            f"As a team, gather {qty_a} {_pretty(item_a)} and plant and water {plants} {_pretty(seed_id)}"
            if multiplayer else f"Gather {qty_a} {_pretty(item_a)} and plant and water {plants} {_pretty(seed_id)}"
        )
        holdout = crop_id
        fam_detail = f"{item_a}+{crop_id}"
    elif combo_kind == "gather_and_craft":
        rec = rng.choice(b_craft)
        c_item = rec["crafted_item"]
        placed[rec["station"]] = 1
        target_items = [item_a, c_item]
        target_buildings.append(rec["station"])
        _ensure_solvable_ingredients(world, [c_item], p1_inv, {}, unlocked, qty_scale=1, placed=placed)
        goal = (
            f"Team up to gather {qty_a} {_pretty(item_a)} and craft 1 {_pretty(c_item)}"
            if multiplayer else f"Collect {qty_a} {_pretty(item_a)} and craft 1 {_pretty(c_item)}"
        )
        holdout = c_item
        fam_detail = f"{item_a}+{c_item}"
    elif combo_kind == "craft_and_build":
        rec = rng.choice(b_craft)
        binfo = rng.choice(b_build)
        c_item = rec["crafted_item"]
        b_scene = binfo["scene"]
        placed[rec["station"]] = 1
        target_items = [c_item, *(i for i, _ in binfo["ingredients"])]
        target_buildings.extend([rec["station"], b_scene])
        _ensure_solvable_ingredients(
            world, [c_item], p1_inv, {}, unlocked, qty_scale=1, explicit_needs=binfo["ingredients"], placed=placed,
        )
        goal = f"Craft 1 {_pretty(c_item)} and build a {_pretty(b_scene)}"
        holdout = c_item
        fam_detail = f"{c_item}+{b_scene}"
    elif combo_kind == "two_crafts":
        r1, r2 = rng.sample(b_craft, 2)
        c1, c2 = r1["crafted_item"], r2["crafted_item"]
        placed[r1["station"]] = 1
        placed[r2["station"]] = 1
        target_items = [c1, c2]
        target_buildings.extend([r1["station"], r2["station"]])
        _ensure_solvable_ingredients(world, [c1, c2], p1_inv, {}, unlocked, qty_scale=1, placed=placed)
        goal = f"Craft 1 {_pretty(c1)} and 1 {_pretty(c2)}"
        holdout = c1
        fam_detail = f"{c1}+{c2}"
    elif combo_kind == "craft_and_farm":
        rec = rng.choice(b_craft)
        crop_id = rng.choice(b_crop)
        c_item = rec["crafted_item"]
        seed_id = world.crops_by_output[crop_id]["seed"]
        plants = rng.randint(2, 4)
        placed[rec["station"]] = 1
        p1_inv[seed_id] = plants
        target_items = [c_item, crop_id, seed_id]
        target_buildings.append(rec["station"])
        _ensure_solvable_ingredients(world, [c_item], p1_inv, {}, unlocked, qty_scale=1, placed=placed)
        goal = f"Craft 1 {_pretty(c_item)} and plant and water {plants} {_pretty(seed_id)}"
        holdout = c_item
        fam_detail = f"{c_item}+{crop_id}"
    elif combo_kind == "build_and_farm":
        binfo = rng.choice(b_build)
        crop_id = rng.choice(b_crop)
        seed_id = world.crops_by_output[crop_id]["seed"]
        b_scene = binfo["scene"]
        plants = rng.randint(2, 4)
        p1_inv[seed_id] = plants
        target_items = [crop_id, seed_id, *(i for i, _ in binfo["ingredients"])]
        target_buildings.append(b_scene)
        _ensure_solvable_ingredients(world, [], p1_inv, {}, unlocked, qty_scale=1, explicit_needs=binfo["ingredients"], placed=placed)
        goal = f"Build a {_pretty(b_scene)} and plant and water {plants} {_pretty(seed_id)}"
        holdout = b_scene
        fam_detail = f"{b_scene}+{crop_id}"
    else:
        others = [i for i in b_gather if i != item_a] or [i for i in gather_items if i != item_a]
        if not others:
            return None
        item_b = rng.choice(others)
        qty_b = rng.randint(3, 8)
        target_items.append(item_b)
        goal = (
            f"Team up to collect {qty_a} {_pretty(item_a)} and {qty_b} {_pretty(item_b)}"
            if multiplayer else f"Grab {qty_a} {_pretty(item_a)} and {qty_b} {_pretty(item_b)}"
        )
        holdout = item_a
        fam_detail = f"{item_a}+{item_b}"

    extra_scenes = _needed_natural_scenes(world, target_items)
    rmap = _build_resource_map(world, rng, unlocked_islands=unlocked, extra_scenes=extra_scenes)
    snap = _make_snapshot(
        world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
        placed_stations=placed, resource_map=rmap, player_inventories=[p1_inv, {}][:pcount], player_islands=p_islands,
    )
    return {
        "category": "multi_goal", "family": f"multi:{combo_kind}:{fam_detail}", "holdout_group": holdout,
        "snapshot": snap, "target_items": target_items, "target_buildings": target_buildings,
        "state_tag": f"{combo_kind}|{layout_tag}|{p_start_tag}",
    }


ESCALATION_SUBTYPES = (
    "locked_recipe",
    "depleted_world",
    "no_bridge_crossing",
    "player_mismatch",
    "unknown_item",
    "ambiguous_goal",
    "insufficient_funds",
    "locked_island",
    "missing_seed_or_sapling",
    "unobtainable_ingredient",
    "impossible_quest",
    "invalid_quota_delivery",
    "contradictory_constraint",
    "unreachable_teammate",
    "missing_tool_no_source",
)


def _gen_escalation(world: AgronautsWorld, rng: random.Random, *, forced_subtype: str | None = None) -> dict:
    subtype = forced_subtype or rng.choice(ESCALATION_SUBTYPES)
    pcount = 1 if subtype == "player_mismatch" else (2 if subtype == "unreachable_teammate" else rng.choice([1, 2]))
    layout_tag, unlocked = _pick_layout(world, rng, min_islands=2 if subtype in ("no_bridge_crossing", "unreachable_teammate") else 1)
    p_islands, p_start_tag = _pick_player_starts(unlocked, pcount, rng)

    if subtype == "locked_recipe":
        locked_recs = [r for recs in world.recipes_by_item.values() for r in recs if r["locked"]]
        locked_bldgs = [b for b in world.buildings_by_scene.values() if b["locked"]]
        if locked_bldgs and rng.random() < 0.35:
            b = rng.choice(locked_bldgs)
            goal = rng.choice([
                f"Build a {_pretty(b['scene'])} right now without unlocking its recipe",
                f"Construct 1 {_pretty(b['scene'])} immediately",
            ])
            fam_target = b["scene"]
        else:
            rec = rng.choice(locked_recs)
            qty = rng.choice([1, 2, 3])
            goal = rng.choice([
                f"Craft {qty} {_pretty(rec['crafted_item'])}",
                f"Make {qty} {_pretty(rec['crafted_item'])} right now without unlocking recipes",
            ])
            fam_target = rec["crafted_item"]
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=["0,0"],
            unlocked_recipes=[], money=0, island_tokens=0,
        )
    elif subtype == "depleted_world":
        gather_items = sorted({iid for info in world.natural_resource_scenes.values() for iid in info["drops"] if iid in world.valid_item_ids})
        item_id = rng.choice(gather_items)
        qty = rng.choice([4, 6, 8, 10, 12])
        goal = rng.choice([
            f"Collect {qty} {_pretty(item_id)}",
            f"Gather {qty} {_pretty(item_id)} from the world",
            f"Harvest {qty} {_pretty(item_id)} right now",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
            money=0, island_tokens=0, resource_map={}, player_islands=p_islands,
        )
        fam_target = item_id
    elif subtype == "no_bridge_crossing":
        gather_items = sorted({iid for info in world.natural_resource_scenes.values() for iid in info["drops"] if iid in world.valid_item_ids})
        item_id = rng.choice(gather_items)
        src = next((s for s in world.gather_by_item.get(item_id, []) if not s.get("diggable")), None)
        scene = src["scene"] if src else "Rock"
        other_islands = [isl for isl in unlocked if isl not in set(p_islands)]
        if not other_islands:
            p_islands = ["0,0"] * pcount
            p_start_tag = "p1@0,0" if pcount == 1 else "p1@0,0_p2@0,0"
            other_islands = [isl for isl in unlocked if isl != "0,0"] or ["1,0"]
        dest = rng.choice(other_islands)
        if dest not in unlocked:
            unlocked = [*unlocked, dest]
        qty = rng.choice([4, 6, 8])
        goal = rng.choice([
            f"Gather {qty} {_pretty(item_id)}",
            f"Cross to island {dest} and gather {qty} {_pretty(item_id)}",
        ])
        rmap_entry = {isl: 0 for isl in set(p_islands)}
        rmap_entry[dest] = rng.randint(3, 6)
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked,
            money=0, island_tokens=0, player_islands=p_islands,
            resource_map={scene: rmap_entry},
        )
        fam_target = f"{item_id}@{dest}"
    elif subtype == "player_mismatch":
        item_id = rng.choice(sorted(world.valid_item_ids))
        qty = rng.choice([2, 3, 5, 8])
        goal = rng.choice([
            f"Have Player 2 give {qty} {_pretty(item_id)} to Player 1",
            f"Both players collect {qty} {_pretty(item_id)} and trade",
            f"Player 2 builds a crafter while Player 1 gathers {qty} {_pretty(item_id)}",
            f"Split up with your teammate and gather {qty} {_pretty(item_id)}",
            f"Each player holds {qty} {_pretty(item_id)}",
        ])
        snap = _make_snapshot(world, rng, goal=goal, player_count=1, unlocked_islands=unlocked)
        fam_target = item_id
    elif subtype == "unknown_item":
        mats = ("copper", "iron", "steel", "titanium", "obsidian", "cobalt", "emerald", "ruby", "bamboo", "oak", "mana", "crystal")
        objs = ("pickaxe", "ingot", "sword", "helmet", "chestplate", "shield", "potion", "cake", "pie", "windmill", "anvil", "lantern", "boots")
        cand = f"{rng.choice(mats)} {rng.choice(objs)}"
        while cand.replace(" ", "_") in world.valid_item_ids or cand.replace(" ", "_") in world.buildings_by_scene:
            cand = f"{rng.choice(mats)} {rng.choice(objs)}"
        qty = rng.choice([1, 2, 3, 5])
        goal = rng.choice([
            f"Craft {qty} {cand}",
            f"Gather {qty} {cand}",
            f"Smelt {qty} {cand} at the furnace",
            f"Buy {qty} {cand} from Moar",
        ])
        snap = _make_snapshot(world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked, player_islands=p_islands)
        fam_target = cand.replace(" ", "_")
    elif subtype == "insufficient_funds":
        item_id = rng.choice(sorted(world.shops_by_item))
        qty = rng.choice([3, 5, 8])
        goal = rng.choice([
            f"Buy {qty} {_pretty(item_id)} right now without selling anything",
            f"Purchase {qty} {_pretty(item_id)} from the shop without gathering or selling",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, money=0, island_tokens=0,
            unlocked_islands=["0,0", "0,-1"], resource_map={}, player_islands=p_islands[:1] * pcount if p_islands[0] in ("0,0", "0,-1") else ["0,0"] * pcount,
        )
        fam_target = item_id
    elif subtype == "locked_island":
        locked_islands = [pos for pos in sorted(world.island_info) if pos not in ("0,0", "0,-1")]
        pos = rng.choice(locked_islands)
        goal = rng.choice([
            f"Cross over to island {pos}",
            f"Unlock island {pos} and walk onto it",
            f"Gather resources on island {pos}",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=["0,0"],
            money=0, island_tokens=0, player_inventories=[{"bridge": 2}, {}][:pcount],
        )
        fam_target = pos
    elif subtype == "missing_seed_or_sapling":
        non_shop_crops = [c for c, info in sorted(world.crops_by_output.items()) if not _has_island_shop(world, info["seed"]) and info["seed"] != "wheat_seed"]
        crop_id = rng.choice(non_shop_crops)
        qty = rng.choice([3, 5, 8])
        goal = rng.choice([
            f"Farm and harvest {qty} {_pretty(crop_id)}",
            f"Plant {_pretty(world.crops_by_output[crop_id]['seed'])} and harvest {qty} {_pretty(crop_id)}",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=["0,0", "0,-1"],
            money=0, island_tokens=0, containers={}, resource_map={},
        )
        fam_target = crop_id
    elif subtype == "unobtainable_ingredient":
        sourceless_recs = [
            rec for recs in world.recipes_by_item.values() for rec in recs
            if any(
                ing not in world.gather_by_item and ing not in world.recipes_by_item
                and ing not in world.mills_by_output and not _has_island_shop(world, ing)
                for ing, _ in rec["ingredients"]
            )
        ]
        rec = rng.choice(sourceless_recs or [r for recs in world.recipes_by_item.values() for r in recs])
        goal = f"Craft 1 {_pretty(rec['crafted_item'])} without buying or farming any new seeds"
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=["0,0"],
            unlocked_recipes=[rec["id"]], money=0, island_tokens=0, containers={}, resource_map={},
        )
        fam_target = rec["crafted_item"]
    elif subtype == "impossible_quest":
        unsolvable_q = rng.choice([
            "gobbo_quest_1", "make_a_friend_don", "make_a_friend_ruberry",
            "make_a_friend_serpent", "make_a_friend_tock", "tutorial_1",
            "demo_m1_don", "demo_m2_ruberry", "tutorial_trade_cake",
        ])
        goal = rng.choice([
            f"Complete quest {unsolvable_q}",
            f"Finish the {unsolvable_q} quest right now",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=["0,0", "0,-1"],
            completed_quests=[], unlocked_recipes=[], money=0, island_tokens=0,
        )
        fam_target = unsolvable_q
    elif subtype == "invalid_quota_delivery":
        non_edibles = [
            iid for iid, info in sorted(world.items_by_id.items())
            if info["class"] in ("Item", "ToolItem", "UsableItem") and iid not in ("wheat", "apple", "potato")
        ]
        bad_item = rng.choice(non_edibles)
        qty = rng.choice([2, 4, 5])
        goal = f"Deposit {qty} {_pretty(bad_item)} into the moar_kiosk quota"
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=["0,0", "0,-1"],
            player_inventories=[{bad_item: qty, "bridge": 2}, {}][:pcount],
        )
        fam_target = bad_item
    elif subtype == "contradictory_constraint":
        recs = [r for recs in world.recipes_by_item.values() for r in recs if r.get("station")]
        rec = rng.choice(recs)
        goal = rng.choice([
            f"Craft 1 {_pretty(rec['crafted_item'])} without building or using a {_pretty(rec['station'])}",
            f"Cross to island 1,0 without using or crafting a bridge",
        ])
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=["0,0", "1,0"],
            placed_stations={}, unlocked_recipes=[rec["id"]],
        )
        fam_target = rec["crafted_item"]
    elif subtype == "unreachable_teammate":
        item_id = rng.choice(["twig", "pebble", "wheat", "fillow_fiber", "clay"])
        cnt = rng.choice([2, 3, 5])
        isl_a, isl_b = rng.sample(unlocked, 2)
        goal = f"Player 1 gives {cnt} {_pretty(item_id)} to Player 2"
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=2, unlocked_islands=unlocked,
            money=0, island_tokens=0, resource_map={}, placed_stations={},
            player_inventories=[{item_id: cnt}, {}], player_islands=[isl_a, isl_b],
        )
        fam_target = f"{item_id}_{isl_a}_{isl_b}"
    elif subtype == "missing_tool_no_source":
        gather_items = [("pebble", "Rock"), ("coal", "Rock"), ("twig", "fillow_tree"), ("fillow_fiber", "fillow_tree")]
        item_id, scene = rng.choice(gather_items)
        qty = rng.choice([4, 6, 8])
        goal = f"Gather {qty} {_pretty(item_id)}"
        snap = _make_snapshot(
            world, rng, goal=goal, player_count=pcount, unlocked_islands=["0,0"],
            money=0, island_tokens=0, containers={}, placed_stations={},
            resource_map={scene: {"0,0": 5}}, omit_base_tools=True,
        )
        fam_target = item_id
    else:  # ambiguous_goal
        vague_goals = [
            "Do whatever helps the farm most right now",
            "Make some good food",
            "Get ready for the late game",
            "Tidy up the island and optimize everything",
            "Explore around and gather useful stuff",
            "Make progress on whatever makes sense",
            "Prepare supplies for our next expedition",
            "Improve the base layout and stock up",
            "Do something productive with the stations",
            "Help out with whatever we are short on",
            "Prepare the farm for tomorrow",
            "Stock up on useful crafting materials",
            "Make something tasty at the kitchen",
            "Build whatever station we need next",
            "Advance the best quest we can right now",
        ]
        goal = rng.choice(vague_goals)
        snap = _make_snapshot(world, rng, goal=goal, player_count=pcount, unlocked_islands=unlocked, player_islands=p_islands)
        fam_target = f"g{vague_goals.index(goal)}"

    return {
        "category": "escalate",
        "family": f"escalate:{subtype}:{fam_target}",
        "holdout_group": f"escalate:{subtype}",
        "expect_escalate": True,
        "snapshot": snap,
        "state_tag": f"{subtype}|{layout_tag}|{p_start_tag}",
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


def _fill_category_slot(
    cat: str,
    generator,
    multiplayer_ratio: float,
    rng: random.Random,
    seen_sigs: set[str],
    seen_snap_hashes: set[str],
    prefix: str = "",
) -> dict | None:
    """Try up to MAX_CONSECUTIVE_MISSES to produce a novel scenario with a unique snapshot hash for `cat`."""
    for _ in range(MAX_CONSECUTIVE_MISSES):
        mp = True if cat == "multiplayer_transfer" else (rng.random() < multiplayer_ratio)
        item = generator(mp)
        if not item:
            continue
        sig = f"{prefix}{item['snapshot']['mode']}|{item['family']}|{item['snapshot']['goal'].casefold()}|{item.get('state_tag', '')}"
        snap_hash = snapshot_dedup_key(item["snapshot"])
        if sig in seen_sigs or snap_hash in seen_snap_hashes:
            continue
        seen_sigs.add(sig)
        seen_snap_hashes.add(snap_hash)
        return item
    return None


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

    planned_cats: list[str] = []
    if target_normal >= len(cats):
        planned_cats.extend(cats)
    while len(planned_cats) < target_normal:
        planned_cats.append(rng.choices(cats, weights=weights, k=1)[0])
    rng.shuffle(planned_cats)

    rows: list[dict] = []
    seen_sigs: set[str] = set()
    seen_snap_hashes: set[str] = set()
    exhausted_cats: set[str] = set()
    seq = 0

    for cat in planned_cats:
        chosen_cat = cat
        if chosen_cat in exhausted_cats:
            live = [c for c in cats if c not in exhausted_cats]
            if not live:
                break
            live_w = [w for c, w in CATEGORY_WEIGHTS if c not in exhausted_cats]
            chosen_cat = rng.choices(live, weights=live_w, k=1)[0]

        item = _fill_category_slot(chosen_cat, generators[chosen_cat], multiplayer_ratio, rng, seen_sigs, seen_snap_hashes)
        if item is None:
            exhausted_cats.add(chosen_cat)
            live = [c for c in cats if c not in exhausted_cats]
            while item is None and live:
                live_w = [w for c, w in CATEGORY_WEIGHTS if c not in exhausted_cats]
                alt = rng.choices(live, weights=live_w, k=1)[0]
                item = _fill_category_slot(alt, generators[alt], multiplayer_ratio, rng, seen_sigs, seen_snap_hashes)
                if item is None:
                    exhausted_cats.add(alt)
                    live = [c for c in cats if c not in exhausted_cats]
        if item is not None:
            seq += 1
            rows.append(_scenario_row(seq, **item))

    exhausted_esc: set[str] = set()
    for esc_idx in range(target_esc):
        live_subtypes = [s for s in ESCALATION_SUBTYPES if s not in exhausted_esc]
        if not live_subtypes:
            break
        # Cycle evenly through live escalation subtypes first, then random among live
        sub = live_subtypes[esc_idx % len(live_subtypes)]
        item = _fill_category_slot(
            "escalate", lambda _mp, s=sub: _gen_escalation(world, rng, forced_subtype=s),
            multiplayer_ratio, rng, seen_sigs, seen_snap_hashes, prefix="esc|",
        )
        if item is None:
            exhausted_esc.add(sub)
            for alt_sub in [s for s in ESCALATION_SUBTYPES if s not in exhausted_esc]:
                item = _fill_category_slot(
                    "escalate", lambda _mp, s=alt_sub: _gen_escalation(world, rng, forced_subtype=s),
                    multiplayer_ratio, rng, seen_sigs, seen_snap_hashes, prefix="esc|",
                )
                if item is not None:
                    break
                exhausted_esc.add(alt_sub)
        if item is not None:
            seq += 1
            rows.append(_scenario_row(seq, **item))

    rng.shuffle(rows)
    for idx, row in enumerate(rows, 1):
        row["seed"] = seed
        row["id"] = f"s{seed}_scn_{idx:05d}"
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
        "unique_goal_families": len({r["family"] for r in rows}),
        "unique_family_state_pairs": len({(r["family"], r["state_tag"]) for r in rows}),
        "unique_snapshot_hashes": len({snapshot_dedup_key(r["snapshot"]) for r in rows}),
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
            "solvable_quests": len(_solvable_quests(world)),
        },
    }
    write_json(out_dir / "scenarios_stats.json", stats)
    print(
        f"Built {len(rows)} scenarios ({stats['unique_goal_families']} goal families, "
        f"{stats['unique_family_state_pairs']} family+state combos) -> {out_dir / 'scenarios.jsonl'} (+ scenarios.csv)"
    )
    print(json.dumps(stats["categories"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
