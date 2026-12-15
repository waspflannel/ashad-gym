"""Extract compact, exact Agronauts ground-truth facts for a scenario.

Used by both `fill_plans.py` (teacher) and `judge_plans.py` (semantic validator) so every
LLM call sees the real recipes, ingredients, stations, drops, crops, saplings, shops,
buildings, quests, islands, tools, and fact_catalog definitions for the scenario at hand.
"""
from __future__ import annotations

import re
from typing import Any

from .agronauts_catalog import AgronautsWorld

ALWAYS_INCLUDE_ITEMS = ("bridge", "twig", "pebble", "fillow_fiber", "wood_branch", "stone", "wheat", "wheat_seed")
ALWAYS_INCLUDE_STATIONS = ("crafter", "fillow_loom", "mill")

FACT_CATALOG_PRIORITY = (
    "item_count",
    "object_count",
    "object_in_range",
    "player_on_island",
    "island_unlocked",
    "recipe_unlocked",
    "quest_completed",
    "quest_requirement_progress",
    "money",
    "island_tokens",
    "tiles_tilled",
    "tiles_watered",
    "tiles_dry",
    "tiles_unplanted",
    "crops_planted",
    "crops_watered",
    "crops_harvestable",
    "delivered_to",
    "items_received_from",
    "items_on_ground",
    "ui_visible",
    "ui_number",
    "difficulty",
    "player_class",
    "onboarding_step",
    "kiosk_unlocked",
    "quota_complete",
    "quota_required",
    "quota_submitted",
    "quota_phase",
    "quota_ultimatum",
    "ship_available",
    "demo_phase",
    "demo_handler",
    "vote_cast",
    "npc_reputation",
    "island_ransom",
    "ransom_total_owed",
    "world_hp",
    "world_lost",
    "perk_unlocked",
    "skill_points",
    "building_unlocked",
    "player_energy",
    "salesman_island",
)


def _match_catalog_mentions(goal_text: str, world: AgronautsWorld) -> tuple[set[str], set[str], set[str]]:
    """Find catalog items, buildings, and quests mentioned by id or display name in `goal_text`."""
    low = (goal_text or "").casefold()
    norm = re.sub(r"[^a-z0-9]+", " ", low)
    items: set[str] = set()
    buildings: set[str] = set()
    quests: set[str] = set()

    for iid, info in world.items_by_id.items():
        aliases = {iid.casefold(), iid.replace("_", " ").casefold()}
        if info.get("name"):
            aliases.add(str(info["name"]).casefold())
        for alias in aliases:
            if len(alias) >= 3 and re.search(rf"\b{re.escape(alias)}s?\b", norm):
                items.add(iid)
                break

    for scene, binfo in world.buildings_by_scene.items():
        aliases = {scene.casefold(), scene.replace("_", " ").casefold()}
        if binfo.get("display_name"):
            aliases.add(str(binfo["display_name"]).casefold())
        for alias in aliases:
            if len(alias) >= 3 and re.search(rf"\b{re.escape(alias)}s?\b", norm):
                buildings.add(scene)
                break

    for g in world.catalog.get("goals") or []:
        if g.get("kind") != "quest":
            continue
        qid = str(g.get("id") or "")
        qname = str(g.get("name") or "").casefold()
        if (qid and qid.casefold() in low) or (qname and len(qname) >= 4 and qname in low):
            quests.add(qid)

    return items, buildings, quests


def build_scenario_catalog_context(
    snapshot: dict,
    world: AgronautsWorld,
    *,
    target_items: list[str] | None = None,
    target_buildings: list[str] | None = None,
    target_quests: list[str] | None = None,
) -> dict[str, Any]:
    """Build a compact, exact ground-truth Agronauts fact packet for one scenario."""
    mentioned_items, mentioned_buildings, mentioned_quests = _match_catalog_mentions(snapshot.get("goal") or "", world)

    seed_items: set[str] = set(target_items or ()) | mentioned_items | set(ALWAYS_INCLUDE_ITEMS)
    seed_buildings: set[str] = set(target_buildings or ()) | mentioned_buildings | set(ALWAYS_INCLUDE_STATIONS)
    seed_quests: set[str] = set(target_quests or ()) | mentioned_quests

    # Include items currently held by players, planted on farm, or stored in containers
    for p in snapshot.get("players") or []:
        seed_items |= set((p.get("inventory") or {}).keys())
        seed_items |= set(p.get("hotbar") or ())
    wstate = snapshot.get("world") or {}
    seed_buildings |= set((wstate.get("placed_stations") or {}).keys())
    farm = wstate.get("farm") or {}
    for fkey in ("crops_planted", "crops_watered", "crops_harvestable"):
        seed_items |= set((farm.get(fkey) or {}).keys())
    for c_items in (wstate.get("containers") or {}).values():
        if isinstance(c_items, dict):
            seed_items |= set(c_items.keys())

    # Include drops from any natural resource scene currently present in resource_map
    for sc in (snapshot.get("resource_map") or {}).keys():
        if sc in world.natural_resource_scenes:
            seed_items |= set((world.natural_resource_scenes[sc].get("drops") or {}).keys())

    # Walk transitive dependencies (recipes, mills, crops, saplings, buildings, quests)
    visited_items: set[str] = set()
    visited_buildings: set[str] = set()
    queue_items = list(seed_items)
    queue_buildings = list(seed_buildings)

    quest_by_id = {g["id"]: g for g in (world.catalog.get("goals") or []) if g.get("kind") == "quest"}
    for qid in list(seed_quests):
        q = quest_by_id.get(qid)
        if not q:
            continue
        for req in q.get("requirements") or []:
            for m in re.finditer(r'&"(\w+)":\s*(\d+)', str(req.get("required_items") or "")):
                queue_items.append(m.group(1))
            if (req.get("script_source") or "").endswith("deliver_wheat_requirement.gd"):
                queue_items.append("wheat")
            if req.get("required_plant"):
                desc_low = str(req.get("description") or "").casefold()
                for crop_id in world.crops_by_output:
                    if crop_id.replace("_", " ") in desc_low or crop_id in desc_low:
                        queue_items.append(crop_id)

    while queue_items or queue_buildings:
        while queue_buildings:
            b = queue_buildings.pop()
            if b in visited_buildings:
                continue
            visited_buildings.add(b)
            binfo = world.buildings_by_scene.get(b)
            if binfo:
                for ing_id, _ in binfo["ingredients"]:
                    if ing_id not in visited_items:
                        queue_items.append(ing_id)

        while queue_items:
            iid = queue_items.pop()
            if not iid or iid in visited_items:
                continue
            visited_items.add(iid)
            # Recipes producing this item
            for rec in world.recipes_by_item.get(iid) or []:
                if rec.get("station") and rec["station"] not in visited_buildings:
                    queue_buildings.append(rec["station"])
                for ing_id, _ in rec["ingredients"]:
                    if ing_id not in visited_items:
                        queue_items.append(ing_id)
            # Mill producing this item
            if iid in world.mills_by_output:
                minfo = world.mills_by_output[iid]
                if minfo["input_item"] not in visited_items:
                    queue_items.append(minfo["input_item"])
                if minfo["station"] not in visited_buildings:
                    queue_buildings.append(minfo["station"])
            # Crop / seed relationship (both directions)
            if iid in world.crops_by_output:
                seed_id = world.crops_by_output[iid]["seed"]
                if seed_id not in visited_items:
                    queue_items.append(seed_id)
            if iid in world.crops_by_seed:
                crop_id = world.crops_by_seed[iid]["crop"]
                if crop_id not in visited_items:
                    queue_items.append(crop_id)
            # Sapling / fruit relationship
            if iid in world.saplings_by_fruit:
                sap_id = world.saplings_by_fruit[iid]["sapling"]
                if sap_id not in visited_items:
                    queue_items.append(sap_id)
            for fruit, sinfo in world.saplings_by_fruit.items():
                if sinfo["sapling"] == iid and fruit not in visited_items:
                    queue_items.append(fruit)

    relevant_items = sorted(i for i in visited_items if i in world.valid_item_ids)
    relevant_buildings = sorted(b for b in visited_buildings if b in world.buildings_by_scene)

    recipes_out = []
    for iid in relevant_items:
        for rec in world.recipes_by_item.get(iid) or []:
            recipes_out.append({
                "recipe_id": rec["id"],
                "output_item": rec["crafted_item"],
                "output_count": rec["crafted_count"],
                "station": rec["station"],
                "locked_by_default": rec["locked"],
                "ingredients": [{"item_id": k, "qty": q} for k, q in rec["ingredients"]],
            })

    mills_out = [
        {
            "input_item": m["input_item"],
            "output_item": m["output_item"],
            "output_count": m["output_count"],
            "station": m["station"],
        }
        for iid, m in sorted(world.mills_by_output.items())
        if iid in visited_items or m["input_item"] in visited_items
    ]

    buildings_out = [
        {
            "scene": b,
            "display_name": world.buildings_by_scene[b]["display_name"],
            "recipe_id": world.buildings_by_scene[b]["recipe_id"],
            "locked_by_default": world.buildings_by_scene[b]["locked"],
            "ingredients": [{"item_id": k, "qty": q} for k, q in world.buildings_by_scene[b]["ingredients"]],
        }
        for b in relevant_buildings
    ]

    crops_out = [
        {
            "seed": c["seed"],
            "crop": c["crop"],
            "average_drop": c["average_drop"],
            "is_sapling": False,
        }
        for iid, c in sorted(world.crops_by_output.items())
        if iid in visited_items or c["seed"] in visited_items
    ]

    saplings_out = [
        {
            "sapling": s["sapling"],
            "fruit": s["fruit"],
            "average_drop": s["average_drop"],
            "is_sapling": True,
        }
        for fruit, s in sorted(world.saplings_by_fruit.items())
        if fruit in visited_items or s["sapling"] in visited_items
    ]

    gather_out = {}
    for iid in relevant_items:
        srcs = world.gather_by_item.get(iid) or []
        if srcs:
            gather_out[iid] = [
                {
                    "scene": s["scene"],
                    "tool": s.get("tool_required") or "",
                    "qty": s["qty"],
                    "percent": s.get("percent", 100),
                    "diggable": bool(s.get("diggable")),
                    "biome": s.get("biome", ""),
                }
                for s in srcs
            ]

    shops_out = {}
    for iid in relevant_items:
        entries = world.shops_by_item.get(iid) or []
        if entries:
            shops_out[iid] = entries

    sell_worth = {}
    for iid in relevant_items:
        worth = (world.items_by_id.get(iid) or {}).get("definition", {}).get("worth")
        if type(worth) is int and worth > 0:
            sell_worth[iid] = worth

    quest_hosts: dict[str, list[str]] = {}
    for c in world.claims:
        if c.get("type") == "hosts" and str(c.get("object") or "").startswith("quest:"):
            qid = c["object"].removeprefix("quest:")
            quest_hosts.setdefault(qid, [])
            if c["subject"] not in quest_hosts[qid]:
                quest_hosts[qid].append(c["subject"])

    quests_out = []
    for qid in sorted(seed_quests):
        q = quest_by_id.get(qid)
        if q:
            quests_out.append({
                "id": q["id"],
                "name": q.get("name"),
                "description": q.get("description"),
                "prerequisites": q.get("prerequisites") or [],
                "requirements": q.get("requirements") or [],
                "givers": sorted(quest_hosts.get(qid) or [gv["npc"] for gv in q.get("givers") or [] if gv.get("npc")]),
            })

    # Include Brain gate nodes and their saved checks
    gates_out = {
        gate: world.gate_checks[gate]
        for gate in sorted(world.valid_gate_ids)
        if gate in world.gate_checks
    }

    gate_facts = [
        str(chk["fact"])
        for chk in gates_out.values()
        if isinstance(chk, dict) and chk.get("fact") in world.fact_definitions and chk["fact"] not in FACT_CATALOG_PRIORITY
    ]
    fact_names = list(dict.fromkeys([*FACT_CATALOG_PRIORITY, *sorted(gate_facts)]))
    facts_out = {
        fname: {
            "args": list(world.fact_definitions[fname].get("args") or []),
            "type": world.fact_definitions[fname].get("type", "int"),
        }
        for fname in fact_names
        if fname in world.fact_definitions
    }

    diff_id = str(wstate.get("difficulty") or "easy")
    active_diff = world.difficulties_by_id.get(diff_id) or {}
    active_classes = {
        str(p.get("player_class") or "merchant"): world.player_classes_by_id.get(str(p.get("player_class") or "merchant")) or {}
        for p in (snapshot.get("players") or [])
    }
    edible_macros = {}
    for iid in sorted(set(relevant_items) | {"baked_potato", "flatbread", "mashed_potato", "aubergine_lasagna", "bass", "carp", "pike", "salmon", "catfish", "tilapia", "berry"}):
        info = world.items_by_id.get(iid) or {}
        if info.get("class") == "EdibleItem":
            d = info.get("definition") or {}
            edible_macros[iid] = {
                "calories": int(d.get("satiety_value") or 0),
                "protein": int(d.get("protien_value") or 0),
                "carbs": int(d.get("carb_value") or 0),
                "fats": int(d.get("fat_value") or 0),
            }

    perks_out: dict[str, dict[str, Any]] = {}
    meadow_fish_out: list[dict[str, Any]] = []
    for c in world.claims:
        subj = str(c.get("subject") or "")
        ctype = c.get("type")
        if subj.startswith("unlock_perk:"):
            pid = subj.split(":", 1)[1]
            p = perks_out.setdefault(pid, {"costs": {}, "prerequisites": [], "note": ""})
            if ctype == "produces" and c.get("note"):
                p["note"] = str(c["note"])
            elif ctype == "needs":
                obj = str(c.get("object") or "")
                if obj.startswith("pool:skill_"):
                    p["costs"][obj.split("skill_", 1)[1]] = int(c.get("qty") or 0)
                elif obj.startswith("perk:"):
                    prereq = obj.split(":", 1)[1]
                    if prereq not in p["prerequisites"]:
                        p["prerequisites"].append(prereq)
        elif ctype == "produces" and subj.startswith("fish:meadow:"):
            obj = str(c.get("object") or "").removeprefix("item:")
            if obj:
                meadow_fish_out.append({"item_id": obj, "tier": subj.split(":")[2], "note": str(c.get("note") or "")})

    return {
        "valid_items_in_scope": relevant_items,
        "recipes": recipes_out,
        "mills": mills_out,
        "buildings": buildings_out,
        "crops": crops_out,
        "saplings": saplings_out,
        "gather_sources": gather_out,
        "meadow_fish": meadow_fish_out,
        "spawner_items_by_island": {k: sorted(v) for k, v in sorted(world.spawner_items_by_island.items())},
        "shops": shops_out,
        "sell_worth": sell_worth,
        "edible_macros": edible_macros,
        "quests": quests_out,
        "perks": {k: perks_out[k] for k in sorted(perks_out)},
        "tools_by_use": dict(world.tools_by_use),
        "islands": {k: v for k, v in sorted(world.island_info.items())},
        "npc_islands": dict(world.npc_islands),
        "active_difficulty": active_diff,
        "active_player_classes": active_classes,
        "valid_gates": sorted(world.valid_gate_ids),
        "gate_checks": gates_out,
        "fact_catalog": facts_out,
    }
