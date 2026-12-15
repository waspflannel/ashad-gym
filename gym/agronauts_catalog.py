"""Training lookup tables from the vendored Agronauts catalog and Brain."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from vendor import brain, facts
from vendor.adapter.agronauts import AgronautsProfile, PROFILE, island as parse_island

# Objects the generator's stage plans name that no catalog table lists (landmarks and NPC scenes).
LANDMARKS = frozenset({
    "rocket_ship", "moar_npc", "moar_station", "moar_kiosk", "trade_npc", "trade",
    "don", "ruberry", "serpent", "tock", "moar",
    "apple_sapling", "mango_sapling", "big_berry_bush", "small_berry_bush",
})


@dataclass
class AgronautsWorld:
    build: dict
    catalog: dict
    claims: list[dict]
    fact_definitions: dict
    profile: AgronautsProfile
    items_by_id: dict[str, dict]
    recipes_by_item: dict[str, list[dict]]
    buildings_by_scene: dict[str, dict]
    crops_by_output: dict[str, dict]
    crops_by_seed: dict[str, dict]
    saplings_by_fruit: dict[str, dict]
    mills_by_output: dict[str, dict]
    shops_by_item: dict[str, list[dict]]
    npc_islands: dict[str, list[str]]
    gather_by_item: dict[str, list[dict]]
    natural_resource_scenes: dict[str, dict]
    tools_by_use: dict[str, list[str]]
    island_cells: list[str]
    island_info: dict[str, dict]
    valid_item_ids: frozenset[str]
    valid_recipe_ids: frozenset[str]
    valid_plant_ids: frozenset[str]
    valid_quest_ids: frozenset[str]
    valid_object_ids: frozenset[str]
    valid_islands: frozenset[str]
    valid_gate_ids: frozenset[str]
    gate_checks: dict[str, dict]
    spawner_items_by_island: dict[str, frozenset[str]]
    default_unlocked_recipes: tuple[str, ...]
    difficulties_by_id: dict[str, dict]
    player_classes_by_id: dict[str, dict]
    perks_by_id: dict[str, dict]


def _percent(note: str, default: float) -> float:
    found = re.match(r"\s*(\d+(?:\.\d+)?)% drop", note or "")
    return float(found[1]) if found else default


def load_agronauts_world() -> AgronautsWorld:
    path = Path(__file__).resolve().parents[1] / "vendor" / "agronauts.json"
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    build, catalog, claims, fact_definitions = (
        snapshot["build"], snapshot["catalog"], snapshot["claims"], snapshot["fact_definitions"]
    )
    facts.learn(fact_definitions, PROFILE)

    items, recipes = catalog["items"], catalog["recipes"]
    items_by_id = {item["id"]: item for item in items}
    recipe_by_source = {recipe["source"]: recipe for recipe in recipes}
    by_subject: dict[str, list[dict]] = {}
    for claim in claims:
        by_subject.setdefault(claim["subject"], []).append(claim)

    def of(subject: str, kind: str) -> list[dict]:
        return [c for c in by_subject.get(subject, []) if c["type"] == kind]

    crafter_for_recipe: dict[str, str] = {}
    # Prefer concrete buildable station from parsed located_at claims (e.g. bloomery_furnace, cowboy_oven)
    # over abstract base scene crafters (base_furnace, base_oven).
    for claim in claims:
        if claim["type"] == "located_at" and str(claim["subject"]).startswith("recipe_"):
            obj = str(claim["object"])
            if obj and not obj.startswith(("@", "base_")):
                crafter_for_recipe.setdefault(claim["subject"], obj)
    for crafter in catalog["crafters"]:
        for recipe_id in crafter["recipes"]:
            crafter_for_recipe.setdefault(recipe_id, crafter["id"])
    recipes_by_item: dict[str, list[dict]] = {}
    for recipe in recipes:
        if recipe["class"] == "Recipe" and recipe["crafted_item"]:
            recipes_by_item.setdefault(recipe["crafted_item"], []).append({
                "id": recipe["id"], "crafted_item": recipe["crafted_item"], "crafted_count": int(recipe["crafted_count"] or 1),
                "station": crafter_for_recipe.get(recipe["id"], ""), "locked": bool(recipe["locked_by_default"]),
                "ingredients": [(i["item_id"], int(i["quantity"])) for i in recipe["ingredients"]],
            })

    buildings_by_scene: dict[str, dict] = {}
    crops_by_output: dict[str, dict] = {}
    crops_by_seed: dict[str, dict] = {}
    saplings_by_fruit: dict[str, dict] = {}
    mills_by_output: dict[str, dict] = {}
    gather_by_item: dict[str, list[dict]] = {}
    natural_resource_scenes: dict[str, dict] = {}
    tools_by_use: dict[str, list[str]] = {}
    for claim in claims:
        subject, obj, note = claim["subject"], claim["object"], claim.get("note") or ""
        path = claim["source"][0]["path"] if claim["source"] else ""
        if claim["type"] == "item_use":
            tools_by_use.setdefault(obj, []).append(subject)
        if claim["type"] != "produces":
            continue
        prefix, _, rest = subject.partition(":")
        if prefix == "build":
            recipe = recipe_by_source.get(path) or {}
            buildings_by_scene[obj] = {"scene": obj, "recipe_id": recipe.get("id", obj), "display_name": recipe.get("name") or obj,
                                       "locked": bool(recipe.get("locked_by_default")),
                                       "ingredients": [(c["object"], c["qty"]) for c in of(subject, "needs")]}
        elif prefix == "mill":
            station = next((c["object"] for c in of(subject, "located_at")), "")
            mills_by_output[obj] = {"input_item": rest, "output_item": obj, "output_count": claim["qty"] or 1, "station": station}
        elif prefix == "harvest":
            kept = any(c.get("kept") for c in of(subject, "needs") if c["object"] == rest)
            if kept:  # a sapling is placed once and the tree regrows its fruit
                saplings_by_fruit.setdefault(obj, {"sapling": rest, "fruit": obj, "average_drop": int(claim["qty"] or 1),
                                                   "wait": claim.get("wait") or 120, "is_sapling": True})
            elif rest in items_by_id and rest.endswith("_seed") and obj != rest and _percent(note, 100.0) >= 100:
                crop = {"seed": rest, "crop": obj, "average_drop": int(claim["qty"] or 1), "wait": claim.get("wait") or 60, "is_sapling": False}
                crops_by_output.setdefault(obj, crop)
                crops_by_seed.setdefault(rest, crop)
        elif not rest:
            if path.startswith("resources/biomes/"):
                gather_by_item.setdefault(obj, []).append({"scene": subject, "tool_required": "tool_hoe", "qty": int(claim["qty"] or 1),
                                                           "percent": _percent(note, 10.0), "biome": subject.removeprefix("biome_"),
                                                           "diggable": True})
            elif (path.startswith("scenes/world/objects/naturally_occuring_material_object/") and "/base_scenes/" not in path
                  and "kind=resource_object" in note and "dismantle" not in note and not claim.get("destroys_harvest")):
                tool = (re.search(r"tool_required=(\w+)", note) or [None, ""])[1]
                info = natural_resource_scenes.setdefault(subject, {"scene": subject, "tool_required": tool, "drops": {}, "biome": Path(path).parent.name})
                info["tool_required"] = info["tool_required"] or tool
                info["drops"][obj] = int(claim["qty"] or 1)
                gather_by_item.setdefault(obj, []).append({"scene": subject, "tool_required": tool, "qty": int(claim["qty"] or 1),
                                                           "percent": _percent(note, 100.0), "biome": info["biome"]})

    shop_npcs = {shop["npc"] for shop in catalog["shops"]}
    quest_npcs = {giver["npc"] for goal in catalog["goals"] for giver in goal.get("givers") or []}
    all_npcs = shop_npcs | quest_npcs
    npc_islands: dict[str, list[str]] = {}
    for npc in sorted(all_npcs):
        for claim in of(npc, "located_at"):
            if claim["object"].startswith("@island:") and claim["object"][8:] not in npc_islands.setdefault(npc, []):
                npc_islands[npc].append(claim["object"][8:])
    shops_by_item: dict[str, list[dict]] = {}
    for shop in catalog["shops"]:
        for stock in shop["stock"]:
            shops_by_item.setdefault(stock["item_id"], []).append({"npc": shop["npc"], "cost": int(stock["cost"] or 0),
                                                                   "islands": list(npc_islands.get(shop["npc"], []))})

    island_info: dict[str, dict] = {}
    for entry in catalog["islands"]:
        node = parse_island(entry["position"])
        if node:
            pos = node.split(":", 1)[1]
            island_info[pos] = {"pos": pos, "biome_id": entry["biome_id"], "cost": int(entry.get("cost") or 0),
                                "prereqs": [parse_island(p).split(":", 1)[1] for p in entry["prerequisite_islands"] if parse_island(p)]}
    # Revealed handler arrival camp on void_island_-1_-1 (bridged west from 0,-1 when demo_phase == "revealed")
    if any(c["object"] == "@island:-1,-1" for c in claims) and "-1,-1" not in island_info:
        island_info["-1,-1"] = {"pos": "-1,-1", "biome_id": "biome_meadow", "cost": 0, "prereqs": ["0,-1"], "handler_camp": True}

    # Active renewable IslandResourceManager spawner items per island (plus berry bushes & Meadow diggable clay)
    spawner_sets: dict[str, set[str]] = {}
    for claim in claims:
        if claim["type"] == "located_at" and str(claim["object"]).startswith("@island:"):
            isl = claim["object"][8:]
            scene = claim["subject"]
            if scene in natural_resource_scenes:
                spawner_sets.setdefault(isl, set()).update(natural_resource_scenes[scene].get("drops") or ())
            if scene in ("small_berry_bush", "big_berry_bush"):
                spawner_sets.setdefault(isl, set()).add("berry")
    for pos, info in island_info.items():
        if info.get("biome_id") == "biome_meadow" and not info.get("handler_camp"):
            spawner_sets.setdefault(pos, set()).update({"twig", "fillow_fiber", "pebble", "coal", "berry", "clay"})
    spawner_items_by_island = {isl: frozenset(items_set) for isl, items_set in spawner_sets.items()}

    default_unlocked_recipes = tuple(sorted(
        r["id"] for r in recipes
        if r.get("class") == "Recipe" and not r.get("locked_by_default")
    ))
    systems = snapshot.get("systems") or {}
    diff_src = systems.get("difficulty_tiers") or catalog.get("difficulty_settings") or catalog.get("difficulties") or {}
    difficulties_by_id = dict(diff_src) if isinstance(diff_src, dict) else {d["id"]: d for d in diff_src}
    cls_src = systems.get("player_classes") or catalog.get("player_classes") or {}
    player_classes_by_id = dict(cls_src) if isinstance(cls_src, dict) else {c["id"]: c for c in cls_src}
    perk_src = systems.get("perks") or catalog.get("perks") or {}
    perks_by_id = dict(perk_src) if isinstance(perk_src, dict) else {p["id"]: p for p in perk_src}

    valid_item_ids = frozenset(items_by_id)
    gate_checks = brain.gate_checks(claims)
    return AgronautsWorld(
        build=build,
        catalog=catalog,
        claims=claims,
        fact_definitions=fact_definitions,
        profile=PROFILE,
        items_by_id=items_by_id,
        recipes_by_item=recipes_by_item,
        buildings_by_scene=buildings_by_scene,
        crops_by_output=crops_by_output,
        crops_by_seed=crops_by_seed,
        saplings_by_fruit=saplings_by_fruit,
        mills_by_output=mills_by_output,
        shops_by_item=shops_by_item,
        npc_islands=npc_islands,
        gather_by_item=gather_by_item,
        natural_resource_scenes=natural_resource_scenes,
        tools_by_use=tools_by_use,
        island_cells=sorted(island_info),
        island_info=island_info,
        valid_item_ids=valid_item_ids,
        valid_recipe_ids=frozenset(recipe["id"] for recipe in recipes),
        valid_plant_ids=frozenset(i for i in valid_item_ids if i.endswith(("_seed", "_sapling"))) | frozenset({"any"}),
        valid_quest_ids=frozenset(goal["id"] for goal in catalog["goals"] if goal["kind"] == "quest"),
        valid_object_ids=(frozenset(buildings_by_scene) | frozenset(natural_resource_scenes)
                          | frozenset(c["id"] for c in catalog["crafters"]) | frozenset(Path(s["scene"]).stem for s in catalog["shops"])
                          | frozenset(all_npcs) | LANDMARKS),
        valid_islands=frozenset(island_info),
        valid_gate_ids=frozenset(name for c in claims for name in (c["subject"], c["object"]) if name.startswith("gate:")),
        gate_checks=gate_checks,
        spawner_items_by_island=spawner_items_by_island,
        default_unlocked_recipes=default_unlocked_recipes,
        difficulties_by_id=difficulties_by_id,
        player_classes_by_id=player_classes_by_id,
        perks_by_id=perks_by_id,
    )
