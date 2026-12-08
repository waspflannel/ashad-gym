"""Inference-aligned prompt/target contract and deterministic ASHAD schema validator for Model #1."""
from __future__ import annotations

import copy
import json
import re
from typing import Any

from pydantic import ValidationError

from vendor import facts
from vendor.actor import agenda, goal_spec, planner
from vendor.model1 import ESCALATE_TOKEN, SYSTEM_PROMPT

from .agronauts_catalog import AgronautsWorld

ALLOWED_BUNDLE_KEYS = frozenset({"goal_spec", "task_plan", "stage_plans"})
ALLOWED_TOP_SNAPSHOT_KEYS = frozenset({"goal", "player_count", "mode", "players", "world", "resource_map"})
FORBIDDEN_OUTPUT_FIELDS = frozenset({"baseline_value", "baseline_received", "assigned_to"})
ALLOWED_CONTROLS = frozenset({
    # World skills & capabilities (ashad/adapter/agronauts.py)
    "move_to", "use_on", "use_tile", "interact", "track", "fish_follow",
    # Standard UI & engine verbs
    "select", "ui_click", "ui_text", "ui_accept", "wait",
    # Agronauts game inputs
    "move_up", "move_down", "move_left", "move_right",
    "drop", "use_item", "exit_menu", "inventory", "tablet",
    *(f"slot_{i}" for i in range(1, 10)),
})
VALID_SELECTOR_KEYS = frozenset({
    "kind", "scene", "panel", "item_id", "plant_id", "node_name", "control",
    "name", "label", "id", "npc_name", "dropped_by", "player_id", "zone", "role",
})
USE_TILE_SELECTOR_KEYS = frozenset({"tilled", "planted", "watered", "occupied"})
ZONE_ISLAND_RE = re.compile(r"""\blabel=(?:['"]?)island\s+(-?\d+,-?\d+)(?:['"]?)""")
CONTAINER_TARGETS_RE = re.compile(
    r"\b(?:rocket_ship|fiberous_chest|icebox_chest|desert_coffer|magical_reliquary|magma_tank|chest)\b"
)
CRAFT_BUTTON_VALID_RE = re.compile(r"""\bcontrol=['"]?craftbutton(?=['"\s]|$)""", re.IGNORECASE)
CRAFT_BUTTON_INVALID_RE = re.compile(
    r"""\b(?:(?:label|control|node_name|name)=['"]?craft|(?:label|node_name|name)=['"]?craftbutton)(?=['"\s]|$)""",
    re.IGNORECASE,
)


def make_chat_record(snapshot: dict, bundle: dict | None) -> dict:
    """Standard Qwen3 LoRA chat-messages training row (assistant-only loss masking ready)."""
    user_content = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"), sort_keys=False)
    assistant_content = (
        ESCALATE_TOKEN
        if bundle is None
        else json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def snapshot_to_observations(snapshot: dict, world: AgronautsWorld) -> tuple[dict, dict[str, dict]]:
    """Convert a compact user snapshot into ASHAD live `(run, observations)` for real validator calls."""
    world_state = snapshot["world"]
    players_list = snapshot["players"]
    unlocked_set = set(world_state.get("unlocked_islands") or ["0,0"])
    unlocked_map = {isl: (isl in unlocked_set) for isl in world.island_cells}
    for isl in unlocked_set:
        unlocked_map[isl] = True

    unlocked_recipes = {rid: True for rid in world_state.get("unlocked_recipes") or []}
    completed_quests = {qid: True for qid in world_state.get("completed_quests") or []}
    object_count = dict(world_state.get("placed_stations") or {})
    farm = world_state.get("farm") or {}
    containers = world_state.get("containers") or {}

    observations: dict[str, dict] = {}
    players_cfg: list[dict] = []
    for p in players_list:
        pid = p["id"]
        pname = p.get("name") or pid
        players_cfg.append({"id": pid, "name": pname, "role": "host" if pid == "player-1" else "joiner"})
        isl = p.get("island") or "0,0"
        on_map = {cell: (cell == isl) for cell in world.island_cells}
        on_map[isl] = True
        inv = {str(k): int(v) for k, v in (p.get("inventory") or {}).items() if int(v) > 0}
        # Ensure hotbar items are reflected in inventory count >= 1 if absent
        for hb_item in p.get("hotbar") or []:
            if hb_item and inv.get(hb_item, 0) <= 0:
                inv[hb_item] = 1

        observations[pid] = {
            "game": "agronauts",
            "ready": True,
            "inputs": ["move_up", "move_down", "move_left", "move_right", "interact", "use_item", "drop", "exit_menu", "inventory", "tablet"],
            "input_roles": {"drop": "drop", "interact": "interact", "use_item": "use_item", "exit_menu": "exit_menu"},
            "entities": [],
            "state": {
                "player": {
                    "id": pid,
                    "island": isl,
                    "zone": isl,
                    "selected_item": p.get("selected_item") or "",
                    "hotbar": list(p.get("hotbar") or []),
                },
                "facts": {
                    "definitions": world.fact_definitions,
                    "scope": {
                        "readiness": "complete",
                        "inventory": "complete",
                        "quests": "complete",
                        "recipes": "complete",
                        "farm": "complete",
                        "deliveries": "complete",
                        "world": "complete",
                        "screen_entities": "complete",
                    },
                    "world_ready": True,
                    "player_can_act": True,
                    "item_count": inv,
                    "money": int(world_state.get("money") or 0),
                    "island_tokens": int(world_state.get("island_tokens") or 0),
                    "island_unlocked": unlocked_map,
                    "player_on_island": on_map,
                    "object_count": object_count,
                    "quest_completed": completed_quests,
                    "recipe_unlocked": unlocked_recipes,
                    "tiles_tilled": int(farm.get("tiles_tilled") or 0),
                    "tiles_watered": int(farm.get("tiles_watered") or 0),
                    "tiles_dry": dict(farm.get("tiles_dry") or {}),
                    "tiles_unplanted": dict(farm.get("tiles_unplanted") or {}),
                    "crops_planted": dict(farm.get("crops_planted") or {}),
                    "crops_watered": dict(farm.get("crops_watered") or {}),
                    "crops_harvestable": dict(farm.get("crops_harvestable") or {}),
                    "delivered_to": copy.deepcopy(containers),
                    "items_received_from": {},
                    "ui_visible": {},
                    "object_in_range": {},
                },
            },
        }

    run = {
        "id": "synth_run",
        "plan": {"primary_goal": snapshot["goal"], "players": players_cfg},
        "build": world.build,
    }
    return run, observations


def _check_catalog_check(
    check: dict,
    world: AgronautsWorld,
    where: str,
    errors: list[str],
    hallucinated: list[str],
    canonical_objects: set[str],
) -> None:
    fact_name = str(check.get("fact") or "")
    stored = world.profile.stored(fact_name)
    if stored == "unknown" or stored not in world.fact_definitions:
        errors.append(f"{where}: unknown catalog fact {fact_name!r}")
        hallucinated.append(f"fact:{fact_name}")
        return
    defn = world.fact_definitions[stored]
    expected_args = sorted(defn["args"])
    given_args = sorted(str(a.get("name") or "") for a in check.get("args") or [])
    if given_args != expected_args:
        errors.append(f"{where}: fact {fact_name!r} expects args {expected_args}, got {given_args}")

    catalog_arg_sets = {
        "item_id": (world.valid_item_ids, "item"),
        "plant_id": (world.valid_plant_ids, "plant"),
        "recipe_id": (world.valid_recipe_ids, "recipe"),
        "quest_id": (world.valid_quest_ids, "quest"),
        "island": (world.valid_islands, "island"),
    }
    for arg in check.get("args") or []:
        aname = arg.get("name")
        aval = arg.get("value")
        if aname in catalog_arg_sets:
            valid_ids, tag = catalog_arg_sets[aname]
            if not (aname == "island" and str(aval) == "any") and str(aval) not in valid_ids:
                errors.append(f"{where}: hallucinated {aname} {aval!r}")
                hallucinated.append(f"{tag}:{aval}")
        elif aname == "object":
            if facts.canonical_object(str(aval)) not in canonical_objects:
                errors.append(f"{where}: hallucinated object {aval!r}")
                hallucinated.append(f"object:{aval}")


def _check_key(check: dict, world: AgronautsWorld) -> tuple:
    return world.profile.stored(check.get("fact") or ""), sorted(facts.args_of(check).items()), check.get("op"), check.get("value")


def _check_gate_task(task: dict, world: AgronautsWorld, errors: list[str], hallucinated: list[str]) -> None:
    """A task about a gate (its objective is about a gate: node, as path_tasks writes it: "1 gate:<name>: how" or
    "Get 1 ...") names a gate the Brain holds, and its check is that gate's saved check."""
    gate = next((word.rstrip(":,") for word in str(task.get("objective") or "").split()[:3] if word.startswith("gate:")), "")
    if not gate:
        return
    where = f"task_plan.add_tasks[{task.get('id')}]"
    if gate not in world.valid_gate_ids:
        errors.append(f"{where}: hallucinated gate {gate!r}")
        hallucinated.append(gate)
    elif gate in world.gate_checks and _check_key(task["completion"], world) != _check_key(world.gate_checks[gate], world):
        errors.append(f"{where}: check is not the saved check of {gate!r}")
        hallucinated.append(gate)


def _check_parameters_pairs(step: dict, where: str, errors: list[str]) -> None:
    params = step.get("parameters")
    if not isinstance(params, list):
        errors.append(f"{where}: parameters must be a list of {{name, value}} pairs for strict output schema")
        return
    for idx, pair in enumerate(params):
        if not isinstance(pair, dict) or set(pair.keys()) != {"name", "value"}:
            errors.append(f"{where}.parameters[{idx}]: must have exact keys {{'name', 'value'}}")


def _check_action_steps(
    steps: list[dict],
    world: AgronautsWorld,
    where: str,
    errors: list[str],
    hallucinated: list[str],
    canonical_objects: set[str],
) -> None:
    for idx, st in enumerate(steps):
        loc = f"{where}.steps[{idx}]"
        _check_parameters_pairs(st, loc, errors)
        control = str(st.get("control") or "").strip()
        if control not in ALLOWED_CONTROLS:
            errors.append(f"{loc}: invalid control {control!r} (must be a real game verb or input)")
        item = st.get("item") or ""
        if item and item not in world.valid_item_ids:
            errors.append(f"{loc}: hallucinated step item {item!r}")
            hallucinated.append(f"item:{item}")
        targets = str(st.get("targets") or "")
        if control == "exit_menu" and int(st.get("count") or 0) < 1:
            errors.append(f"{loc}: exit_menu requires count >= 1")
        if control == "ui_click" and "item_id=" in targets and "panel=" not in targets:
            errors.append(f"{loc}: ui_click on item_id=... requires panel=<panel> selector")
        if control == "ui_click" and CRAFT_BUTTON_INVALID_RE.search(targets) and not CRAFT_BUTTON_VALID_RE.search(targets):
            errors.append(
                f"{loc}: crafting must use targets='kind=ui control=craftbutton' (invalid craft selector in {targets!r})"
            )
        if "recipe_id=" in targets or re.search(r"\bisland=", targets):
            errors.append(f"{loc}: invalid selector key in targets (do not use recipe_id= or island=)")
        # Strip quoted values and unquoted `label=island X,Y` before validating selector keys.
        stripped = re.sub(r"\blabel=(?:'[^']*'|\"[^\"]*\"|island\s+-?\d+,-?\d+|\S+)", "", targets)
        stripped = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)=(?:'[^']*'|\"[^\"]*\")", r"\1=", stripped)
        allowed_keys = VALID_SELECTOR_KEYS | USE_TILE_SELECTOR_KEYS if control == "use_tile" else VALID_SELECTOR_KEYS
        for tok in stripped.split():
            if "=" in tok:
                key = tok.split("=", 1)[0]
                if key not in allowed_keys and key not in ("recipe_id", "island"):
                    errors.append(f"{loc}: invalid selector key {key!r} in targets")
        if control == "interact" and not targets.strip():
            errors.append(f"{loc}: interact requires a non-empty targets selector (e.g. kind=crop plant_id=... or kind=<station>)")
        for m in re.finditer(r"\bitem_id=([a-z0-9_]+)", targets):
            if m.group(1) not in world.valid_item_ids:
                errors.append(f"{loc}: hallucinated targets item_id={m.group(1)!r}")
                hallucinated.append(f"item:{m.group(1)}")
        for m in re.finditer(r"\bplant_id=([a-z0-9_]+)", targets):
            if m.group(1) not in world.valid_plant_ids:
                errors.append(f"{loc}: hallucinated targets plant_id={m.group(1)!r}")
                hallucinated.append(f"plant:{m.group(1)}")
        for m in re.finditer(r"\bscene=([A-Za-z0-9_]+)", targets):
            sc = m.group(1)
            if facts.canonical_object(sc) not in canonical_objects:
                errors.append(f"{loc}: hallucinated targets scene={sc!r}")
                hallucinated.append(f"scene:{sc}")


def _stage_steps_in_order(raw_dec: dict, stage_id: str) -> list[tuple[str, dict, dict | None]]:
    """Return `(loc, step, parent_subgoal_or_None)` in execution order for a PlanningDecision."""
    out: list[tuple[str, dict, dict | None]] = [
        (f"stage_plans[{stage_id}].steps[{i}]", st, None)
        for i, st in enumerate(raw_dec.get("steps") or [])
        if isinstance(st, dict)
    ]
    for sg in raw_dec.get("subgoals") or []:
        if isinstance(sg, dict):
            for i, st in enumerate(sg.get("steps") or []):
                if isinstance(st, dict):
                    out.append((f"stage_plans[{stage_id}].subgoals[{sg.get('key')}].steps[{i}]", st, sg))
    return out


def _is_craft_button_click(targets: str) -> bool:
    return bool(re.search(r"\bkind=ui\b", targets, re.IGNORECASE) and CRAFT_BUTTON_VALID_RE.search(targets))


def _check_craft_buttons(stage_id: str, raw_dec: dict, errors: list[str]) -> None:
    """Require clicking `kind=ui control=craftbutton` after selecting a recipe in `panel=recipes`."""
    pending_loc: str | None = None
    for loc, st, _ in _stage_steps_in_order(raw_dec, stage_id):
        ctrl = str(st.get("control") or "").strip()
        tgts = str(st.get("targets") or "")
        if ctrl == "ui_click" and "panel=recipes" in tgts:
            pending_loc = loc
        elif ctrl == "ui_click" and _is_craft_button_click(tgts):
            pending_loc = None
        elif ctrl == "exit_menu" and pending_loc is not None:
            errors.append(
                f"{pending_loc}: recipe selection in panel=recipes must be followed by clicking kind=ui control=craftbutton before exit_menu"
            )
            pending_loc = None
    if pending_loc is not None:
        errors.append(
            f"{pending_loc}: recipe selection in panel=recipes must be followed by clicking kind=ui control=craftbutton"
        )


def _check_container_panels(stage_id: str, raw_dec: dict, errors: list[str]) -> None:
    """Reject `panel=inventory` or `panel=backpack` when withdrawing items from a container."""
    all_targets = " ".join(str(st.get("targets") or "") for _, st, _ in _stage_steps_in_order(raw_dec, stage_id))
    if not CONTAINER_TARGETS_RE.search(all_targets):
        return
    for loc, st, sg in _stage_steps_in_order(raw_dec, stage_id):
        if sg is None:
            continue
        comp = sg.get("completion") or {}
        if comp.get("fact") != "item_count":
            continue
        if st.get("control") != "ui_click":
            continue
        tgts = str(st.get("targets") or "")
        m = re.search(r"\bpanel=([a-z0-9_]+)", tgts)
        if m and m.group(1) in ("inventory", "backpack"):
            errors.append(
                f"{loc}: withdrawing from a container must use panel=container (not panel={m.group(1)}, which is the player's inventory)"
            )


def _task_consumes_item(node: dict, item_id: str, world: AgronautsWorld) -> bool:
    """Return True if executing `node` consumes, drops, delivers, or plants `item_id`."""
    if not node:
        return False
    if node.get("kind") == "transfer_give" and (node.get("transfer") or {}).get("item_id") == item_id:
        return True
    comp = node.get("completion") or {}
    fact = world.profile.stored(comp.get("fact") or "")
    args = facts.args_of(comp)
    if fact in ("delivered_to", "quest_completed", "island_unlocked", "money"):
        return True
    if fact == "object_count":
        binfo = world.buildings_by_scene.get(str(args.get("object") or ""))
        if binfo and any(ing == item_id for ing, _ in binfo["ingredients"]):
            return True
    if fact == "item_count":
        crafted_id = str(args.get("item_id") or "")
        skey = node.get("station_key") or ""
        if skey:
            for rec in world.recipes_by_item.get(crafted_id) or []:
                if rec.get("station") == skey and any(ing == item_id for ing, _ in rec["ingredients"]):
                    return True
            if crafted_id in world.mills_by_output and world.mills_by_output[crafted_id]["input_item"] == item_id:
                return True
        if crafted_id == item_id:
            return False
    if fact in ("crops_planted", "crops_watered", "crops_harvestable", "tiles_tilled"):
        if args.get("plant_id") == item_id:
            return True
    obj = str(node.get("objective") or "").casefold()
    if any(verb in obj for verb in ("sell ", "deliver", "hand in", "craft ", "build ", "mill ", "bake ", "smelt ", "cook ", "plant ")):
        if item_id in obj or item_id.replace("_", " ") in obj:
            return True
    return False


def _dag_ancestors(built_dag: dict) -> dict[str, set[str]]:
    nodes = built_dag["nodes"]
    cache: dict[str, set[str]] = {}

    def _walk(nid: str) -> set[str]:
        if nid in cache:
            return cache[nid]
        res: set[str] = set()
        for dep in (nodes.get(nid) or {}).get("depends_on") or []:
            res.add(dep)
            res |= _walk(dep)
        cache[nid] = res
        return res

    for nid in nodes:
        _walk(nid)
    return cache


def _check_pre_satisfied_and_cumulative(
    snapshot: dict,
    observations: dict[str, dict],
    proposal_dict: dict,
    built_dag: dict,
    stage_plans: dict,
    world: AgronautsWorld,
    errors: list[str],
) -> None:
    """Reject tasks/subgoals whose completion is already true before running or non-cumulative with an ancestor."""
    nodes = built_dag["nodes"]
    anc_map = _dag_ancestors(built_dag)
    add_tasks = proposal_dict.get("add_tasks") or []

    # 1. Top-level tasks with no dependencies must not already evaluate True in the snapshot.
    for task in add_tasks:
        if task.get("depends_on"):
            continue
        if any(agenda.measure(task["completion"], obs)[0] for obs in observations.values()):
            errors.append(
                f"task_plan.add_tasks[{task.get('id')}]: completion {task['completion']['fact']} is already true in snapshot"
            )

    # 2. Non-cumulative item_count tasks across DAG ancestors without intervening consumption.
    for i, t1 in enumerate(add_tasks):
        c1 = t1["completion"]
        if world.profile.stored(c1["fact"]) != "item_count" or c1["op"] not in (">=", "=="):
            continue
        iid = str(facts.args_of(c1).get("item_id") or "")
        v1 = c1["value"]
        if not iid or type(v1) is not int:
            continue
        for t2 in add_tasks[i + 1:]:
            if t1["id"] not in anc_map.get(t2["id"], ()):
                continue
            c2 = t2["completion"]
            if world.profile.stored(c2["fact"]) != "item_count" or c2["op"] not in (">=", "=="):
                continue
            if str(facts.args_of(c2).get("item_id") or "") != iid:
                continue
            v2 = c2["value"]
            if type(v2) is not int or v2 > v1:
                continue
            between = anc_map.get(t2["id"], set()) - (anc_map.get(t1["id"], set()) | {t1["id"]})
            if not any(_task_consumes_item(nodes.get(nid) or {}, iid, world) for nid in between):
                errors.append(
                    f"task_plan.add_tasks[{t2['id']}]: non-cumulative item_count({iid}) {c2['op']} {v2} "
                    f"after upstream {t1['id']} already guaranteed >= {v1}"
                )

    # 3. Subgoal completions already true before running (hotbar swaps, premature ui_visible==false, non-cumulative subgoals).
    for stage_id, raw_dec in stage_plans.items():
        if not isinstance(raw_dec, dict) or stage_id not in nodes:
            continue
        snode = nodes[stage_id]
        owner = snode.get("assigned_to") or ""
        obs_list = [observations[owner]] if owner and owner in observations else list(observations.values())
        subgoals = [sg for sg in (raw_dec.get("subgoals") or []) if isinstance(sg, dict)]
        if not subgoals:
            continue

        # Compute minimum item counts already guaranteed before this stage runs (from snapshot + unconsumed ancestors).
        min_held: dict[str, int] = {}
        for iid in world.valid_item_ids:
            vals = [int((facts.held_counts(obs) or {}).get(iid, 0)) for obs in obs_list]
            if vals and min(vals) > 0:
                min_held[iid] = min(vals)
        stage_ancs = anc_map.get(stage_id, set())
        for aid in stage_ancs:
            anode = nodes.get(aid) or {}
            acomp = anode.get("completion") or {}
            if world.profile.stored(acomp.get("fact") or "") == "item_count" and acomp.get("op") in (">=", "=="):
                aiid = str(facts.args_of(acomp).get("item_id") or "")
                aval = acomp.get("value")
                if aiid and type(aval) is int:
                    between = stage_ancs - (anc_map.get(aid, set()) | {aid})
                    if not any(_task_consumes_item(nodes.get(nid) or {}, aiid, world) for nid in between):
                        min_held[aiid] = max(min_held.get(aiid, 0), aval)

        ui_opened = False
        seen_leaf = False
        seen_subgoal_items: dict[str, int] = {}
        for sg in subgoals:
            steps = [st for st in (sg.get("steps") or []) if isinstance(st, dict)]
            if sg.get("actionable") is False or not steps:
                continue
            comp = sg.get("completion") or {}
            fact = world.profile.stored(comp.get("fact") or "")
            args = facts.args_of(comp)
            loc = f"stage_plans[{stage_id}].subgoals[{sg.get('key')}]"

            if fact == "ui_visible" and comp.get("op") == "==" and comp.get("value") is False and not ui_opened:
                errors.append(f"{loc}: completion ui_visible==false is already true before any UI was opened")

            if not seen_leaf and not snode.get("depends_on") and snode.get("kind") != "transfer_take":
                if fact != "ui_visible" and all(agenda.measure(comp, obs)[0] for obs in obs_list):
                    errors.append(f"{loc}: first subgoal completion {comp.get('fact')} is already true in snapshot")
            seen_leaf = True

            # Hotbar-swap / move-in-inventory subgoal checked by item_count that does not change item count.
            if fact == "item_count" and comp.get("op") in (">=", "==") and type(comp.get("value")) is int:
                iid = str(args.get("item_id") or "")
                val = comp["value"]
                changes_count = any(
                    st.get("control") in ("use_on", "use_tile", "interact", "drop")
                    or any(p in str(st.get("targets") or "") for p in ("panel=stock", "panel=recipes", "panel=container", "panel=payment", "kind=ground_item"))
                    for st in steps
                )
                held_now = min_held.get(iid, 0)
                already_met = (held_now >= val) if comp["op"] == ">=" else (held_now == val)
                if not changes_count and iid and already_met:
                    errors.append(
                        f"{loc}: completion item_count({iid}) {comp['op']} {val} is already true before subgoal runs "
                        "(hotbar swap does not change item_count)"
                    )
                if iid in seen_subgoal_items and val <= seen_subgoal_items[iid]:
                    errors.append(
                        f"{loc}: non-cumulative item_count({iid}) {comp['op']} {val} after earlier subgoal already reached {seen_subgoal_items[iid]}"
                    )
                if iid:
                    seen_subgoal_items[iid] = max(seen_subgoal_items.get(iid, 0), val)
                    min_held[iid] = max(min_held.get(iid, 0), val)

            # Update UI & item state from this subgoal's steps
            for st in steps:
                ctrl = str(st.get("control") or "")
                tgts = str(st.get("targets") or "")
                if ctrl in ("interact", "tablet", "inventory") or (fact == "ui_visible" and comp.get("value") is True):
                    ui_opened = True
                if ctrl == "exit_menu":
                    ui_opened = False
                if ctrl in ("drop", "use_tile") or "panel=recipes" in tgts or "panel=payment" in tgts:
                    seen_subgoal_items.clear()
            if fact in ("delivered_to", "object_count", "quest_completed", "island_unlocked"):
                seen_subgoal_items.clear()


def _check_all_bridges(
    snapshot: dict,
    built_dag: dict,
    stage_plans: dict,
    world: AgronautsWorld,
    errors: list[str],
) -> None:
    """Verify cross-island crossings: unbridged crossings need item='bridge' and an available bridge; placed bridges stay."""
    nodes = built_dag["nodes"]
    anc_map = _dag_ancestors(built_dag)
    top_order = list(built_dag["nodes"]["root"].get("children") or [])
    seen_sids: set[str] = set()
    topo_order: list[str] = []

    def _visit(nid: str) -> None:
        if nid in seen_sids or nid not in nodes or nid == "root":
            return
        seen_sids.add(nid)
        for dep in (nodes[nid].get("depends_on") or []):
            _visit(dep)
        topo_order.append(nid)

    for sid in top_order:
        _visit(sid)

    players = snapshot["players"]
    all_start_islands = {str(p.get("island") or "0,0") for p in players}
    total_init_bridges = sum(int((p.get("inventory") or {}).get("bridge", 0)) for p in players)

    def _apply_stage_bridge_delta(nid: str, avail: int) -> int:
        node = nodes.get(nid) or {}
        if node.get("kind") == "transfer_take" and (node.get("transfer") or {}).get("item_id") == "bridge":
            return avail + int((node.get("transfer") or {}).get("count") or 1)
        if node.get("kind") == "transfer_give" and (node.get("transfer") or {}).get("item_id") == "bridge":
            return max(0, avail - int((node.get("transfer") or {}).get("count") or 1))
        comp = node.get("completion") or {}
        if (
            world.profile.stored(comp.get("fact") or "") == "item_count"
            and comp.get("op") in (">=", "==")
            and facts.args_of(comp).get("item_id") == "bridge"
        ):
            val = comp.get("value")
            if isinstance(val, int):
                return max(avail, val)
        return avail

    def _stage_events(sid: str) -> list[tuple[str, dict | None, str | int]]:
        raw_dec = stage_plans.get(sid)
        if not isinstance(raw_dec, dict):
            return []
        events: list[tuple[str, dict | None, str | int]] = []
        for i, st in enumerate(raw_dec.get("steps") or []):
            if not isinstance(st, dict):
                continue
            tgts = str(st.get("targets") or "")
            if st.get("control") == "move_to" and "kind=zone" in tgts:
                m = ZONE_ISLAND_RE.search(tgts)
                if m:
                    events.append((f"stage_plans[{sid}].steps[{i}]", st, m.group(1)))
        for sg in raw_dec.get("subgoals") or []:
            if not isinstance(sg, dict):
                continue
            for i, st in enumerate(sg.get("steps") or []):
                if not isinstance(st, dict):
                    continue
                tgts = str(st.get("targets") or "")
                if st.get("control") == "move_to" and "kind=zone" in tgts:
                    m = ZONE_ISLAND_RE.search(tgts)
                    if m:
                        events.append((f"stage_plans[{sid}].subgoals[{sg.get('key')}].steps[{i}]", st, m.group(1)))
            comp = sg.get("completion") or {}
            if (
                world.profile.stored(comp.get("fact") or "") == "item_count"
                and comp.get("op") in (">=", "==")
                and facts.args_of(comp).get("item_id") == "bridge"
                and isinstance(comp.get("value"), int)
            ):
                events.append((f"stage_plans[{sid}].subgoals[{sg.get('key')}]", None, int(comp["value"])))
        return events

    # Simulate bridge placement along topological order so placed bridges persist and counts are not double-counted.
    stage_bridged: dict[str, set[frozenset[str]]] = {}
    stage_spent: dict[str, int] = {}
    stage_end_island: dict[str, str | None] = {}

    for sid in topo_order:
        node = nodes.get(sid) or {}
        owner = node.get("assigned_to") or ""
        pinfo = next((p for p in players if p["id"] == owner), None)
        ancs = anc_map.get(sid, set())

        bridged: set[frozenset[str]] = set()
        for aid in ancs:
            bridged |= stage_bridged.get(aid, set())

        def _same_actor_set() -> set[str]:
            if len(players) <= 1:
                return set(ancs)
            if not owner:
                return {aid for aid in ancs if not (nodes.get(aid) or {}).get("assigned_to")}
            res = {aid for aid in ancs if (nodes.get(aid) or {}).get("assigned_to") == owner}
            stack = [sid, *res]
            seen_walk: set[str] = set()
            while stack:
                cur_id = stack.pop()
                for dep in (nodes.get(cur_id) or {}).get("depends_on") or []:
                    if dep in seen_walk or dep not in nodes:
                        continue
                    seen_walk.add(dep)
                    dep_owner = (nodes[dep].get("assigned_to") or "")
                    if dep_owner in (owner, ""):
                        res.add(dep)
                        stack.append(dep)
            return res

        actor_ancs = _same_actor_set()

        cur: str | None = None
        if owner and pinfo:
            cur = str(pinfo.get("island") or "0,0")
        elif len(all_start_islands) == 1:
            cur = next(iter(all_start_islands))
        for aid in topo_order:
            if aid in actor_ancs and stage_end_island.get(aid):
                cur = stage_end_island[aid]

        remaining = int((pinfo.get("inventory") or {}).get("bridge", 0)) if pinfo else total_init_bridges
        for aid in topo_order:
            if aid in actor_ancs:
                remaining = max(0, remaining - stage_spent.get(aid, 0))
                remaining = _apply_stage_bridge_delta(aid, remaining)

        local_bridged = set(bridged)
        local_spent = 0

        for loc, st, payload in _stage_events(sid):
            if st is None:
                remaining = max(remaining, int(payload))
                continue
            dest = str(payload)
            if cur is None:
                if dest not in all_start_islands:
                    if st.get("item") != "bridge":
                        errors.append(f"{loc}: cross-island move_to (-> {dest}) requires item='bridge'")
                    if remaining < 1:
                        errors.append(f"{loc}: cross-island move_to (-> {dest}) has no held bridge and no upstream bridge task")
                    else:
                        remaining -= 1
                        local_spent += 1
                cur = dest
                continue

            if dest == cur:
                continue
            pair = frozenset({cur, dest})
            if pair not in local_bridged:
                if st.get("item") != "bridge":
                    errors.append(f"{loc}: cross-island move_to ({cur} -> {dest}) requires item='bridge' (cannot walk on water)")
                if remaining < 1:
                    errors.append(f"{loc}: cross-island move_to ({cur} -> {dest}) has no held bridge and no upstream bridge task")
                else:
                    remaining -= 1
                    local_spent += 1
                    local_bridged.add(pair)
            elif st.get("item") == "bridge" and remaining < 1:
                errors.append(f"{loc}: selects item='bridge' for return crossing ({cur} -> {dest}) when no bridge item is held")
            cur = dest

        stage_bridged[sid] = local_bridged
        stage_spent[sid] = local_spent
        stage_end_island[sid] = cur


def _check_topological_and_prereqs(
    snapshot: dict,
    spec_dict: dict,
    proposal_dict: dict,
    built_dag: dict,
    world: AgronautsWorld,
    errors: list[str],
    *,
    is_solo: bool = False,
) -> None:
    """Verify add_tasks are already in topological order and crafting/building/transfer prereqs exist."""
    seeded_ids = {f"xfer_{t['id']}_give" for t in spec_dict.get("transfers") or []} | {
        f"xfer_{t['id']}_take" for t in spec_dict.get("transfers") or []
    }
    if is_solo:
        seeded_ids |= {f"stage_{p['id']}" for p in spec_dict.get("predicates") or []}
    seen = set(seeded_ids)
    for task in proposal_dict.get("add_tasks") or []:
        tid = task["id"]
        for dep in task.get("depends_on") or []:
            if dep not in seen:
                errors.append(f"task_plan: task {tid!r} depends on {dep!r} which does not appear earlier in topological order")
        seen.add(tid)

    # Build transitive ancestor set for every node in built_dag
    nodes = built_dag["nodes"]
    ancestors_cache: dict[str, set[str]] = {}

    def ancestors(nid: str) -> set[str]:
        if nid in ancestors_cache:
            return ancestors_cache[nid]
        res: set[str] = set()
        for dep in (nodes.get(nid) or {}).get("depends_on") or []:
            res.add(dep)
            res |= ancestors(dep)
        ancestors_cache[nid] = res
        return res

    # Aggregate starting player inventories & placed stations
    player_inv: dict[str, dict[str, int]] = {
        p["id"]: {k: int(v) for k, v in (p.get("inventory") or {}).items()}
        for p in snapshot["players"]
    }
    placed_stations = {k: int(v) for k, v in (snapshot["world"].get("placed_stations") or {}).items() if int(v) > 0}

    def produced_by(nid: str) -> tuple[str, str]:
        node = nodes.get(nid) or {}
        if node.get("kind") == "transfer_take" and node.get("transfer"):
            return ("item", node["transfer"]["item_id"])
        comp = node.get("completion") or {}
        fact = world.profile.stored(comp.get("fact") or "")
        args = facts.args_of(comp)
        if fact == "item_count" and args.get("item_id"):
            return ("item", str(args["item_id"]))
        if fact == "object_count" and args.get("object"):
            return ("object", str(args["object"]))
        if fact in ("crops_planted", "crops_watered", "crops_harvestable") and args.get("plant_id"):
            return ("plant", str(args["plant_id"]))
        return ("other", "")

    # For every transfer requirement, if giver doesn't already hold count, give node must have an upstream producer
    for xfer in spec_dict.get("transfers") or []:
        give_id = f"xfer_{xfer['id']}_give"
        giver = xfer["giver"]
        iid = xfer["item_id"]
        need = int(xfer["count"])
        held_by_giver = player_inv.get(giver, {}).get(iid, 0)
        if held_by_giver < need:
            up_items = {val for anc in ancestors(give_id) for kind, val in (produced_by(anc),) if kind == "item"}
            if iid not in up_items:
                errors.append(
                    f"task_plan: transfer {give_id!r} needs {need} {iid} (giver holds {held_by_giver}) "
                    f"but link_transfer_prereqs has no upstream task producing {iid!r}"
                )

    # For every craft/build task with a station_key, station must already be placed or built upstream
    for task in proposal_dict.get("add_tasks") or []:
        tid = task["id"]
        skey = task.get("station_key") or ""
        if skey and placed_stations.get(skey, 0) <= 0:
            up_objs = {val for anc in ancestors(tid) for kind, val in (produced_by(anc),) if kind == "object"}
            if skey not in up_objs:
                errors.append(f"task_plan: task {tid!r} uses station_key={skey!r} which is neither placed nor built upstream")

    # A craft of a locked recipe needs it unlocked in the snapshot or a task upstream that opens it: the recipe's own
    # recipe_unlocked check, or a quest the Brain says unlocks it.
    unlocked = set(snapshot["world"].get("unlocked_recipes") or [])
    openers: dict[str, set[str]] = {}
    for claim in world.claims:
        if claim["type"] == "unlocks" and claim["subject"].startswith("quest:"):
            openers.setdefault(claim["object"], set()).add(claim["subject"][6:])
    for task in proposal_dict.get("add_tasks") or []:
        kind, item = produced_by(task["id"])
        recs = [r for r in world.recipes_by_item.get(item) or [] if kind == "item" and r["station"] and r["station"] == task.get("station_key")]
        if not recs or not all(r["locked"] and r["id"] not in unlocked for r in recs):
            continue
        ids = {r["id"] for r in recs}
        opened = False
        for anc in ancestors(task["id"]):
            comp = (nodes.get(anc) or {}).get("completion") or {}
            fact, args = world.profile.stored(comp.get("fact") or ""), facts.args_of(comp)
            opened |= (fact == "recipe_unlocked" and args.get("recipe_id") in ids
                       or fact == "quest_completed" and any(args.get("quest_id") in openers.get(rid, ()) for rid in ids))
        if not opened:
            errors.append(f"task_plan: task {task['id']!r} crafts {item!r} from a locked recipe and no task upstream unlocks it")


def validate_example(record: dict, world: AgronautsWorld) -> tuple[bool, list[str], list[str]]:
    """Deterministically validate one chat-messages training record against live ASHAD schemas and catalog.

    Returns `(ok, errors, hallucinated_ids)`.
    """
    errors: list[str] = []
    hallucinated: list[str] = []

    msgs = record.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 3:
        return False, ["record must have exactly 3 chat messages (system, user, assistant)"], hallucinated
    roles = [m.get("role") for m in msgs if isinstance(m, dict)]
    if roles != ["system", "user", "assistant"]:
        return False, [f"unexpected message roles: {roles}"], hallucinated
    if not all(isinstance(m.get("content"), str) and m["content"].strip() for m in msgs):
        return False, ["all message contents must be non-empty strings"], hallucinated

    # Parse user snapshot
    try:
        snapshot = json.loads(msgs[1]["content"])
    except json.JSONDecodeError as exc:
        return False, [f"user message is not valid JSON: {exc}"], hallucinated
    if not isinstance(snapshot, dict) or not ALLOWED_TOP_SNAPSHOT_KEYS.issubset(snapshot.keys()):
        return False, [f"user snapshot missing required keys: {sorted(ALLOWED_TOP_SNAPSHOT_KEYS - set(snapshot or {}))}"], hallucinated
    if not isinstance(snapshot.get("players"), list) or len(snapshot["players"]) != snapshot.get("player_count"):
        return False, ["user snapshot player_count must match len(players)"], hallucinated

    assistant_text = msgs[2]["content"].strip()
    if assistant_text == ESCALATE_TOKEN:
        return (len(errors) == 0), errors, hallucinated

    # Parse assistant JSON bundle
    try:
        bundle = json.loads(assistant_text)
    except json.JSONDecodeError as exc:
        return False, [f"assistant message is neither {ESCALATE_TOKEN} nor valid JSON: {exc}"], hallucinated
    if not isinstance(bundle, dict) or set(bundle.keys()) != ALLOWED_BUNDLE_KEYS:
        return False, [f"assistant JSON must have exact keys {sorted(ALLOWED_BUNDLE_KEYS)}, got {sorted(bundle.keys()) if isinstance(bundle, dict) else type(bundle).__name__}"], hallucinated

    # Check forbidden/dead fields anywhere in assistant output
    def _scan_dead_fields(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in FORBIDDEN_OUTPUT_FIELDS:
                    errors.append(f"forbidden/Python-owned field {k!r} at {path}")
                _scan_dead_fields(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _scan_dead_fields(item, f"{path}[{i}]")

    _scan_dead_fields(bundle, "assistant")

    run, observations = snapshot_to_observations(snapshot, world)
    player_ids = [p["id"] for p in snapshot["players"]]
    canonical_objects = {facts.canonical_object(o) for o in world.valid_object_ids}

    # 1. Validate GoalSpecProposal + GoalSpec against live goal_spec.validate_goal_spec
    try:
        gs_prop = goal_spec.GoalSpecProposal.model_validate(bundle["goal_spec"], context={"game": world.profile})
    except ValidationError as exc:
        errors.append(f"GoalSpecProposal validation failed: {planner.rejection(exc)}")
        return False, errors, hallucinated

    full_spec_payload = {
        "goal_text": snapshot["goal"],
        **gs_prop.model_dump(),
        "revision": 1,
        "compiled_at": 0.0,
        "baselines_bound": False,
        "operator_notes": [],
    }
    try:
        validated_spec = goal_spec.validate_goal_spec(full_spec_payload, run, world.catalog, world.profile)
    except (goal_spec.GoalSpecError, ValidationError, ValueError) as exc:
        errors.append(f"validate_goal_spec failed: {exc}")
        return False, errors, hallucinated

    spec_dict = goal_spec.bind_goal_baselines(validated_spec.model_dump(), observations, world.profile)
    for pred in bundle["goal_spec"].get("predicates") or []:
        _check_catalog_check(pred, world, f"goal_spec.predicates[{pred.get('id')}]", errors, hallucinated, canonical_objects)
    for xfer in bundle["goal_spec"].get("transfers") or []:
        if xfer.get("item_id") not in world.valid_item_ids:
            errors.append(f"goal_spec.transfers[{xfer.get('id')}]: hallucinated item_id {xfer.get('item_id')!r}")
            hallucinated.append(f"item:{xfer.get('item_id')}")

    # 2. Validate TaskPlanProposal + apply_task_plan onto real GoalDAG
    try:
        tp_prop = planner.TaskPlanProposal.model_validate(bundle["task_plan"], context={"game": world.profile})
    except ValidationError as exc:
        errors.append(f"TaskPlanProposal validation failed: {planner.rejection(exc)}")
        return False, errors, hallucinated
    if tp_prop.mode != "plan":
        errors.append(f"task_plan.mode must be 'plan', got {tp_prop.mode!r}")
    if tp_prop.update_tasks or tp_prop.retire_task_ids:
        errors.append("initial task_plan must have empty update_tasks and retire_task_ids")

    for task in bundle["task_plan"].get("add_tasks") or []:
        _check_catalog_check(task["completion"], world, f"task_plan.add_tasks[{task.get('id')}]", errors, hallucinated, canonical_objects)
        _check_gate_task(task, world, errors, hallucinated)
        skey = task.get("station_key") or ""
        if skey and facts.canonical_object(skey) not in canonical_objects:
            errors.append(f"task_plan.add_tasks[{task.get('id')}]: hallucinated station_key {skey!r}")
            hallucinated.append(f"station:{skey}")

    players_cfg = run["plan"]["players"]
    is_solo = len(players_cfg) <= 1
    init_dag = agenda.init_goal_dag(spec_dict, players_cfg, solo=is_solo, observations=observations, game=world.profile)
    try:
        built_dag = agenda.apply_task_plan(
            init_dag,
            tp_prop,
            game=world.profile,
            brain_claims=world.claims,
            catalog=world.catalog,
            observations=observations,
        )
    except (ValidationError, ValueError) as exc:
        errors.append(f"apply_task_plan failed: {exc}")
        return False, errors, hallucinated

    _check_topological_and_prereqs(snapshot, spec_dict, bundle["task_plan"], built_dag, world, errors, is_solo=is_solo)

    # 3. Validate every stage_plan against PlanningDecision + agenda.apply_subtree
    stage_plans = bundle.get("stage_plans")
    if not isinstance(stage_plans, dict):
        errors.append("stage_plans must be a JSON object mapping stage_id -> PlanningDecision")
        return False, errors, hallucinated

    top_children = set(built_dag["nodes"]["root"]["children"])
    for stage_id, raw_dec in stage_plans.items():
        if stage_id not in top_children:
            errors.append(f"stage_plans[{stage_id!r}]: not a top-level task/transfer node in GoalDAG")
            continue
        if not isinstance(raw_dec, dict):
            errors.append(f"stage_plans[{stage_id!r}]: must be an object")
            continue
        _check_action_steps(raw_dec.get("steps") or [], world, f"stage_plans[{stage_id}]", errors, hallucinated, canonical_objects)
        for sg in raw_dec.get("subgoals") or []:
            if isinstance(sg, dict):
                if isinstance(sg.get("completion"), dict):
                    _check_catalog_check(sg["completion"], world, f"stage_plans[{stage_id}].subgoals[{sg.get('key')}]", errors, hallucinated, canonical_objects)
                _check_action_steps(sg.get("steps") or [], world, f"stage_plans[{stage_id}].subgoals[{sg.get('key')}]", errors, hallucinated, canonical_objects)
        _check_craft_buttons(stage_id, raw_dec, errors)
        _check_container_panels(stage_id, raw_dec, errors)
        try:
            validated_dec = planner.PlanningDecision.model_validate(raw_dec, context={"game": world.profile})
        except ValidationError as exc:
            errors.append(f"stage_plans[{stage_id!r}] PlanningDecision invalid: {planner.rejection(exc)}")
            continue
        if validated_dec.mode == "blocked":
            errors.append(f"stage_plans[{stage_id!r}] cannot use mode='blocked' in an initial plan bundle")
            continue
        if validated_dec.retire_current:
            errors.append(f"stage_plans[{stage_id!r}] cannot set retire_current=true in an initial plan bundle")
            continue

        # Test applying the subtree onto a claimed copy of built_dag
        test_dag = copy.deepcopy(built_dag)
        node = test_dag["nodes"][stage_id]
        owner = node.get("assigned_to") or player_ids[0]
        if owner not in observations:
            owner = player_ids[0]
        node["status"] = "claimed"
        node["claimed_by"] = owner
        test_dag["player_stages"][owner] = stage_id
        test_dag["player_cursors"][owner] = stage_id
        try:
            agenda.apply_subtree(test_dag, stage_id, owner, validated_dec, world.profile)
        except (ValidationError, ValueError) as exc:
            errors.append(f"stage_plans[{stage_id!r}] apply_subtree failed: {exc}")

    _check_all_bridges(snapshot, built_dag, stage_plans, world, errors)
    _check_pre_satisfied_and_cumulative(snapshot, observations, bundle["task_plan"], built_dag, stage_plans, world, errors)

    return (len(errors) == 0), errors, hallucinated


def validate_bundle(snapshot: dict, bundle: dict | None, world: AgronautsWorld) -> tuple[bool, list[str], list[str]]:
    """Validate a `(snapshot, bundle_or_None)` pair directly against live ASHAD schemas and catalog."""
    return validate_example(make_chat_record(snapshot, bundle), world)


def classify_escalation_goal(snapshot: dict) -> str:
    """Classify an escalation snapshot into its `escalate:<subtype>` holdout family."""
    goal = str(snapshot.get("goal") or "").casefold()
    pcount = int(snapshot.get("player_count") or 1)
    world_state = snapshot.get("world") or {}
    if pcount == 1 and re.search(r"\b(player[\s_-]*2|both players|teammate|partner|co-?op|each player)\b", goal):
        return "player_mismatch"
    if any(
        tok in goal
        for tok in (
            "iron pickaxe", "copper", "steel", "windmill", "chocolate cake", "pumpkin", "bamboo",
            "leather backpack", "golden salmon", "diamond", "iron_ore", "nuclear", "cobalt",
            "space_cow", "mana_potion", "enchant", "mars", "obsidian", "titanium", "laser",
            "emerald", "ruby", "anvil", "lantern", "helmet", "chestplate", "sword",
        )
    ):
        return "unknown_item"
    if "quota" in goal or "moar_kiosk" in goal:
        return "invalid_quota_delivery"
    if "without building" in goal or "without using or crafting a bridge" in goal:
        return "contradictory_constraint"
    if "quest" in goal:
        return "impossible_quest"
    rmap = snapshot.get("resource_map") or {}
    if "without selling" in goal or "without gathering or selling" in goal or (
        int(world_state.get("money") or 0) == 0
        and int(world_state.get("island_tokens") or 0) == 0
        and ("buy " in goal or "purchase " in goal or "cross over to island" in goal or "unlock island" in goal)
    ):
        return "insufficient_funds_or_locked_island"
    if not rmap:
        return "depleted_world"
    if any(
        isinstance(v, dict) and v.get("0,0", 0) == 0 and any(c > 0 for k, c in v.items() if k != "0,0")
        for v in rmap.values()
    ):
        return "no_bridge_crossing"
    if (
        "without unlocking" in goal
        or "locked" in goal
        or (world_state.get("unlocked_islands") == ["0,0"] and not world_state.get("unlocked_recipes") and int(world_state.get("money") or 0) == 0 and int(world_state.get("island_tokens") or 0) == 0 and ("craft " in goal or "make " in goal))
    ):
        return "locked_recipe"
    return "ambiguous_goal"


def extract_holdout_groups(record: dict, world: AgronautsWorld | None = None) -> set[str]:
    """Derive normalized target-family holdout groups from a chat-messages record (zero train/val leakage)."""
    msgs = record.get("messages") or []
    if len(msgs) != 3:
        return set()
    try:
        snapshot = json.loads(msgs[1]["content"])
    except (ValueError, TypeError):
        return set()
    asst = str(msgs[2].get("content") or "").strip()
    if asst == ESCALATE_TOKEN:
        return {f"escalate:{classify_escalation_goal(snapshot)}"}
    try:
        bundle = json.loads(asst)
    except (ValueError, TypeError):
        return set()

    seed_to_crop: dict[str, str] = {}
    sap_to_fruit: dict[str, str] = {}
    if world is not None:
        seed_to_crop = {info["seed"]: crop_id for crop_id, info in world.crops_by_output.items()}
        sap_to_fruit = {info["sapling"]: fruit for fruit, info in world.saplings_by_fruit.items()}

    groups: set[str] = set()
    gs = bundle.get("goal_spec") or {}
    preds = gs.get("predicates") or []
    for pred in preds:
        args = {a.get("name"): a.get("value") for a in (pred.get("args") or []) if isinstance(a, dict)}
        for key in ("item_id", "object", "plant_id", "recipe_id", "quest_id", "island"):
            val = args.get(key)
            if val and str(val) != "any":
                sval = str(val)
                if key == "plant_id":
                    if world is not None:
                        sval = seed_to_crop.get(sval, sap_to_fruit.get(sval, sval))
                    elif sval.endswith("_seed"):
                        sval = sval[: -len("_seed")]
                    elif sval.endswith("_sapling"):
                        sval = sval[: -len("_sapling")]
                groups.add(sval)
                break
        else:
            if pred.get("fact"):
                groups.add(str(pred["fact"]))

    if not preds:
        for xfer in gs.get("transfers") or []:
            if xfer.get("item_id"):
                groups.add(str(xfer["item_id"]))
    return groups
