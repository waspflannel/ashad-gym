"""Inference-aligned prompt/target contract and deterministic ASHAD schema validator for Model #1."""
from __future__ import annotations

from collections import defaultdict
import copy
import hashlib
import json
import math
import re
from typing import Any

from pydantic import BaseModel, ValidationError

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
    "drop", "use_item", "exit_menu", "inventory", "tablet", "skip_cutscene",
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
EXPLICIT_BUY_GOAL_RE = re.compile(
    r"\b(buy|purchase|shop|store|from\s+(?:moar|ruberry|don|serpent|tock|trade))\b",
    re.IGNORECASE,
)
INVALID_CRAFT_STATIONS = frozenset({
    "rocket_ship", "moar_npc", "moar_station", "moar_kiosk",
    "player", "base_furnace", "base_oven", "station_oven", "station",
})
COMPACT_BUNDLE_MAX_CHARS = 12_500
COMPACT_BUNDLE_MAX_TASKS = 30
EXPLICIT_GATHER_GOAL_RE = re.compile(
    r"\b(chop|mine|gather\s+from|harvest\s+from|dig)\b",
    re.IGNORECASE,
)
UI_OPEN_CONTROLS = frozenset({"interact", "inventory", "tablet"})
UI_ACT_CONTROLS = frozenset({"ui_click", "ui_text", "ui_accept"})


def snapshot_dedup_key(snapshot: dict) -> str:
    """Canonical SHA-256 hash of a snapshot (including whitespace/case-normalized goal)."""
    norm_goal = re.sub(r"\s+", " ", str(snapshot.get("goal") or "").strip().casefold())
    snap_copy = {**snapshot, "goal": norm_goal}
    raw = json.dumps(snap_copy, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _drop_model_defaults(data: dict, model_cls: type[BaseModel]) -> dict:
    """Drop keys whose value equals the vendored Pydantic model's exact default.

    Inspects `model_cls.model_fields` directly so required fields (such as `ActionStep`
    or `PlannedGoal` fields with no schema default) are never dropped, and never strips
    `FORBIDDEN_OUTPUT_FIELDS` so validators always see them if emitted.
    """
    out = dict(data)
    for name, field in model_cls.model_fields.items():
        if field.is_required() or name not in out or name in FORBIDDEN_OUTPUT_FIELDS:
            continue
        default_val = field.default_factory() if field.default_factory is not None else field.default
        val = out[name]
        if type(val) is type(default_val) and val == default_val:
            out.pop(name)
    return out


def _compact_check(chk: dict) -> dict:
    out = _drop_model_defaults(chk, agenda.Check)
    if isinstance(out.get("args"), list):
        out["args"] = [_drop_model_defaults(a, agenda.Arg) if isinstance(a, dict) else a for a in out["args"]]
    return out


def _compact_action_step(step: dict) -> dict:
    return _drop_model_defaults(step, agenda.ActionStep)


def _compact_planned_goal(sg: dict) -> dict:
    out = dict(sg)
    if isinstance(out.get("completion"), dict):
        out["completion"] = _compact_check(out["completion"])
    if isinstance(out.get("steps"), list):
        out["steps"] = [_compact_action_step(st) if isinstance(st, dict) else st for st in out["steps"]]
    return _drop_model_defaults(out, agenda.PlannedGoal)


def _compact_planning_decision(dec: dict) -> dict:
    out = dict(dec)
    if isinstance(out.get("steps"), list):
        out["steps"] = [_compact_action_step(st) if isinstance(st, dict) else st for st in out["steps"]]
    if isinstance(out.get("subgoals"), list):
        out["subgoals"] = [_compact_planned_goal(sg) if isinstance(sg, dict) else sg for sg in out["subgoals"]]
    if isinstance(out.get("questions"), list):
        out["questions"] = [_drop_model_defaults(q, agenda.Question) if isinstance(q, dict) else q for q in out["questions"]]
    if isinstance(out.get("note"), dict):
        out["note"] = _drop_model_defaults(out["note"], planner.NoteUpdate)
    return _drop_model_defaults(out, planner.PlanningDecision)


def compact_bundle(bundle: dict) -> dict:
    """Drop default-valued fields from a Model 1 plan bundle where the vendored ASHAD schema restores them identically."""
    if not isinstance(bundle, dict) or set(bundle.keys()) != ALLOWED_BUNDLE_KEYS:
        return bundle
    if (
        not isinstance(bundle.get("goal_spec"), dict)
        or not isinstance(bundle.get("task_plan"), dict)
        or not isinstance(bundle.get("stage_plans"), dict)
    ):
        return bundle

    gs = dict(bundle["goal_spec"])
    if isinstance(gs.get("predicates"), list):
        preds = []
        for p in gs["predicates"]:
            if isinstance(p, dict):
                p2 = dict(p)
                if isinstance(p2.get("args"), list):
                    p2["args"] = [_drop_model_defaults(a, agenda.Arg) if isinstance(a, dict) else a for a in p2["args"]]
                preds.append(_drop_model_defaults(p2, goal_spec.GoalPredicate))
            else:
                preds.append(p)
        gs["predicates"] = preds
    if isinstance(gs.get("transfers"), list):
        gs["transfers"] = [
            _drop_model_defaults(x, goal_spec.TransferRequirement) if isinstance(x, dict) else x
            for x in gs["transfers"]
        ]
    gs = _drop_model_defaults(gs, goal_spec.GoalSpecProposal)

    tp = dict(bundle["task_plan"])
    if isinstance(tp.get("add_tasks"), list):
        tasks = []
        for t in tp["add_tasks"]:
            if isinstance(t, dict):
                t2 = dict(t)
                if isinstance(t2.get("completion"), dict):
                    t2["completion"] = _compact_check(t2["completion"])
                tasks.append(_drop_model_defaults(t2, planner.TaskAddition))
            else:
                tasks.append(t)
        tp["add_tasks"] = tasks
    if isinstance(tp.get("update_tasks"), list):
        updates = []
        for u in tp["update_tasks"]:
            if isinstance(u, dict):
                u2 = dict(u)
                if isinstance(u2.get("completion"), dict):
                    u2["completion"] = _compact_check(u2["completion"])
                updates.append(_drop_model_defaults(u2, planner.TaskUpdate))
            else:
                updates.append(u)
        tp["update_tasks"] = updates
    if isinstance(tp.get("link_transfer_prereqs"), list):
        tp["link_transfer_prereqs"] = [
            _drop_model_defaults(lk, planner.TransferPrereqLink) if isinstance(lk, dict) else lk
            for lk in tp["link_transfer_prereqs"]
        ]
    tp = _drop_model_defaults(tp, planner.TaskPlanProposal)

    sp = {
        sid: (_compact_planning_decision(dec) if isinstance(dec, dict) else dec)
        for sid, dec in (bundle.get("stage_plans") or {}).items()
    }
    return {"goal_spec": gs, "task_plan": tp, "stage_plans": sp}


def verify_compaction_roundtrip(bundle: dict, world: AgronautsWorld) -> dict:
    """Compact `bundle` and prove vendored ASHAD schemas parse both forms to identical objects."""
    ctx = {"game": world.profile}
    orig_gs = goal_spec.GoalSpecProposal.model_validate(bundle["goal_spec"], context=ctx)
    orig_tp = planner.TaskPlanProposal.model_validate(bundle["task_plan"], context=ctx)
    orig_sp = {
        sid: planner.PlanningDecision.model_validate(dec, context=ctx)
        for sid, dec in bundle["stage_plans"].items()
    }

    comp = compact_bundle(bundle)
    comp_gs = goal_spec.GoalSpecProposal.model_validate(comp["goal_spec"], context=ctx)
    comp_tp = planner.TaskPlanProposal.model_validate(comp["task_plan"], context=ctx)
    comp_sp = {
        sid: planner.PlanningDecision.model_validate(dec, context=ctx)
        for sid, dec in comp["stage_plans"].items()
    }

    if orig_gs != comp_gs or orig_gs.model_dump() != comp_gs.model_dump():
        raise ValueError("Compacted goal_spec did not round-trip identically")
    if orig_tp != comp_tp or orig_tp.model_dump() != comp_tp.model_dump():
        raise ValueError("Compacted task_plan did not round-trip identically")
    if orig_sp != comp_sp or {k: v.model_dump() for k, v in orig_sp.items()} != {k: v.model_dump() for k, v in comp_sp.items()}:
        raise ValueError("Compacted stage_plans did not round-trip identically")
    if compact_bundle(comp) != comp:
        raise ValueError("compact_bundle is not idempotent")
    return comp


def make_chat_record(snapshot: dict, bundle: dict | None, *, compact: bool = True) -> dict:
    """Standard Qwen3 LoRA chat-messages training row (assistant-only loss masking ready)."""
    user_content = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"), sort_keys=False)
    if bundle is None:
        assistant_content = ESCALATE_TOKEN
    else:
        payload = compact_bundle(bundle) if compact else bundle
        assistant_content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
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
    quota = world_state.get("quota") or {}
    unlocked_perks = {pk: True for pk in world_state.get("unlocked_perks") or []}
    unlocked_buildings = {b: True for b in world_state.get("unlocked_buildings") or []}
    reputation = {str(k): int(v) for k, v in (world_state.get("reputation") or {}).items()}
    island_ransom = {str(k): int(v) for k, v in (world_state.get("island_ransom") or {}).items()}
    skill_points = {str(k): int(v) for k, v in (world_state.get("skill_points") or {}).items()}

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
            "inputs": ["move_up", "move_down", "move_left", "move_right", "interact", "use_item", "drop", "exit_menu", "inventory", "tablet", "skip_cutscene"],
            "input_roles": {"drop": "drop", "interact": "interact", "use_item": "use_item", "exit_menu": "exit_menu", "skip_cutscene": "skip_cutscene"},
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
                        "quota": "complete",
                        "world": "complete",
                        "screen_entities": "complete",
                    },
                    "world_ready": True,
                    "player_can_act": True,
                    "world_lost": bool(world_state.get("world_lost", False)),
                    "kiosk_unlocked": bool(p.get("kiosk_unlocked", False)),
                    "onboarding_step": str(p.get("onboarding_step") or ("done" if "0,-1" in unlocked_set else "waiting_for_launch")),
                    "player_class": str(p.get("player_class") or "merchant"),
                    "player_energy": int(p.get("energy") if p.get("energy") is not None else 1000),
                    "player_max_energy": 1000,
                    "difficulty": str(world_state.get("difficulty") or "easy"),
                    "demo_phase": str(world_state.get("demo_phase") or "not_started"),
                    "demo_handler": str(world_state.get("demo_handler") or ""),
                    "vote_cast": bool(world_state.get("demo_handler")),
                    "world_hp": int(world_state.get("world_hp") or 0),
                    "world_max_hp": int(world_state.get("world_max_hp") or 0),
                    "world_hp_enabled": bool(world_state.get("world_hp_enabled", False)),
                    "npc_reputation": reputation,
                    "island_ransom": island_ransom,
                    "ransom_total_owed": int(world_state.get("ransom_total_owed") or sum(island_ransom.values())),
                    "salesman_island": str(world_state.get("salesman_island") or ""),
                    "skill_points": skill_points,
                    "perk_unlocked": unlocked_perks,
                    "building_unlocked": unlocked_buildings,
                    "quota_phase": str(quota.get("phase") or "none"),
                    "quota_complete": bool(quota.get("complete", False)),
                    "ship_available": bool(quota.get("ship_available", True)),
                    "quota_time_left": int(quota.get("time_left") or 0),
                    "quota_ultimatum": str(quota.get("ultimatum") or ""),
                    "quota_required": {str(k): int(v) for k, v in (quota.get("required") or {}).items()},
                    "quota_submitted": {str(k): int(v) for k, v in (quota.get("submitted") or {}).items()},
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


def _check_collapsed_ui_subgoals(stage_id: str, raw_dec: dict, errors: list[str]) -> None:
    """[SP-04] Reject collapsed UI subgoals (open/select/act/wait/close or use_tile+exit_menu in one leaf)."""
    leaves: list[tuple[str, list[dict]]] = []
    top_steps = [st for st in (raw_dec.get("steps") or []) if isinstance(st, dict)]
    if top_steps:
        leaves.append((f"stage_plans[{stage_id}].steps", top_steps))
    for sg in raw_dec.get("subgoals") or []:
        if isinstance(sg, dict):
            sg_steps = [st for st in (sg.get("steps") or []) if isinstance(st, dict)]
            if sg_steps:
                leaves.append((f"stage_plans[{stage_id}].subgoals[{sg.get('key')}]", sg_steps))

    for loc, steps in leaves:
        ctrls = [str(st.get("control") or "").strip() for st in steps]
        cset = set(ctrls)
        tgts = [str(st.get("targets") or "").casefold() for st in steps]

        if "use_tile" in cset and "exit_menu" in cset:
            errors.append(
                f"[SP-04] {loc}: do not mix use_tile placement with exit_menu in one subgoal; "
                "put exit_menu in its own closing subgoal"
            )
        open_hit = sorted(cset & UI_OPEN_CONTROLS)
        act_hit = sorted(cset & UI_ACT_CONTROLS)
        if open_hit and "exit_menu" in cset:
            errors.append(
                f"[SP-04] {loc}: do not collapse opening a window ({'/'.join(open_hit)}) and closing it "
                "(exit_menu) into one subgoal"
            )
        if "interact" in cset and (act_hit or "wait" in cset):
            mixed = [*act_hit, *(["wait"] if "wait" in cset else [])]
            errors.append(
                f"[SP-04] {loc}: do not collapse opening a window (interact) with {'/'.join(mixed)} into one subgoal"
            )
        if act_hit and "exit_menu" in cset:
            errors.append(
                f"[SP-04] {loc}: do not collapse UI actions ({'/'.join(act_hit)}) with exit_menu into one subgoal; "
                "put exit_menu in its own closing subgoal"
            )
        if "wait" in cset and "exit_menu" in cset:
            errors.append(
                f"[SP-04] {loc}: do not collapse wait with exit_menu into one subgoal; "
                "put exit_menu in its own closing subgoal"
            )
        ui_hit = sorted(cset & ({"interact", "exit_menu"} | UI_ACT_CONTROLS))
        if "move_to" in cset and ui_hit:
            errors.append(
                f"[SP-04] {loc}: do not collapse move_to (reach) with {'/'.join(ui_hit)} into one subgoal"
            )
        has_stock = any("panel=stock" in t for t in tgts)
        has_confirm = any(re.search(r"\bcontrol=['\"]?confirmbutton(?=['\"\s]|$)", t) for t in tgts)
        if has_stock and has_confirm:
            errors.append(
                f"[SP-04] {loc}: do not collapse shop fill-offer (panel=stock) and confirmbutton into one subgoal; "
                "fill the offer (checked by ui_number(npcworthlabel)) first, then confirm in the next subgoal"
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
    *,
    effective_owner: dict[str, str] | None = None,
) -> None:
    """Reject tasks/subgoals whose completion is already true before running or non-cumulative with an ancestor."""
    nodes = built_dag["nodes"]
    anc_map = _dag_ancestors(built_dag)
    add_tasks = proposal_dict.get("add_tasks") or []
    owners = effective_owner or {}

    # 1. Top-level tasks with no dependencies must not already evaluate True in the snapshot.
    for task in add_tasks:
        if task.get("depends_on"):
            continue
        tid = task.get("id") or ""
        owner = owners.get(tid) or ""
        check_obs = [observations[owner]] if owner and owner in observations else list(observations.values())
        if any(agenda.measure(task["completion"], obs)[0] for obs in check_obs):
            errors.append(
                f"task_plan.add_tasks[{tid}]: completion {task['completion']['fact']} is already true in snapshot"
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
        owner = owners.get(stage_id) or snode.get("assigned_to") or ""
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
    *,
    effective_owner: dict[str, str] | None = None,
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

    owners = effective_owner or {}
    for sid in topo_order:
        node = nodes.get(sid) or {}
        owner = owners.get(sid) or node.get("assigned_to") or ""
        pinfo = next((p for p in players if p["id"] == owner), None)
        ancs = anc_map.get(sid, set())

        bridged: set[frozenset[str]] = set()
        for aid in ancs:
            bridged |= stage_bridged.get(aid, set())

        def _same_actor_set() -> set[str]:
            if len(players) <= 1:
                return set(ancs)
            if not owner:
                return {aid for aid in ancs if not (owners.get(aid) or (nodes.get(aid) or {}).get("assigned_to"))}
            res = {aid for aid in ancs if (owners.get(aid) or (nodes.get(aid) or {}).get("assigned_to")) == owner}
            stack = [sid, *res]
            seen_walk: set[str] = set()
            while stack:
                cur_id = stack.pop()
                for dep in (nodes.get(cur_id) or {}).get("depends_on") or []:
                    if dep in seen_walk or dep not in nodes:
                        continue
                    seen_walk.add(dep)
                    dep_owner = owners.get(dep) or (nodes[dep].get("assigned_to") or "")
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


def _topo_stages(built_dag: dict, proposal_dict: dict | None = None, stage_plans: dict | None = None) -> list[str]:
    """Return executable top-level DAG stage IDs in topological order.

    In solo mode, `init_goal_dag` seeds `stage_<pred_id>` nodes that remain pending as goal shadows
    even when `add_tasks` supplies the real execution tasks; exclude unreferenced shadow nodes.
    """
    nodes = built_dag["nodes"]
    top_order = list(nodes["root"].get("children") or [])
    seen: set[str] = set()
    ordered: list[str] = []

    def _visit(nid: str) -> None:
        if nid in seen or nid not in nodes or nid == "root":
            return
        seen.add(nid)
        for dep in (nodes[nid].get("depends_on") or []):
            _visit(dep)
        ordered.append(nid)

    for sid in top_order:
        _visit(sid)

    has_add_tasks = bool((proposal_dict or {}).get("add_tasks"))
    referenced_deps = {
        dep
        for nid in ordered
        for dep in ((nodes.get(nid) or {}).get("depends_on") or [])
    }
    sp = stage_plans or {}
    out: list[str] = []
    for sid in ordered:
        node = nodes.get(sid) or {}
        if node.get("status") == "retired":
            continue
        if has_add_tasks and sid.startswith("stage_") and sid not in sp and sid not in referenced_deps:
            continue
        out.append(sid)
    return out


def _is_gather_stage_for_item(
    sid: str,
    node: dict,
    iid: str,
    stage_plans: dict,
    anc_map: dict[str, set[str]],
    nodes: dict[str, dict],
) -> bool:
    """Return True if `node` acquires `iid` by natural gathering (not craft/mill/shop/container/farm/transfer)."""
    if node.get("station_key"):
        return False
    sp = stage_plans.get(sid)
    if isinstance(sp, dict):
        steps = [st for _, st, _ in _stage_steps_in_order(sp, sid)]
        for st in steps:
            tgts = str(st.get("targets") or "")
            if any(
                tok in tgts
                for tok in ("panel=stock", "panel=container", "panel=recipes", "kind=crop", "kind=sapling", "kind=ground_item")
            ):
                return False
    obj = str(node.get("objective") or "").casefold()
    if any(
        v in obj
        for v in ("buy ", "purchase ", "craft ", "mill ", "farm ", "harvest ", "withdraw ", "take ", "rocket_ship", "chest")
    ):
        return False
    for aid in anc_map.get(sid, ()):
        anode = nodes.get(aid) or {}
        if anode.get("kind") == "transfer_take" and (anode.get("transfer") or {}).get("item_id") == iid:
            return False
    return True


def _collect_plan_ledger(
    snapshot: dict,
    spec_dict: dict,
    proposal_dict: dict,
    built_dag: dict,
    stage_plans: dict,
    world: AgronautsWorld,
) -> dict[str, Any]:
    """Build one shared accounting ledger of holdings, containers, island positions, crafts, buys, sales, and crops."""
    nodes = built_dag["nodes"]
    anc_map = _dag_ancestors(built_dag)
    topo = _topo_stages(built_dag, proposal_dict, stage_plans)
    players = snapshot["players"]
    all_start_islands = {str(p.get("island") or "0,0") for p in players}

    # Starting inventory (including hotbar items) and container stock
    init_held_by_player: dict[str, dict[str, int]] = {}
    init_held_total: dict[str, int] = defaultdict(int)
    for p in players:
        inv = {str(k): int(v) for k, v in (p.get("inventory") or {}).items() if int(v) > 0}
        for hb in p.get("hotbar") or []:
            if hb and inv.get(hb, 0) <= 0:
                inv[hb] = 1
        init_held_by_player[p["id"]] = inv
        for k, v in inv.items():
            init_held_total[k] += v

    init_cont: dict[str, int] = defaultdict(int)
    for items in (snapshot["world"].get("containers") or {}).values():
        if isinstance(items, dict):
            for k, v in items.items():
                if int(v) > 0:
                    init_cont[str(k)] += int(v)

    # Per-island natural resource yields from resource_map
    avail_by_island: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for sc, by_isl in (snapshot.get("resource_map") or {}).items():
        drops = (world.natural_resource_scenes.get(sc) or {}).get("drops") or {}
        if not isinstance(by_isl, dict):
            continue
        for isl, cnt in by_isl.items():
            if int(cnt) <= 0:
                continue
            for iid, qty in drops.items():
                avail_by_island[str(isl)][iid] += int(cnt) * int(qty)

    # Infer single-player ownership for unassigned inventory/position stages when DAG/GoalSpec uniquely pins an actor
    dependents: dict[str, list[str]] = defaultdict(list)
    for sid in topo:
        for dep in (nodes[sid].get("depends_on") or []):
            if dep in nodes:
                dependents[dep].append(sid)

    effective_owner: dict[str, str] = {sid: (nodes[sid].get("assigned_to") or "") for sid in topo}
    if len(players) == 1:
        only_pid = players[0]["id"]
        for sid in topo:
            if not effective_owner[sid]:
                effective_owner[sid] = only_pid
    elif len(players) > 1:
        pred_owners_by_key: dict[tuple[str, tuple[tuple[str, Any], ...]], set[str]] = defaultdict(set)
        for pred in spec_dict.get("predicates") or []:
            pfact = world.profile.stored(pred.get("fact") or "")
            pargs = tuple(sorted(facts.args_of(pred).items()))
            owner_tag = str(pred.get("player") or "") if pred.get("scope") == "player" else "*"
            pred_owners_by_key[(pfact, pargs)].add(owner_tag)
        received_by_player: set[tuple[str, str]] = {
            (str(x.get("receiver") or ""), str(x.get("item_id") or ""))
            for x in (spec_dict.get("transfers") or [])
            if x.get("receiver") and x.get("item_id")
        }
        for sid in topo:
            if effective_owner[sid] or dependents.get(sid):
                continue
            comp = nodes[sid].get("completion") or {}
            cfact = world.profile.stored(comp.get("fact") or "")
            if cfact not in ("item_count", "player_on_island"):
                continue
            cargs = facts.args_of(comp)
            owners = pred_owners_by_key.get((cfact, tuple(sorted(cargs.items()))), set())
            if len(owners) == 1:
                cand = next(iter(owners))
                if cand and cand != "*":
                    if cfact == "item_count" and (cand, str(cargs.get("item_id") or "")) in received_by_player:
                        continue
                    effective_owner[sid] = cand
        all_player_ids = {p["id"] for p in players}
        for sid in reversed(topo):
            if effective_owner[sid]:
                continue
            node = nodes[sid]
            if node.get("kind") != "stage":
                continue
            comp = node.get("completion") or {}
            cfact = world.profile.stored(comp.get("fact") or "")
            if cfact not in ("item_count", "player_on_island"):
                continue
            if cfact == "player_on_island":
                target_island = str(facts.args_of(comp).get("island") or "")
                same_island_dep_owners = {
                    effective_owner[d]
                    for d in dependents.get(sid) or ()
                    if d in effective_owner
                    and effective_owner[d]
                    and world.profile.stored((nodes[d].get("completion") or {}).get("fact") or "") == "player_on_island"
                    and str(facts.args_of(nodes[d].get("completion") or {}).get("island") or "") == target_island
                }
                if same_island_dep_owners:
                    # A dependent crossing to the exact same island belongs to a different player
                    # crossing the permanent bridge placed by `sid`; infer `sid` from its upstream actor.
                    up_owners = {
                        effective_owner[u]
                        for u in (node.get("depends_on") or ())
                        if effective_owner.get(u) and effective_owner[u] not in same_island_dep_owners
                    }
                    if len(up_owners) == 1:
                        effective_owner[sid] = next(iter(up_owners))
                    else:
                        remaining = all_player_ids - same_island_dep_owners
                        if len(remaining) == 1:
                            effective_owner[sid] = next(iter(remaining))
                    continue
            dep_owners = {effective_owner[d] for d in dependents.get(sid) or () if d in effective_owner}
            if len(dep_owners) == 1:
                only_owner = next(iter(dep_owners))
                if only_owner:
                    effective_owner[sid] = only_owner

    # Track per-stage player island positions along topological order
    stage_end_island: dict[str, str | None] = {}
    stage_moved_islands: dict[str, set[str]] = {}
    stage_islands_visited: dict[str, set[str]] = {}
    visited_islands: set[str] = set(all_start_islands)
    for sid in topo:
        node = nodes[sid]
        owner = effective_owner.get(sid) or ""
        pinfo = next((p for p in players if p["id"] == owner), None)
        ancs = anc_map.get(sid, set())
        if len(players) <= 1:
            actor_ancs = set(ancs)
        elif not owner:
            actor_ancs = {aid for aid in ancs if not effective_owner.get(aid)}
        else:
            actor_ancs = {aid for aid in ancs if effective_owner.get(aid) in (owner, "")}

        cur: str | None = (
            str(pinfo.get("island") or "0,0")
            if pinfo
            else (next(iter(all_start_islands)) if len(all_start_islands) == 1 else None)
        )
        # Include this actor's starting island(s) plus islands reached along bridged ancestor crossings (never leaking another player's start).
        here: set[str] = {cur} if cur else set(all_start_islands)
        for aid in topo:
            if aid in actor_ancs:
                if stage_end_island.get(aid) and effective_owner.get(aid) == owner:
                    cur = stage_end_island[aid]
                here |= stage_moved_islands.get(aid, set())
        if cur:
            here.add(cur)

        moved_here: set[str] = set()
        raw_dec = stage_plans.get(sid)
        if isinstance(raw_dec, dict):
            for _, st, _ in _stage_steps_in_order(raw_dec, sid):
                tgts = str(st.get("targets") or "")
                if st.get("control") == "move_to" and "kind=zone" in tgts:
                    m = ZONE_ISLAND_RE.search(tgts)
                    if m:
                        cur = m.group(1)
                        here.add(cur)
                        moved_here.add(cur)
        comp = node.get("completion") or {}
        if world.profile.stored(comp.get("fact") or "") == "player_on_island" and comp.get("value") is True:
            isl = facts.args_of(comp).get("island")
            if isl:
                cur = str(isl)
                here.add(cur)
                moved_here.add(cur)

        stage_end_island[sid] = cur
        stage_moved_islands[sid] = moved_here
        stage_islands_visited[sid] = here
        visited_islands |= here

    # Scan stage_plans for buys, withdrawals, sales, and farm plantings
    shop_npcs = {str(shop.get("npc") or "") for shop in (world.catalog.get("shops") or []) if shop.get("npc")}

    # Track container items already satisfying a delivered_to predicate/task on that container (must not be withdrawn)
    delivered_target_by_container: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for pred in spec_dict.get("predicates") or []:
        if world.profile.stored(pred.get("fact") or "") == "delivered_to" and pred.get("op") in (">=", "==") and type(pred.get("value")) is int:
            pargs = facts.args_of(pred)
            tgt = str(pargs.get("target") or "")
            iid = str(pargs.get("item_id") or "")
            if tgt and iid:
                val = int(pred["value"]) + (int(pred.get("baseline_value") or 0) if pred.get("baseline_relative") else 0)
                delivered_target_by_container[tgt][iid] = max(delivered_target_by_container[tgt][iid], val)
    for sid in topo:
        comp = (nodes[sid].get("completion") or {})
        if world.profile.stored(comp.get("fact") or "") == "delivered_to" and comp.get("op") in (">=", "==") and type(comp.get("value")) is int:
            cargs = facts.args_of(comp)
            tgt = str(cargs.get("target") or "")
            iid = str(cargs.get("item_id") or "")
            if tgt and iid:
                delivered_target_by_container[tgt][iid] = max(delivered_target_by_container[tgt][iid], int(comp["value"]))

    init_cont_usable: dict[str, int] = defaultdict(int)
    delivery_need_delta: dict[str, int] = defaultdict(int)
    raw_containers = snapshot["world"].get("containers") or {}
    for cname, items in raw_containers.items():
        if isinstance(items, dict):
            for k, v in items.items():
                cnt = int(v)
                if cnt <= 0:
                    continue
                reserved_for_delivery = min(cnt, delivered_target_by_container.get(str(cname), {}).get(str(k), 0))
                if cnt > reserved_for_delivery:
                    init_cont_usable[str(k)] += cnt - reserved_for_delivery
    for tgt, by_item in delivered_target_by_container.items():
        already_map = raw_containers.get(tgt) if isinstance(raw_containers.get(tgt), dict) else {}
        for iid, target_val in by_item.items():
            already_cnt = int(already_map.get(iid, 0))
            if target_val > already_cnt:
                delivery_need_delta[iid] += target_val - already_cnt

    bought: dict[str, int] = defaultdict(int)
    bought_by_stage: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    withdrawn: dict[str, int] = defaultdict(int)
    withdrawn_by_stage: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    stage_buy_costs: dict[str, int] = defaultdict(int)
    sales_from_labels = 0
    sales_from_clicks = 0
    max_money_target = int(snapshot["world"].get("money") or 0)

    farm = snapshot["world"].get("farm") or {}
    init_farm_planted: dict[str, int] = defaultdict(int)
    for fkey in ("crops_planted", "crops_watered", "crops_harvestable"):
        for pid, cnt in (farm.get(fkey) or {}).items():
            init_farm_planted[str(pid)] = max(init_farm_planted[str(pid)], int(cnt))
    planted_max: dict[str, int] = dict(init_farm_planted)
    # Track wave-level plantings per stage so sequential harvest-then-replant waves sum accurately
    # without double-counting parallel branches that observe the same planted tiles.
    stage_planted_peak: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    stage_harvested_seeds: dict[str, set[str]] = defaultdict(set)

    def _record_farm_check(chk: dict | None, sid: str) -> None:
        if not isinstance(chk, dict):
            return
        fact = world.profile.stored(chk.get("fact") or "")
        if fact in ("crops_planted", "crops_watered", "crops_harvestable") and chk.get("op") in (">=", "==") and type(chk.get("value")) is int:
            pid = str(facts.args_of(chk).get("plant_id") or "")
            if pid:
                val = int(chk["value"])
                if fact == "crops_planted":
                    stage_planted_peak[sid][pid] = max(stage_planted_peak[sid][pid], val)
                planted_max[pid] = max(planted_max.get(pid, 0), val)

    for sid in topo:
        node = nodes[sid]
        comp = node.get("completion") or {}
        _record_farm_check(comp, sid)
        if world.profile.stored(comp.get("fact") or "") == "money" and comp.get("op") in (">=", "==") and type(comp.get("value")) is int:
            max_money_target = max(max_money_target, int(comp["value"]))

        raw_dec = stage_plans.get(sid)
        if not isinstance(raw_dec, dict):
            # Direct same-island `take` stages run without a stage_plans entry (per ASHAD DIRECT_KINDS).
            if (
                node.get("kind") == "stage"
                and not node.get("station_key")
                and world.profile.stored(comp.get("fact") or "") == "item_count"
                and comp.get("op") in (">=", "==")
                and type(comp.get("value")) is int
            ):
                iid = str(facts.args_of(comp).get("item_id") or "")
                obj_low = str(node.get("objective") or "").casefold()
                is_direct_take = (
                    any(tok in obj_low for tok in ("withdraw ", "rocket_ship", "chest"))
                    or ("take " in obj_low and "from " in obj_low)
                )
                if iid and is_direct_take and init_cont_usable.get(iid, 0) > 0:
                    eff_cnt = min(init_cont_usable[iid], max(0, int(comp["value"]) - init_held_total.get(iid, 0)))
                    if eff_cnt > 0:
                        withdrawn[iid] += eff_cnt
                        withdrawn_by_stage[sid][iid] += eff_cnt
            continue
        steps_in_stage = _stage_steps_in_order(raw_dec, sid)
        all_stage_tgts = " ".join(str(st.get("targets") or "") for _, st, _ in steps_in_stage).casefold()
        stage_npcs = {npc for npc in shop_npcs if npc.casefold() in all_stage_tgts}
        dec_lower = json.dumps(raw_dec).casefold()
        is_shop_stage = bool(stage_npcs) or "panel=stock" in all_stage_tgts or "npcworthlabel" in dec_lower or "playerworthlabel" in dec_lower

        click_cost_here = 0
        npc_worth_here = 0
        subgoal_item_targets: dict[str, int] = defaultdict(int)
        for sg in raw_dec.get("subgoals") or []:
            if not isinstance(sg, dict):
                continue
            sc = sg.get("completion") or {}
            _record_farm_check(sc, sid)
            sfact = world.profile.stored(sc.get("fact") or "")
            if sfact == "item_count" and sc.get("op") in (">=", "==") and type(sc.get("value")) is int:
                siid = str(facts.args_of(sc).get("item_id") or "")
                if siid:
                    subgoal_item_targets[siid] = max(subgoal_item_targets[siid], int(sc["value"]))
            if sfact == "money" and sc.get("op") in (">=", "==") and type(sc.get("value")) is int:
                max_money_target = max(max_money_target, int(sc["value"]))
            if sfact == "ui_number" and sc.get("op") in (">=", "==") and type(sc.get("value")) is int:
                ctrl = str(facts.args_of(sc).get("control") or "").casefold()
                if ctrl == "playerworthlabel":
                    sales_from_labels += int(sc["value"])
                elif ctrl == "npcworthlabel":
                    npc_worth_here = max(npc_worth_here, int(sc["value"]))

        for _, st, sg in steps_in_stage:
            if st.get("control") != "ui_click":
                continue
            tgts = str(st.get("targets") or "")
            m = re.search(r"\bitem_id=([a-z0-9_]+)", tgts)
            if not m:
                continue
            iid = m.group(1)
            raw_cnt = int(st.get("count") or 0)
            cnt = max(1, raw_cnt)
            if "panel=stock" in tgts:
                eff_cnt = cnt
                if raw_cnt <= 0:
                    chk_target = subgoal_item_targets.get(iid, 0)
                    if (
                        world.profile.stored(comp.get("fact") or "") == "item_count"
                        and facts.args_of(comp).get("item_id") == iid
                        and type(comp.get("value")) is int
                    ):
                        chk_target = max(chk_target, int(comp["value"]))
                    if chk_target > 0:
                        eff_cnt = max(eff_cnt, chk_target - init_held_total.get(iid, 0))
                bought[iid] += eff_cnt
                bought_by_stage[sid][iid] += eff_cnt
                shops = world.shops_by_item.get(iid) or []
                if shops:
                    matched = [s["cost"] for s in shops if s["npc"] in stage_npcs]
                    unit_cost = min(matched) if matched else min(s["cost"] for s in shops)
                    click_cost_here += unit_cost * eff_cnt
            elif "panel=container" in tgts:
                # Whole-stack clicks (count=1) or until-check clicks (count=0) can withdraw up to the check target / container stock.
                eff_cnt = cnt
                if raw_cnt <= 1:
                    chk_target = 0
                    for candidate_chk in ((sg or {}).get("completion"), comp):
                        if (
                            isinstance(candidate_chk, dict)
                            and world.profile.stored(candidate_chk.get("fact") or "") == "item_count"
                            and facts.args_of(candidate_chk).get("item_id") == iid
                            and type(candidate_chk.get("value")) is int
                        ):
                            chk_target = max(chk_target, int(candidate_chk["value"]))
                    if chk_target > 0:
                        eff_cnt = max(eff_cnt, min(init_cont_usable.get(iid, 0), chk_target))
                withdrawn[iid] += eff_cnt
                withdrawn_by_stage[sid][iid] += eff_cnt
            elif is_shop_stage and ("panel=inventory" in tgts or "panel=backpack" in tgts):
                worth = (world.items_by_id.get(iid) or {}).get("definition", {}).get("worth")
                if type(worth) is int and worth > 0:
                    sales_from_clicks += worth * cnt

        stage_cost = max(click_cost_here, npc_worth_here)
        if stage_cost > 0:
            stage_buy_costs[sid] = stage_cost

    # Track crafts, mills, builds, and harvests across active stages
    consumed: dict[str, int] = defaultdict(int)
    consumed_by_stage: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    crafted_or_milled: dict[str, int] = defaultdict(int)
    produced_by_stage: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    harvest_stage_counts: dict[str, int] = defaultdict(int)
    harvest_task_targets: dict[str, int] = defaultdict(int)

    for sid in topo:
        node = nodes[sid]
        if node.get("kind") != "stage":
            continue
        comp = node.get("completion") or {}
        fact = world.profile.stored(comp.get("fact") or "")
        args = facts.args_of(comp)
        val = comp.get("value")
        if fact == "object_count" and comp.get("op") in (">=", "==") and type(val) is int:
            obj = str(args.get("object") or "")
            already = int((snapshot["world"].get("placed_stations") or {}).get(obj, 0))
            need_builds = max(0, val - already)
            binfo = world.buildings_by_scene.get(obj)
            if binfo and need_builds > 0:
                for ing, q in binfo["ingredients"]:
                    consumed[ing] += need_builds * q
                    consumed_by_stage[sid][ing] += need_builds * q
        elif fact == "item_count" and comp.get("op") in (">=", "==") and type(val) is int:
            out_id = str(args.get("item_id") or "")
            skey = node.get("station_key") or ""
            raw_dec = stage_plans.get(sid)
            sp_txt = json.dumps(raw_dec) if isinstance(raw_dec, dict) else ""
            matched_recs = [
                r for r in (world.recipes_by_item.get(out_id) or [])
                if (skey and r["station"] == skey)
                or (not skey and not r["station"] and ("panel=recipes" in sp_txt or "craft " in str(node.get("objective") or "").casefold()))
            ]
            if matched_recs:
                # Pair each `panel=recipes item_id=<X>` selection with its following `craftbutton` click(s)
                # so multi-recipe stages account each recipe's own batches instead of charging all clicks to `out_id`.
                per_recipe_clicks: dict[str, int] = defaultdict(int)
                per_recipe_until_done: set[str] = set()
                per_recipe_targets: dict[str, int] = defaultdict(int)
                if isinstance(raw_dec, dict):
                    selected_item: str | None = None
                    for _, st, sg in _stage_steps_in_order(raw_dec, sid):
                        if st.get("control") != "ui_click":
                            continue
                        tgts = str(st.get("targets") or "")
                        if "panel=recipes" in tgts:
                            m_item = re.search(r"\bitem_id=([a-z0-9_]+)", tgts)
                            if m_item:
                                selected_item = m_item.group(1)
                        elif _is_craft_button_click(tgts):
                            craft_item = selected_item or out_id
                            raw_cb = int(st.get("count") or 0)
                            if raw_cb <= 0:
                                per_recipe_until_done.add(craft_item)
                            else:
                                per_recipe_clicks[craft_item] += raw_cb
                            sg_comp = (sg or {}).get("completion") or {}
                            if (
                                world.profile.stored(sg_comp.get("fact") or "") == "item_count"
                                and facts.args_of(sg_comp).get("item_id") == craft_item
                                and type(sg_comp.get("value")) is int
                            ):
                                per_recipe_targets[craft_item] = max(
                                    per_recipe_targets[craft_item], int(sg_comp["value"])
                                )

                craft_items = list(dict.fromkeys([*per_recipe_clicks.keys(), *per_recipe_until_done])) or [out_id]
                for craft_item in craft_items:
                    item_recs = [
                        r for r in (world.recipes_by_item.get(craft_item) or [])
                        if (skey and r["station"] == skey) or (not skey and not r["station"])
                    ]
                    if not item_recs and craft_item == out_id:
                        item_recs = matched_recs
                    if not item_recs:
                        continue
                    rec = item_recs[0]
                    cb_cnt = per_recipe_clicks.get(craft_item, 0)
                    has_until = craft_item in per_recipe_until_done
                    target_val = val if craft_item == out_id else per_recipe_targets.get(craft_item, 0)
                    need_out = max(0, target_val - init_held_total[craft_item])
                    needed_batches = math.ceil(need_out / max(1, rec["crafted_count"]))
                    batches = needed_batches if (has_until or cb_cnt <= 0) else cb_cnt
                    if batches > 0:
                        crafted_or_milled[craft_item] += batches * rec["crafted_count"]
                        produced_by_stage[sid][craft_item] += batches * rec["crafted_count"]
                        for ing, q in rec["ingredients"]:
                            consumed[ing] += batches * q
                            consumed_by_stage[sid][ing] += batches * q
            elif out_id in world.mills_by_output and (
                skey == world.mills_by_output[out_id]["station"] or "mill" in str(node.get("objective") or "").casefold()
            ):
                minfo = world.mills_by_output[out_id]
                need_out = max(0, val - init_held_total[out_id])
                batches = math.ceil(need_out / max(1, minfo["output_count"]))
                if batches > 0:
                    crafted_or_milled[out_id] += batches * minfo["output_count"]
                    produced_by_stage[sid][out_id] += batches * minfo["output_count"]
                    consumed[minfo["input_item"]] += batches
                    consumed_by_stage[sid][minfo["input_item"]] += batches
            elif out_id in world.crops_by_output:
                if "panel=stock" not in sp_txt and "panel=container" not in sp_txt and "use_on" not in sp_txt:
                    harvest_stage_counts[out_id] += 1
                    harvest_task_targets[out_id] = max(harvest_task_targets[out_id], val)
                    cinfo = world.crops_by_output[out_id]
                    if not cinfo.get("is_sapling"):
                        stage_harvested_seeds[sid].add(cinfo["seed"])

    # Sum sequential planting waves when initially-planted snapshot crops are harvested in an ancestor stage
    # before a downstream stage plants a new wave of the same seed.
    for seed_id, cinfo in world.crops_by_seed.items():
        if cinfo.get("is_sapling"):
            continue
        init_cnt = init_farm_planted.get(seed_id, 0)
        if init_cnt <= 0:
            continue
        harvest_sids = {sid for sid, seeds in stage_harvested_seeds.items() if seed_id in seeds}
        if not harvest_sids:
            continue
        post_harvest_peak = max(
            (
                stage_planted_peak[sid].get(seed_id, 0)
                for sid in topo
                if stage_planted_peak[sid].get(seed_id, 0) > 0 and (anc_map.get(sid, set()) & harvest_sids)
            ),
            default=0,
        )
        if post_harvest_peak > 0:
            planted_max[seed_id] = max(planted_max.get(seed_id, 0), init_cnt + post_harvest_peak)

    # Terminal item_count demands (sum distinct scope='player' demands; max with team_sum/world) and baseline_relative items
    terminal_by_player: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    terminal_global: dict[str, int] = defaultdict(int)
    baseline_relative_items: set[str] = set()
    for pred in spec_dict.get("predicates") or []:
        if world.profile.stored(pred.get("fact") or "") == "item_count" and pred.get("op") in (">=", "==") and type(pred.get("value")) is int:
            iid = str(facts.args_of(pred).get("item_id") or "")
            if not iid:
                continue
            val = int(pred["value"])
            if pred.get("baseline_relative"):
                baseline_relative_items.add(iid)
                val += int(pred.get("baseline_value") or 0)
            if pred.get("scope") == "player" and pred.get("player"):
                pid = str(pred["player"])
                terminal_by_player[iid][pid] = max(terminal_by_player[iid][pid], val)
            else:
                terminal_global[iid] = max(terminal_global[iid], val)
    terminal_held: dict[str, int] = defaultdict(int)
    for iid in set(terminal_by_player) | set(terminal_global):
        player_sum = sum(terminal_by_player.get(iid, {}).values())
        terminal_held[iid] = max(player_sum, terminal_global.get(iid, 0))

    transferred_items: dict[str, int] = defaultdict(int)
    for xfer in spec_dict.get("transfers") or []:
        if xfer.get("item_id"):
            transferred_items[str(xfer["item_id"])] += int(xfer.get("count") or 0)

    # Collect item demands and deterministic coin rewards for quests completed by this plan
    completed_in_snapshot = set(snapshot["world"].get("completed_quests") or [])
    planned_quests: set[str] = set()
    for pred in spec_dict.get("predicates") or []:
        if world.profile.stored(pred.get("fact") or "") == "quest_completed" and pred.get("value") is True:
            qid = str(facts.args_of(pred).get("quest_id") or "")
            if qid and qid not in completed_in_snapshot:
                planned_quests.add(qid)
    for sid in topo:
        comp = nodes[sid].get("completion") or {}
        if world.profile.stored(comp.get("fact") or "") == "quest_completed" and comp.get("value") is True:
            qid = str(facts.args_of(comp).get("quest_id") or "")
            if qid and qid not in completed_in_snapshot:
                planned_quests.add(qid)

    quest_item_needs: dict[str, int] = defaultdict(int)
    if planned_quests:
        for claim in world.claims:
            if claim.get("type") == "needs" and claim.get("subject", "").startswith("quest:"):
                qid = claim["subject"][6:]
                obj = str(claim.get("object") or "")
                if qid in planned_quests and obj in world.valid_item_ids:
                    quest_item_needs[obj] += int(claim.get("qty") or 1)

    quest_money_rewards = 0
    if planned_quests:
        for goal in world.catalog.get("goals") or []:
            if goal.get("kind") == "quest" and goal.get("id") in planned_quests:
                for rew in goal.get("rewards") or []:
                    if isinstance(rew, dict) and type(rew.get("money_to_give")) is int and rew["money_to_give"] > 0:
                        quest_money_rewards += rew["money_to_give"]

    start_money = int(snapshot["world"].get("money") or 0)
    available_coins = max(
        max_money_target,
        start_money + quest_money_rewards + sales_from_labels,
        start_money + quest_money_rewards + sales_from_clicks,
    )

    return {
        "topo": topo,
        "anc_map": anc_map,
        "effective_owner": effective_owner,
        "init_held_by_player": init_held_by_player,
        "init_held_total": init_held_total,
        "init_cont": init_cont,
        "init_cont_usable": init_cont_usable,
        "delivery_need_delta": delivery_need_delta,
        "quest_item_needs": quest_item_needs,
        "avail_by_island": avail_by_island,
        "stage_islands_visited": stage_islands_visited,
        "visited_islands": visited_islands,
        "bought": bought,
        "bought_by_stage": bought_by_stage,
        "withdrawn": withdrawn,
        "withdrawn_by_stage": withdrawn_by_stage,
        "consumed": consumed,
        "consumed_by_stage": consumed_by_stage,
        "crafted_or_milled": crafted_or_milled,
        "produced_by_stage": produced_by_stage,
        "harvest_stage_counts": harvest_stage_counts,
        "harvest_task_targets": harvest_task_targets,
        "init_farm_planted": init_farm_planted,
        "planted_max": planted_max,
        "terminal_held": terminal_held,
        "baseline_relative_items": baseline_relative_items,
        "transferred_items": transferred_items,
        "start_money": start_money,
        "available_coins": available_coins,
        "total_buy_cost": sum(stage_buy_costs.values()),
    }


def _check_resource_map_and_islands(
    snapshot: dict,
    built_dag: dict,
    stage_plans: dict,
    world: AgronautsWorld,
    ledger: dict[str, Any],
    errors: list[str],
) -> None:
    """[WS-04] Verify gather stages occur on islands with the resource and stay within resource_map yield."""
    nodes = built_dag["nodes"]
    topo = ledger["topo"]
    anc_map = ledger["anc_map"]
    avail_by_island = ledger["avail_by_island"]
    stage_islands_visited = ledger["stage_islands_visited"]
    visited_islands = ledger["visited_islands"]
    players = snapshot["players"]

    natural_items = {iid for info in world.natural_resource_scenes.values() for iid in (info.get("drops") or {})}
    diggable_items = {
        iid for iid, srcs in world.gather_by_item.items()
        if any(src.get("diggable") for src in srcs)
    }

    # Deep copy remaining resource_map yield per island for sequential depletion tracking
    remaining_by_island: dict[str, dict[str, int]] = {
        isl: dict(counts) for isl, counts in avail_by_island.items()
    }
    held_est: dict[str, dict[str, int]] = {
        pid: dict(inv) for pid, inv in ledger["init_held_by_player"].items()
    }

    effective_owner = ledger["effective_owner"]
    for sid in topo:
        node = nodes[sid]
        owner = effective_owner.get(sid) or ""
        target_pids = [owner] if owner in held_est else list(held_est.keys())

        # Apply withdrawals, purchases, crafts, and consumption from this stage
        for iid, qty in ledger["withdrawn_by_stage"].get(sid, {}).items():
            for pid in target_pids[:1]:
                held_est[pid][iid] = held_est[pid].get(iid, 0) + qty
        for iid, qty in ledger["bought_by_stage"].get(sid, {}).items():
            for pid in target_pids[:1]:
                held_est[pid][iid] = held_est[pid].get(iid, 0) + qty
        for iid, qty in ledger["consumed_by_stage"].get(sid, {}).items():
            rem = qty
            for pid in target_pids:
                take = min(rem, held_est[pid].get(iid, 0))
                held_est[pid][iid] = held_est[pid].get(iid, 0) - take
                rem -= take
        for iid, qty in ledger["produced_by_stage"].get(sid, {}).items():
            for pid in target_pids[:1]:
                held_est[pid][iid] = held_est[pid].get(iid, 0) + qty

        if node.get("kind") == "transfer_give" and node.get("transfer"):
            xf = node["transfer"]
            g = xf.get("giver")
            if g in held_est:
                held_est[g][xf["item_id"]] = max(0, held_est[g].get(xf["item_id"], 0) - int(xf["count"]))
            continue
        if node.get("kind") == "transfer_take" and node.get("transfer"):
            xf = node["transfer"]
            r = xf.get("receiver")
            if r in held_est:
                held_est[r][xf["item_id"]] = held_est[r].get(xf["item_id"], 0) + int(xf["count"])
            continue

        if node.get("kind") != "stage":
            continue
        comp = node.get("completion") or {}
        if world.profile.stored(comp.get("fact") or "") != "item_count" or comp.get("op") not in (">=", "==") or type(comp.get("value")) is not int:
            continue
        iid = str(facts.args_of(comp).get("item_id") or "")
        if not iid or iid not in natural_items or iid in diggable_items:
            continue
        if iid in world.crops_by_output and ledger["planted_max"].get(world.crops_by_output[iid]["seed"], 0) > 0:
            continue
        if not _is_gather_stage_for_item(sid, node, iid, stage_plans, anc_map, nodes):
            continue

        here = stage_islands_visited.get(sid) or {str(p.get("island") or "0,0") for p in players}
        target_val = int(comp["value"])
        pre_held = (
            held_est[owner].get(iid, 0)
            if owner in held_est
            else max((inv.get(iid, 0) for inv in held_est.values()), default=0)
        )
        net_gather = max(0, target_val - pre_held)
        if net_gather <= 0:
            continue

        initial_here = sum(avail_by_island.get(isl, {}).get(iid, 0) for isl in here)
        spawners_disabled = bool(snapshot.get("world", {}).get("spawners_disabled"))
        has_renewable_spawner = (not spawners_disabled) and any(
            iid in world.spawner_items_by_island.get(isl, frozenset()) for isl in here
        )
        if initial_here <= 0 and not has_renewable_spawner:
            errors.append(
                f"[WS-04] stage {sid!r}: gathers {iid!r} on island(s) {sorted(here)} where resource_map has 0 available "
                f"(move to an island with {iid!r} first)"
            )
            continue

        avail_rem_here = sum(remaining_by_island.get(isl, {}).get(iid, 0) for isl in here)
        if net_gather > avail_rem_here and not has_renewable_spawner:
            errors.append(
                f"[WS-04] stage {sid!r}: needs to gather {net_gather} more {iid!r} on island(s) {sorted(here)}, "
                f"but resource_map only has {avail_rem_here} remaining there"
            )

        # Deduct gathered amount from island(s) in `here`
        to_deduct = min(net_gather, avail_rem_here)
        for isl in sorted(here):
            if to_deduct <= 0:
                break
            isl_map = remaining_by_island.setdefault(isl, {})
            take = min(to_deduct, isl_map.get(iid, 0))
            isl_map[iid] = isl_map.get(iid, 0) - take
            to_deduct -= take
        for pid in target_pids[:1]:
            held_est[pid][iid] = max(held_est[pid].get(iid, 0), target_val)

    # Whole-plan natural-resource budget check across visited islands
    spawners_disabled = bool(snapshot.get("world", {}).get("spawners_disabled"))
    for iid in sorted(set(ledger["consumed"]) | set(ledger["terminal_held"]) | set(ledger["delivery_need_delta"]) | set(ledger["quest_item_needs"])):
        if iid not in natural_items or iid in diggable_items:
            continue
        if iid in world.crops_by_output or iid in world.saplings_by_fruit:
            continue
        total_need = (
            ledger["consumed"][iid]
            + ledger["terminal_held"][iid]
            + ledger["delivery_need_delta"][iid]
            + ledger["quest_item_needs"][iid]
        )
        non_gather = (
            ledger["init_held_total"][iid]
            + ledger["init_cont_usable"][iid]
            + ledger["bought"][iid]
            + ledger["crafted_or_milled"][iid]
        )
        need_gather = max(0, total_need - non_gather)
        if need_gather <= 0:
            continue
        has_renewable_any = (not spawners_disabled) and any(
            iid in world.spawner_items_by_island.get(isl, frozenset()) for isl in visited_islands
        )
        if has_renewable_any:
            continue
        rmap_cap = sum(avail_by_island.get(isl, {}).get(iid, 0) for isl in visited_islands)
        if need_gather > rmap_cap:
            errors.append(
                f"[WS-04] plan needs to gather {need_gather} {iid!r} across visited island(s) {sorted(visited_islands)}, "
                f"exceeding resource_map capacity ({rmap_cap})"
            )


def _check_existing_stock_reuse(
    snapshot: dict,
    built_dag: dict,
    stage_plans: dict,
    world: AgronautsWorld,
    ledger: dict[str, Any],
    errors: list[str],
) -> None:
    """[WS-01] Verify items already in inventory, hotbar, rocket_ship, or containers are counted before buying or gathering."""
    goal_text = str(snapshot.get("goal") or "")
    explicit_buy = bool(EXPLICIT_BUY_GOAL_RE.search(goal_text))
    explicit_gather = bool(EXPLICIT_GATHER_GOAL_RE.search(goal_text))
    nodes = built_dag["nodes"]
    anc_map = ledger["anc_map"]
    baseline_rel = ledger["baseline_relative_items"]

    # 1. Unused container stock when plan buys or gathers the same item (excluding items already satisfying delivered_to)
    for iid, c_cnt in sorted(ledger["init_cont_usable"].items()):
        if c_cnt <= 0 or iid in baseline_rel:
            continue
        unused_cont = c_cnt - ledger["withdrawn"][iid]
        if unused_cont <= 0:
            continue
        if ledger["bought"][iid] > 0 and not explicit_buy:
            errors.append(
                f"[WS-01] plan buys {ledger['bought'][iid]} {iid!r} while container(s) still hold {unused_cont} "
                f"unused {iid!r}; withdraw from container before buying"
            )
        if not explicit_gather:
            for sid in ledger["topo"]:
                node = nodes[sid]
                if node.get("kind") != "stage":
                    continue
                comp = node.get("completion") or {}
                if (
                    world.profile.stored(comp.get("fact") or "") == "item_count"
                    and facts.args_of(comp).get("item_id") == iid
                    and _is_gather_stage_for_item(sid, node, iid, stage_plans, anc_map, nodes)
                ):
                    errors.append(
                        f"[WS-01] stage {sid!r}: gathers {iid!r} while container(s) still hold {unused_cont} "
                        f"unused {iid!r}; withdraw from container before gathering"
                    )

    # 2. Buying items when existing inventory + hotbar + container stock already covers full demand
    if not explicit_buy:
        for iid, buy_qty in sorted(ledger["bought"].items()):
            if buy_qty <= 0 or iid in baseline_rel:
                continue
            new_plant_need = max(0, ledger["planted_max"].get(iid, 0) - ledger["init_farm_planted"].get(iid, 0))
            quest_need = ledger["quest_item_needs"][iid]
            plant_and_quest_need = max(new_plant_need, quest_need) if iid in world.crops_by_seed else (new_plant_need + quest_need)
            total_demand = (
                ledger["consumed"][iid]
                + ledger["terminal_held"][iid]
                + plant_and_quest_need
                + ledger["transferred_items"][iid]
                + ledger["delivery_need_delta"][iid]
            )
            existing = ledger["init_held_total"][iid] + ledger["init_cont_usable"][iid]
            if total_demand > 0 and existing >= total_demand:
                errors.append(
                    f"[WS-01] plan buys {buy_qty} {iid!r} when snapshot already has {ledger['init_held_total'][iid]} held + "
                    f"{ledger['init_cont_usable'][iid]} usable in container(s) covering total demand ({total_demand})"
                )


def _check_crop_and_coin_math(
    snapshot: dict,
    built_dag: dict,
    stage_plans: dict,
    world: AgronautsWorld,
    ledger: dict[str, Any],
    errors: list[str],
) -> None:
    """[DM-02] Verify crop harvest yield and seed counts close against demand, and shop purchases fit available coins."""
    nodes = built_dag["nodes"]
    avail_by_island = ledger["avail_by_island"]
    natural_items = {iid for info in world.natural_resource_scenes.values() for iid in (info.get("drops") or {})}

    # 1. Crop yield vs required crop demand (seed crops are single-harvest; do not multiply by harvest stage count)
    for crop_id, cinfo in sorted(world.crops_by_output.items()):
        seed_id = cinfo["seed"]
        planted = ledger["planted_max"].get(seed_id, 0)
        demand = max(
            ledger["harvest_task_targets"][crop_id],
            ledger["consumed"][crop_id]
            + ledger["terminal_held"][crop_id]
            + ledger["delivery_need_delta"][crop_id]
            + ledger["quest_item_needs"][crop_id],
        )
        if planted <= 0 or demand <= 0:
            continue
        nat_bonus = sum(isl_map.get(crop_id, 0) for isl_map in avail_by_island.values()) if crop_id in natural_items else 0
        max_supply = (
            ledger["init_held_total"][crop_id]
            + ledger["init_cont_usable"][crop_id]
            + ledger["bought"][crop_id]
            + planted * cinfo["average_drop"]
            + nat_bonus
        )
        if demand > max_supply:
            errors.append(
                f"[DM-02] crop demand mismatch for {crop_id!r}: plan needs {demand} {crop_id!r}, "
                f"but planting {planted} {seed_id!r} (average_drop={cinfo['average_drop']}) plus existing/bought supply "
                f"only yields {max_supply}"
            )

    # 2. Seed supply vs newly planted crops (when seeds aren't gathered/transferred)
    for seed_id, planted in sorted(ledger["planted_max"].items()):
        if seed_id not in world.crops_by_seed:
            continue
        new_to_plant = max(0, planted - ledger["init_farm_planted"].get(seed_id, 0))
        if new_to_plant <= 0:
            continue
        has_seed_gather_or_xfer = any(
            (nodes[sid].get("kind") == "transfer_take" and (nodes[sid].get("transfer") or {}).get("item_id") == seed_id)
            or (
                nodes[sid].get("kind") == "stage"
                and world.profile.stored((nodes[sid].get("completion") or {}).get("fact") or "") == "item_count"
                and facts.args_of(nodes[sid].get("completion") or {}).get("item_id") == seed_id
                and _is_gather_stage_for_item(sid, nodes[sid], seed_id, stage_plans, ledger["anc_map"], nodes)
            )
            for sid in ledger["topo"]
        )
        if has_seed_gather_or_xfer:
            continue
        avail_seeds = (
            ledger["init_held_total"][seed_id]
            + ledger["init_cont"][seed_id]
            + ledger["bought"][seed_id]
            + ledger["crafted_or_milled"][seed_id]
        )
        if new_to_plant > avail_seeds:
            errors.append(
                f"[DM-02] seed supply mismatch for {seed_id!r}: plan plants {new_to_plant} new {seed_id!r}, "
                f"but only {avail_seeds} are available (held={ledger['init_held_total'][seed_id]}, "
                f"containers={ledger['init_cont'][seed_id]}, bought={ledger['bought'][seed_id]})"
            )

    # 3. Coin math: total planned shop purchase cost <= starting money + planned sales
    if ledger["total_buy_cost"] > ledger["available_coins"]:
        planned_sales = max(0, ledger["available_coins"] - ledger["start_money"])
        errors.append(
            f"[DM-02] insufficient coins for planned purchases: total purchase cost is {ledger['total_buy_cost']} coins, "
            f"exceeding available coins ({ledger['available_coins']}: starting money={ledger['start_money']}, "
            f"planned sales={planned_sales})"
        )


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
        _check_collapsed_ui_subgoals(stage_id, raw_dec, errors)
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

    ledger = _collect_plan_ledger(snapshot, spec_dict, bundle["task_plan"], built_dag, stage_plans, world)
    eff_owners = ledger["effective_owner"]
    _check_all_bridges(snapshot, built_dag, stage_plans, world, errors, effective_owner=eff_owners)
    _check_pre_satisfied_and_cumulative(
        snapshot, observations, bundle["task_plan"], built_dag, stage_plans, world, errors, effective_owner=eff_owners
    )
    _check_resource_map_and_islands(snapshot, built_dag, stage_plans, world, ledger, errors)
    _check_existing_stock_reuse(snapshot, built_dag, stage_plans, world, ledger, errors)
    _check_crop_and_coin_math(snapshot, built_dag, stage_plans, world, ledger, errors)
    _check_v3_contract_rules(snapshot, spec_dict, bundle, built_dag, observations, world, errors)

    return (len(errors) == 0), errors, hallucinated


def _check_v3_contract_rules(
    snapshot: dict,
    spec_dict: dict,
    bundle: dict,
    built_dag: dict,
    observations: dict[str, dict],
    world: AgronautsWorld,
    errors: list[str],
) -> None:
    """Enforce v3 / df555005 Gate 1 rules: baseline delta, delivery predicate, station hosting, UI controls, compact ceiling."""
    tp = bundle.get("task_plan") or {}
    gs = bundle.get("goal_spec") or {}
    sp = bundle.get("stage_plans") or {}
    tasks = tp.get("add_tasks") or []
    players = snapshot.get("players") or []

    # 1. Vendored baseline-relative delta check (commit 62bfef5)
    bm = planner._local_plan_baseline_mismatch(spec_dict, tp, observations, world.profile)
    if bm:
        errors.append(f"[GF-01] baseline-relative mismatch: {bm}")

    # 2. Vendored delivery predicate check
    dm = planner._local_plan_delivery_mismatch(gs, tp, world.profile)
    if dm:
        errors.append(f"[GF-01] delivery predicate mismatch: {dm}")

    # 3. Solo transfer / link_transfer_prereqs leak
    if len(players) < 2:
        if gs.get("transfers"):
            errors.append("[GF-03] solo snapshot cannot emit goal_spec.transfers")
        if tp.get("link_transfer_prereqs"):
            errors.append("[DM-03] solo snapshot cannot emit task_plan.link_transfer_prereqs")

    # 4. Compact token / task ceiling (<= 30 tasks and <= 12,500 compacted chars)
    if len(tasks) > COMPACT_BUNDLE_MAX_TASKS:
        errors.append(f"[EA-02] bundle has {len(tasks)} tasks (> {COMPACT_BUNDLE_MAX_TASKS} compact limit); marathon goals must escalate")
    comp_chars = len(json.dumps(compact_bundle(bundle), ensure_ascii=False, separators=(",", ":")))
    if comp_chars > COMPACT_BUNDLE_MAX_CHARS:
        errors.append(f"[EA-02] compacted bundle is {comp_chars} chars (> {COMPACT_BUNDLE_MAX_CHARS} limit); keep stage plans concise or escalate")

    # 5. Station hosting & direct-gather non-natural check
    natural_items = set(world.gather_by_item)
    for task in tasks:
        tid = task.get("id") or ""
        skey = (task.get("station_key") or "").strip()
        comp = task.get("completion") or {}
        fact = world.profile.stored(comp.get("fact") or "")
        args = facts.args_of(comp)
        if skey:
            if skey in INVALID_CRAFT_STATIONS:
                errors.append(f"[DM-02] task {tid!r} uses invalid craft station_key={skey!r}")
            elif fact == "item_count" and args.get("item_id"):
                iid = str(args["item_id"])
                rec_stations = {r["station"] for r in (world.recipes_by_item.get(iid) or ()) if r.get("station")}
                mill_station = (world.mills_by_output.get(iid) or {}).get("station")
                valid_hosts = rec_stations | ({mill_station} if mill_station else set())
                if valid_hosts and skey not in valid_hosts:
                    errors.append(f"[DM-02] task {tid!r} crafts/mills {iid!r} at station_key={skey!r}, expected one of {sorted(valid_hosts)}")
        elif fact == "item_count" and args.get("item_id") and tid not in sp:
            iid = str(args["item_id"])
            if iid not in natural_items and iid not in ("berry",):
                # Allow stageless only if item is naturally gatherable or supplied via transfer
                obj_low = str(task.get("objective") or "").casefold()
                if not any(tok in obj_low for tok in ("receive", "transfer", "handoff")):
                    errors.append(f"[SP-07] task {tid!r} targets non-natural item {iid!r} without a stage_plan")

    # 6. Strict UI control bans: rocket_ship closebutton & tradebutton
    for sid, dec in sp.items():
        if not isinstance(dec, dict):
            continue
        dec_str = json.dumps(dec, ensure_ascii=False).lower()
        if "tradebutton" in dec_str:
            errors.append(f"[SP-01] stage_plans[{sid!r}] uses invalid control=tradebutton (use control=confirmbutton)")
        if "closebutton" in dec_str and "rocket_ship" in dec_str:
            errors.append(f"[SP-01] stage_plans[{sid!r}] checks ui_visible(closebutton) on rocket_ship (use launchbutton)")

    # 7. First quota macro sanity (ban berry-only quota plans)
    bundle_str = json.dumps(bundle, ensure_ascii=False)
    if "quota_complete" in bundle_str or "first_quota" in bundle_str:
        t_objs = " ".join(str(t.get("objective") or "") for t in tasks).casefold()
        if "berry" in t_objs and not any(
            x in t_objs for x in ("fish", "bass", "carp", "pike", "salmon", "catfish", "tilapia", "baked", "mashed", "lasagna", "flatbread", "pie", "breadstick", "potato", "aubergine")
        ):
            errors.append("[DM-02] first_quota plan relies only on berries, which cannot meet balanced protein/fat/carb/calorie macros")


def validate_bundle(snapshot: dict, bundle: dict | None, world: AgronautsWorld) -> tuple[bool, list[str], list[str]]:
    """Validate a `(snapshot, bundle_or_None)` pair directly against live ASHAD schemas and catalog."""
    return validate_example(make_chat_record(snapshot, bundle, compact=False), world)

