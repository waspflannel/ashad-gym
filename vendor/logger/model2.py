# Synced from agentic-game-testing/ashad/logger/model2.py (bf83796b488c4f369a107e49e25df9a63beaedd3).
"""Self-contained Model 2 compact state, candidate canonicalization, and progress evaluation.

Matches `ashad-gym/gym/model2/state.py` and `build_dataset.py` using ASHAD's live
game-agnostic picker/options/situation/timescale/facts modules.
"""
from __future__ import annotations

from typing import Any

from .. import controls_cache, facts
from ..actor import agenda, timescale
from ..actor.picker import options, situation

# Entity kinds where the specific target matters (NPC, shop/station, zone, teammate, UI).
EXACT_TARGET_KINDS = frozenset({
    "ui", "npc", "player", "zone", "station", "container", "crafter", "furnace",
    "oven", "mill", "chest", "shop", "kiosk",
})

# World entity kinds where the engine chooses the nearest valid concrete instance afterwards.
GENERIC_TARGET_KINDS = frozenset({
    "crop", "resource", "ground_item", "bush", "tree", "sapling", "rock", "tile", "held_use",
})

PROGRESS_FACT_KEYS = (
    "tiles_tilled",
    "tiles_watered",
    "crops_planted",
    "crops_watered",
    "crops_harvestable",
    "object_count",
    "money",
    "island_tokens",
)
POSITION_KEYS = ("position", "pos", "feet", "cell", "tile", "world_pos")

MAX_SCREEN_LABELS = 12
MAX_RECENT_ACTIONS = 5
MAX_GOAL_STEPS = 6
MAX_INVENTORY_ITEMS = 24


def _hotbar_input_to_item(observation: dict[str, Any]) -> dict[str, str]:
    player = (observation.get("state") or {}).get("player") or {}
    mapping: dict[str, str] = {}
    for slot in player.get("hotbar") or ():
        if isinstance(slot, dict) and slot.get("input") and slot.get("item_id"):
            mapping[str(slot["input"])] = str(slot["item_id"])
    return mapping


def _typed_value_source(text: str, context: dict[str, Any]) -> str:
    """Map a concrete typed string back to its run-agnostic source label."""
    for source, value in options.typed_values(context).items():
        if value is not None and str(value) and str(value) == text:
            return source.replace(" ", "_")
    return "custom"


def _is_exact_world_entity(entity: dict[str, Any]) -> bool:
    kind = str(entity.get("kind") or "").casefold()
    detail = entity.get("state") or {}
    if kind in EXACT_TARGET_KINDS:
        return True
    if kind in GENERIC_TARGET_KINDS:
        return False
    if detail.get("npc_name") or detail.get("player_id") or detail.get("zone"):
        return True
    if detail.get("tool_required") or detail.get("plant_id") or detail.get("item_id"):
        return False
    return True


def _world_target_identity(entity: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    """Return `(target_kind, semantic_params, human_label)` without transient UUIDs."""
    kind = str(entity.get("kind") or "entity").casefold()
    detail = entity.get("state") or {}
    scene = str(entity.get("scene") or "").strip()
    raw_label = str(entity.get("label") or "").strip()
    clean_label = "" if options._is_instance_label(entity, raw_label) else raw_label

    params: dict[str, Any] = {}
    parts: list[str] = [f"kind={kind}"]

    if kind == "ground_item" and detail.get("item_id"):
        item_id = str(detail["item_id"])
        params["item_id"] = item_id
        parts.append(f"item_id={item_id}")
        if detail.get("dropped_by"):
            dropped_by = str(detail["dropped_by"])
            params["dropped_by"] = dropped_by
            parts.append(f"dropped_by={dropped_by}")
    elif kind == "player":
        pid = str(detail.get("player_id") or clean_label or entity.get("id") or "player")
        params["player_id"] = pid
        parts.append(f"player_id={pid}")
    elif kind == "zone":
        label = clean_label or str(detail.get("zone") or "")
        if label:
            params["label"] = label
            parts.append(f"label={label}")
    elif kind == "crop" and detail.get("plant_id"):
        plant_id = str(detail["plant_id"])
        params["plant_id"] = plant_id
        parts.append(f"plant_id={plant_id}")
    else:
        if detail.get("npc_name"):
            params["npc_name"] = str(detail["npc_name"])
            parts.append(f"npc_name={params['npc_name']}")
        if scene:
            params["scene"] = scene
            parts.append(f"scene={scene}")
        if detail.get("plant_id"):
            params["plant_id"] = str(detail["plant_id"])
            parts.append(f"plant_id={params['plant_id']}")
        if clean_label and clean_label.casefold() != scene.casefold():
            params["label"] = clean_label[:80]
            parts.append(f"label={clean_label[:80]}")
        if detail.get("tool_required"):
            params["tool_required"] = str(detail["tool_required"])
            parts.append(f"tool={params['tool_required']}")

    return kind, params, " ".join(parts)


def canonicalize_action(
    action: dict[str, Any],
    entity: dict[str, Any] | None,
    observation: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any] | None:
    """Convert one concrete ASHAD picker action into a canonical CandidateAction dict.

    Returns None for `needs_instructions` (escalation uses confidence/margin, never a candidate).
    """
    tool = str(action.get("tool") or "")
    args = action.get("args") or {}
    raw_params = args.get("parameters") or {}

    if tool == "needs_instructions":
        return None

    if tool == "wait_for_change":
        seconds = int(args.get("seconds") or 2)
        return {
            "key": f"wait:{seconds}",
            "verb": "wait",
            "target_kind": "wait",
            "exact_target": True,
            "text": f"wait seconds={seconds}",
            "params": {"seconds": seconds},
            "blocked": [],
            "count": 1,
        }

    verb = str(args.get("verb") or "")
    if not verb:
        return None

    if verb == "use_tile":
        held_use = (observation.get("state") or {}).get("held_use") or {}
        detail = (entity.get("state") or {}) if entity else {}
        item_id = str(detail.get("item_id") or held_use.get("item_id") or options.held_item(observation) or "held")
        tile_act = str(detail.get("action") or held_use.get("action") or "use")
        placement = bool(held_use.get("placement"))
        params = {"action": tile_act, "item_id": item_id, "placement": placement}
        key = f"use_tile:{tile_act}:{item_id}"
        text = f"use_tile action={tile_act} item={item_id}" + (" (place)" if placement else " (any valid tile)")
        return {
            "key": key,
            "verb": "use_tile",
            "target_kind": "tile",
            "exact_target": False,
            "text": text,
            "params": params,
            "blocked": [],
            "count": 1,
        }

    if verb == "input":
        name = str(raw_params.get("name") or "")
        slot_items = _hotbar_input_to_item(observation)
        if name in slot_items and set(raw_params) <= {"name"}:
            item_id = slot_items[name]
            return {
                "key": f"select:{item_id}",
                "verb": "select",
                "target_kind": "hotbar",
                "exact_target": True,
                "text": f"select item={item_id}",
                "params": {"item_id": item_id},
                "blocked": [],
                "count": 1,
            }
        roles = observation.get("input_roles") or {}
        bridge_role = str(roles.get(name) or "")
        mapped_role = str(controls_cache.BRIDGE_ROLES.get(bridge_role) or bridge_role)
        batch = int(raw_params.get("count") or 1)
        params: dict[str, Any] = {"name": name}
        if mapped_role:
            params["role"] = mapped_role
        if batch > 1:
            params["batch"] = True
        key = f"input:{name}" + (":batch" if batch > 1 else "")
        role_note = f" role={mapped_role}" if mapped_role else ""
        batch_note = " (batch)" if batch > 1 else ""
        return {
            "key": key,
            "verb": "input",
            "target_kind": "input",
            "exact_target": True,
            "text": f"input name={name}{role_note}{batch_note}",
            "params": params,
            "blocked": [],
            "count": 1,
        }

    if verb in ("ui_click", "ui_scroll", "ui_text", "ui_drag"):
        ent = entity or {}
        detail = ent.get("state") or {}
        node_path = situation.node(ent) if ent else str(args.get("target_id") or "ui")
        panel = str(detail.get("role") or "")
        item_id = str(detail.get("item_id") or "")
        label = str(ent.get("label") or "").strip()[:60]
        blocked = options._entity_blockers(ent) if ent else []

        params = {"node": node_path}
        if panel:
            params["panel"] = panel
        if item_id:
            params["item_id"] = item_id
        if label and label not in node_path:
            params["label"] = label

        if verb == "ui_click":
            button = str(raw_params.get("button") or "left")
            params["button"] = button
            if item_id:
                key_parts = ["ui_click", panel or node_path, item_id, button]
            else:
                distinct_label = (
                    label
                    if label
                    and not options.auto_name(label)
                    and not options._is_instance_label(ent, label)
                    and label.casefold() not in node_path.casefold()
                    else ""
                )
                key_parts = ["ui_click", panel, node_path, distinct_label, button]
            desc_parts = [f"ui_click button={button}"]
            if panel:
                desc_parts.append(f"panel={panel}")
            if item_id:
                cost = detail.get("cost")
                cnt = detail.get("count")
                extra = f"(${cost})" if panel == "stock" and cost is not None else (f"(x{cnt})" if cnt is not None else "")
                desc_parts.append(f"item={item_id}{extra}")
            else:
                desc_parts.append(f"node={node_path}")
                if label and label.casefold() not in node_path.casefold():
                    desc_parts.append(f"label={label}")
        elif verb == "ui_scroll":
            direction = int(raw_params.get("direction") or 1)
            dir_name = "up" if direction < 0 else "down"
            params["direction"] = dir_name
            key_parts = ["ui_scroll", panel or node_path, dir_name]
            desc_parts = [f"ui_scroll dir={dir_name} node={node_path}"]
        elif verb == "ui_text":
            source = _typed_value_source(str(raw_params.get("text") or ""), context)
            params["text_source"] = source
            key_parts = ["ui_text", node_path, source]
            desc_parts = [f"ui_text node={node_path} source={source}"]
        else:
            key_parts = ["ui_drag", panel or node_path, item_id or node_path]
            desc_parts = [f"ui_drag node={node_path}" + (f" item={item_id}" if item_id else "")]

        if blocked:
            desc_parts.append(f"[blocked: {', '.join(blocked[:2])}]")
        return {
            "key": ":".join(p.casefold() for p in key_parts if p)[:240],
            "verb": verb,
            "target_kind": "ui",
            "exact_target": True,
            "text": " ".join(desc_parts)[:320],
            "params": params,
            "blocked": blocked,
            "count": 1,
        }

    ent = entity or {}
    target_kind, params, target_text = _world_target_identity(ent)
    blocked = options._entity_blockers(ent) if ent else []
    exact = _is_exact_world_entity(ent) if ent else True

    if verb == "move_to":
        for dkey in ("destination_kind", "destination_label"):
            if raw_params.get(dkey):
                params[dkey] = str(raw_params[dkey])

    key_fields = [verb, target_kind]
    for field in (
        "npc_name", "player_id", "scene", "plant_id", "item_id", "dropped_by",
        "label", "tool_required", "destination_kind", "destination_label",
    ):
        if params.get(field):
            key_fields.append(f"{field}={params[field]}")
    if blocked:
        key_fields.append("blocked=" + ",".join(sorted(blocked)))

    text = f"{verb} {target_text}"
    if verb == "move_to" and (params.get("destination_label") or params.get("destination_kind")):
        text += f" toward={params.get('destination_label') or params.get('destination_kind')}"
    if blocked:
        text += f" [blocked: {', '.join(blocked[:2])}]"

    return {
        "key": "|".join(part.casefold() for part in key_fields)[:240],
        "verb": verb,
        "target_kind": target_kind,
        "exact_target": exact,
        "text": text[:320],
        "params": params,
        "blocked": blocked,
        "count": 1,
    }


def _is_in_world(observation: dict[str, Any]) -> bool:
    raw_state = observation.get("state") or {}
    obs_player = raw_state.get("player") or {}
    return bool((raw_state.get("facts") or {}).get("player_can_act")) and obs_player.get("activity") == "idle_or_walking"


def build_candidates(
    context: dict[str, Any],
    *,
    groups: list[dict[str, Any]] | None = None,
    focused_only: bool = False,
) -> list[dict[str, Any]]:
    """Build the deduplicated, action-level candidate list from a live ASHAD decision context."""
    observation = context["observation"]
    in_world = _is_in_world(observation)

    action_groups = groups if groups is not None else options.action_groups(context)
    if focused_only:
        focused = options.focused(action_groups, context)
        if focused:
            action_groups = focused

    by_key: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for group in action_groups:
        entity = group.get("evidence")
        if in_world and isinstance(entity, dict) and entity.get("kind") == "ui" and not entity.get("window"):
            continue
        for action in group.get("actions") or ():
            cand = canonicalize_action(action, entity, observation, context)
            if cand is None:
                continue
            key = cand["key"]
            if key in by_key:
                by_key[key]["count"] += 1
            else:
                by_key[key] = cand
                order.append(key)

    result: list[dict[str, Any]] = []
    for key in order:
        cand = by_key[key]
        if cand["count"] > 1 and not cand["exact_target"] and f"({cand['count']} visible)" not in cand["text"]:
            cand["text"] = f"{cand['text']} ({cand['count']} visible)"[:320]
        result.append(cand)
    return result


def _compact_check(check: dict[str, Any] | None) -> str:
    if not isinstance(check, dict) or not check.get("fact"):
        return ""
    args = ",".join(f"{a.get('name')}={a.get('value')}" for a in (check.get("args") or ()) if isinstance(a, dict))
    return f"{check['fact']}({args}) {check.get('op', '')} {check.get('value')}".strip()


def _compact_step(step: dict[str, Any]) -> str:
    ctrl = str(step.get("control") or "?")
    parts = [ctrl]
    if step.get("item"):
        parts.append(f"item={step['item']}")
    if step.get("targets"):
        parts.append(str(step["targets"]))
    cnt = step.get("count")
    if cnt not in (None, 1):
        parts.append(f"x{cnt}")
    return " ".join(parts)


def extract_compact_state(context: dict[str, Any]) -> dict[str, Any]:
    """Extract the compact, runtime-aligned decision state seen by Model 2."""
    obs = context["observation"]
    raw_state = obs.get("state") or {}
    obs_player = raw_state.get("player") or {}
    fact_vals = raw_state.get("facts") or {}
    block = timescale.prompt_block(context)

    current_goal = block.get("current_goal") or {}
    goal_summary: dict[str, Any] = {
        "objective": str(current_goal.get("objective") or "")[:180],
        "kind": str(current_goal.get("kind") or ""),
        "check": _compact_check(current_goal.get("completion")),
        "measured": current_goal.get("measured"),
        "steps": [_compact_step(s) for s in (current_goal.get("steps") or ())[:MAX_GOAL_STEPS] if isinstance(s, dict)],
    }
    if current_goal.get("transfer"):
        goal_summary["transfer"] = current_goal["transfer"]

    goal_path = block.get("goal_path") or []
    parent_summary = None
    for ancestor in reversed(goal_path):
        if isinstance(ancestor, dict) and ancestor.get("id") != current_goal.get("id"):
            parent_summary = {
                "objective": str(ancestor.get("objective") or "")[:140],
                "check": _compact_check(ancestor.get("completion")),
                "measured": ancestor.get("measured"),
            }
            break

    hotbar = [
        f"{slot['item_id']}:{slot.get('count', 1)}"
        for slot in (obs_player.get("hotbar") or ())
        if isinstance(slot, dict) and slot.get("item_id")
    ]
    held_counts = facts.held_counts(obs) or {}
    inv_sorted = sorted(
        ((str(k), int(v)) for k, v in held_counts.items() if type(v) in (int, float) and int(v) > 0),
        key=lambda kv: (-kv[1], kv[0]),
    )[:MAX_INVENTORY_ITEMS]

    closest_id = obs_player.get("closest_target")
    closest_summary = ""
    if closest_id:
        ent = next((e for e in (obs.get("entities") or ()) if e.get("id") == closest_id), None)
        if ent:
            _, _, closest_summary = _world_target_identity(ent)

    player_summary: dict[str, Any] = {
        "id": str((block.get("player") or {}).get("id") or obs.get("player_id") or "player-1"),
        "island": str(obs_player.get("island") or obs_player.get("zone") or ""),
        "activity": str(obs_player.get("activity") or ""),
        "ready": bool(obs.get("ready")),
        "can_act": bool(fact_vals.get("player_can_act")),
        "held": options.held_item(obs),
        "hotbar": hotbar,
        "inventory": dict(inv_sorted),
    }
    if closest_summary:
        player_summary["closest"] = closest_summary

    held_use = raw_state.get("held_use") or {}
    held_use_summary = (
        {
            "item_id": str(held_use.get("item_id") or ""),
            "action": str(held_use.get("action") or ""),
            "placement": bool(held_use.get("placement")),
        }
        if held_use.get("available") and held_use.get("item_id")
        else None
    )

    unlocked_islands = sorted(
        str(k) for k, v in (fact_vals.get("island_unlocked") or {}).items() if v
    )
    placed_stations = {
        str(k): int(v)
        for k, v in sorted((fact_vals.get("object_count") or {}).items())
        if type(v) in (int, float) and int(v) > 0
    }
    farm: dict[str, Any] = {}
    for fkey in ("tiles_tilled", "tiles_watered"):
        val = fact_vals.get(fkey)
        if type(val) in (int, float) and int(val) > 0:
            farm[fkey] = int(val)
    for fkey in ("crops_planted", "crops_watered", "crops_harvestable"):
        raw_map = fact_vals.get(fkey)
        if isinstance(raw_map, dict):
            nz = {str(k): int(v) for k, v in sorted(raw_map.items()) if type(v) in (int, float) and int(v) > 0}
            if nz:
                farm[fkey] = nz

    world_summary: dict[str, Any] = {}
    if type(fact_vals.get("money")) in (int, float):
        world_summary["money"] = int(fact_vals["money"])
    if type(fact_vals.get("island_tokens")) in (int, float):
        world_summary["tokens"] = int(fact_vals["island_tokens"])
    if unlocked_islands:
        world_summary["islands"] = unlocked_islands
    if placed_stations:
        world_summary["stations"] = placed_stations
    if farm:
        world_summary["farm"] = farm

    windows = [
        {
            k: w.get(k)
            for k in ("kind", "tab", "owner", "title")
            if w.get(k) not in (None, "")
        }
        for w in (raw_state.get("windows") or ())
        if isinstance(w, dict)
    ]
    text_seq = raw_state.get("text_sequence") or {}
    text_seq_summary = {
        k: text_seq[k]
        for k in ("id", "page", "pages", "reveal_complete", "can_advance")
        if k in text_seq
    }
    screen_labels: list[str] = []
    seen_labels: set[str] = set()
    for ent in obs.get("entities") or ():
        if ent.get("kind") == "ui" and not ent.get("actions"):
            lbl = str(ent.get("label") or "").strip()
            if lbl and lbl not in seen_labels and len(lbl) <= 80:
                seen_labels.add(lbl)
                screen_labels.append(lbl)
                if len(screen_labels) >= MAX_SCREEN_LABELS:
                    break

    ui_summary: dict[str, Any] = {}
    if windows:
        ui_summary["windows"] = windows
    if text_seq_summary:
        ui_summary["text_sequence"] = text_seq_summary
    if screen_labels:
        ui_summary["labels"] = screen_labels

    recent: list[dict[str, Any]] = []
    for item in (block.get("short_window") or ())[-MAX_RECENT_ACTIONS:]:
        if not isinstance(item, dict):
            continue
        entry = {
            k: item[k]
            for k in ("verb", "target", "status", "effect", "code", "measured")
            if item.get(k) not in (None, "", {})
        }
        if entry:
            recent.append(entry)

    compact: dict[str, Any] = {
        "goal": goal_summary,
        "player": player_summary,
    }
    if parent_summary:
        compact["parent_goal"] = parent_summary
    if held_use_summary:
        compact["held_use"] = held_use_summary
    if world_summary:
        compact["world"] = world_summary
    if ui_summary:
        compact["ui"] = ui_summary
    if block.get("team_context"):
        compact["team"] = block["team_context"]
    if block.get("transfer_give"):
        compact["transfer_give"] = block["transfer_give"]
    if recent:
        compact["recent"] = recent
    return compact


def render_state_text(state: dict[str, Any]) -> str:
    """Serialize compact Model 2 state into a concise, deterministic text block."""
    lines: list[str] = []
    goal = state.get("goal") or {}
    lines.append(f"GOAL: {goal.get('objective') or '(none)'}")
    if goal.get("check"):
        meas = f" | measured={goal['measured']}" if goal.get("measured") is not None else ""
        lines.append(f"CHECK: {goal['check']}{meas}")
    if goal.get("steps"):
        lines.append("STEPS: " + " ; ".join(goal["steps"]))
    if goal.get("transfer"):
        x = goal["transfer"]
        lines.append(f"TRANSFER: {x.get('giver')}->{x.get('receiver')} {x.get('count')}x {x.get('item_id')}")

    parent = state.get("parent_goal")
    if parent:
        pchk = f" ({parent['check']})" if parent.get("check") else ""
        lines.append(f"PARENT: {parent.get('objective', '')}{pchk}")

    player = state.get("player") or {}
    p_bits = [
        f"id={player.get('id', 'player-1')}",
        f"ready={player.get('ready')}",
        f"can_act={player.get('can_act')}",
    ]
    if player.get("island"):
        p_bits.append(f"island={player['island']}")
    if player.get("activity"):
        p_bits.append(f"activity={player['activity']}")
    if player.get("held"):
        p_bits.append(f"held={player['held']}")
    if player.get("closest"):
        p_bits.append(f"closest=({player['closest']})")
    lines.append("PLAYER: " + " ".join(p_bits))

    if player.get("hotbar"):
        lines.append("HOTBAR: " + ", ".join(player["hotbar"]))
    if player.get("inventory"):
        inv_str = ", ".join(f"{k}:{v}" for k, v in player["inventory"].items())
        lines.append(f"INV: {inv_str}")

    hu = state.get("held_use")
    if hu:
        lines.append(f"HELD_USE: action={hu['action']} item={hu['item_id']} placement={hu['placement']}")

    world = state.get("world") or {}
    w_bits: list[str] = []
    if "money" in world:
        w_bits.append(f"money={world['money']}")
    if "tokens" in world:
        w_bits.append(f"tokens={world['tokens']}")
    if world.get("islands"):
        w_bits.append("islands=" + ",".join(world["islands"]))
    if world.get("stations"):
        w_bits.append("stations=" + ",".join(f"{k}:{v}" for k, v in world["stations"].items()))
    if w_bits:
        lines.append("WORLD: " + " ".join(w_bits))
    if world.get("farm"):
        f_bits = []
        for fk, fv in world["farm"].items():
            if isinstance(fv, dict):
                f_bits.append(f"{fk}=" + ",".join(f"{k}:{v}" for k, v in fv.items()))
            else:
                f_bits.append(f"{fk}={fv}")
        lines.append("FARM: " + " ".join(f_bits))

    ui = state.get("ui") or {}
    if ui.get("windows"):
        win_str = "; ".join(
            ",".join(f"{k}={v}" for k, v in w.items()) for w in ui["windows"]
        )
        lines.append(f"WINDOWS: {win_str}")
    if ui.get("text_sequence"):
        ts = ui["text_sequence"]
        lines.append("TEXT_SEQ: " + " ".join(f"{k}={v}" for k, v in ts.items()))
    if ui.get("labels"):
        lines.append("UI_TEXT: " + " | ".join(ui["labels"]))

    if state.get("transfer_give"):
        tg = state["transfer_give"]
        lines.append(
            f"XFER_GIVE: item={tg.get('item_id')} rem={tg.get('remaining')} to={tg.get('receiver')}"
        )

    team = state.get("team")
    if isinstance(team, dict):
        mates = team.get("teammates") or {}
        if isinstance(mates, dict) and mates:
            mate_strs = []
            for mid, info in sorted(mates.items()):
                if not isinstance(info, dict):
                    continue
                bits = [str(mid)]
                if info.get("location"):
                    bits.append(f"loc={info['location']}")
                if info.get("in_range") is not None:
                    bits.append(f"in_range={bool(info['in_range'])}")
                if info.get("selected_item"):
                    bits.append(f"held={info['selected_item']}")
                mate_strs.append(" ".join(bits))
            if mate_strs:
                lines.append("TEAM: " + " ; ".join(mate_strs))

    recent = state.get("recent") or []
    if recent:
        rec_strs = []
        for r in recent:
            tgt = f" {r['target']}" if r.get("target") else ""
            code = f"/{r['code']}" if r.get("code") else ""
            eff = f"/{r['effect']}" if r.get("effect") else ""
            rec_strs.append(f"{r.get('verb', '?')}{tgt}->{r.get('status', '?')}{eff}{code}")
        lines.append("RECENT: " + " ; ".join(rec_strs))

    return "\n".join(lines)


def _normalize_coord(raw: Any) -> tuple[float, ...] | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw[:3]):
        return tuple(round(float(v), 2) for v in raw[:3])
    if isinstance(raw, dict):
        xs = [raw.get(k) for k in ("x", "y", "z") if isinstance(raw.get(k), (int, float)) and not isinstance(raw.get(k), bool)]
        if len(xs) >= 2:
            return tuple(round(float(v), 2) for v in xs)
    return None


def _extract_player_position(obs: dict[str, Any] | None) -> tuple[float, ...] | None:
    if not isinstance(obs, dict):
        return None
    state = obs.get("state") or {}
    for src in (state.get("player") or {}, (state.get("pose") or {}).get("player") or {}):
        if not isinstance(src, dict):
            continue
        for key in POSITION_KEYS:
            coord = _normalize_coord(src.get(key))
            if coord is not None:
                return coord
    return None


def _spatial_progressed(before_obs: dict[str, Any], after_obs: dict[str, Any] | None) -> bool:
    if after_obs is None:
        return False
    b_pos = _extract_player_position(before_obs)
    a_pos = _extract_player_position(after_obs)
    if b_pos is not None and a_pos is not None:
        return b_pos != a_pos

    b_state = before_obs.get("state") or {}
    a_state = after_obs.get("state") or {}
    b_player = b_state.get("player") or {}
    a_player = a_state.get("player") or {}
    if (b_player.get("island") or b_player.get("zone")) != (a_player.get("island") or a_player.get("zone")):
        return True
    if b_player.get("closest_target") != a_player.get("closest_target"):
        return True
    if b_player.get("selected_target_id") != a_player.get("selected_target_id"):
        return True
    b_facts = b_state.get("facts") or {}
    a_facts = a_state.get("facts") or {}
    if (b_facts.get("object_in_range") or {}) != (a_facts.get("object_in_range") or {}):
        return True

    b_ents = {
        e["id"]: e
        for e in (before_obs.get("entities") or ())
        if isinstance(e, dict) and e.get("kind") != "ui" and "id" in e
    }
    a_ents = {
        e["id"]: e
        for e in (after_obs.get("entities") or ())
        if isinstance(e, dict) and e.get("kind") != "ui" and "id" in e
    }
    if set(b_ents) != set(a_ents):
        return True
    for eid, b_ent in b_ents.items():
        a_ent = a_ents[eid]
        b_det = b_ent.get("state") or {}
        a_det = a_ent.get("state") or {}
        if (
            b_det.get("in_range") != a_det.get("in_range")
            or b_det.get("off_screen") != a_det.get("off_screen")
            or (b_ent.get("actions") or []) != (a_ent.get("actions") or [])
        ):
            return True
    return False


def evaluate_progress(
    goal: dict[str, Any] | None,
    before_obs: dict[str, Any] | None,
    after_obs: dict[str, Any] | None,
    *,
    is_wait: bool = False,
) -> dict[str, bool]:
    """Measure goal, UI, world, and spatial progression between pre- and post-action observations."""
    if not isinstance(before_obs, dict) or not isinstance(after_obs, dict):
        return {
            "goal_progressed": False,
            "ui_progressed": False,
            "world_progressed": False,
            "spatial_progressed": False,
            "progressed": False,
        }

    goal_progressed = False
    check = (goal or {}).get("completion")
    if isinstance(check, dict) and check.get("fact"):
        b_met, b_val = agenda.measure(check, before_obs)
        a_met, a_val = agenda.measure(check, after_obs)
        goal_progressed = (b_met != a_met) or (b_val != a_val)

    b_state = before_obs.get("state") or {}
    a_state = after_obs.get("state") or {}
    ui_progressed = (
        situation.screen_nodes(before_obs) != situation.screen_nodes(after_obs)
        or (b_state.get("text_sequence") or {}) != (a_state.get("text_sequence") or {})
        or (b_state.get("windows") or []) != (a_state.get("windows") or [])
    )

    b_facts = b_state.get("facts") or {}
    a_facts = a_state.get("facts") or {}
    b_player = b_state.get("player") or {}
    a_player = a_state.get("player") or {}
    world_progressed = (
        bool(before_obs.get("ready")) != bool(after_obs.get("ready"))
        or bool(b_facts.get("player_can_act")) != bool(a_facts.get("player_can_act"))
        or bool(b_facts.get("world_ready")) != bool(a_facts.get("world_ready"))
        or options.held_item(before_obs) != options.held_item(after_obs)
        or (facts.held_counts(before_obs) or {}) != (facts.held_counts(after_obs) or {})
        or (b_player.get("island") or b_player.get("zone")) != (a_player.get("island") or a_player.get("zone"))
    )
    if not world_progressed and not is_wait:
        world_progressed = any(b_facts.get(fkey) != a_facts.get(fkey) for fkey in PROGRESS_FACT_KEYS)

    spatial_progressed = _spatial_progressed(before_obs, after_obs)
    progressed = goal_progressed or ui_progressed or world_progressed or (spatial_progressed and not is_wait)
    return {
        "goal_progressed": goal_progressed,
        "ui_progressed": ui_progressed,
        "world_progressed": world_progressed,
        "spatial_progressed": spatial_progressed,
        "progressed": progressed,
    }


def build_turn_payload(
    context: dict[str, Any],
    action: dict[str, Any],
    *,
    target_entity: dict[str, Any] | None = None,
    groups: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Build compact state, state_text, candidates, chosen_key, chosen_index, and resolved action."""
    observation = context["observation"]
    entity = target_entity
    if entity is None:
        tid = (action.get("args") or {}).get("target_id")
        if tid:
            entity = next((e for e in (observation.get("entities") or ()) if e.get("id") == tid), None)

    chosen = canonicalize_action(action, entity, observation, context)
    if chosen is None:
        return None

    candidates = build_candidates(context, groups=groups)
    chosen_index = next((idx for idx, cand in enumerate(candidates) if cand["key"] == chosen["key"]), None)
    state = extract_compact_state(context)
    state_text = render_state_text(state)

    return {
        "observation_id": observation.get("observation_id") or "",
        "state": state,
        "state_text": state_text,
        "candidates": candidates,
        "chosen_key": chosen["key"],
        "chosen_index": chosen_index,
        "action": {
            "tool": action.get("tool"),
            "args": dict(action.get("args") or {}),
        },
    }
