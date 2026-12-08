"""Build Model 2 ranked-choice datasets from ASHAD run folders.

Reads ASHAD run directories (`decisions.jsonl`, `actions.jsonl`, `world.jsonl`, optional
`workers/<player>/events.jsonl`), reconstructs exact runtime compact states and legal
action-level candidate lists via vendored ASHAD picker logic, filters idle / no_effect /
failed / blind-move-loop turns, attaches outcome-based negatives, and splits strictly by run.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any

from vendor import facts
from vendor.actor import agenda
from vendor.actor.picker import options, situation
from gym.review_csv import read_jsonl, write_json, write_jsonl

from .schema import CandidateAction, DecisionOutcome, DecisionRow
from .state import (
    build_candidates,
    canonicalize_action,
    extract_compact_state,
    render_state_text,
    render_turn_prompt,
)

CARDINAL_MOVE_INPUTS = frozenset({"move_up", "move_down", "move_left", "move_right"})
OPPOSITE_MOVES = {
    "move_up": "move_down",
    "move_down": "move_up",
    "move_left": "move_right",
    "move_right": "move_left",
}
FAILED_STATUSES = frozenset({"failed", "rejected", "expired", "cancelled", "unknown"})
UNSETTLED_STATUSES = frozenset({"running", "accepted"})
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
DEFAULT_TOKENIZER = "Qwen/Qwen3.5-0.8B"


def default_ashad_runs_dir() -> Path:
    """Return ASHAD Desktop's default controller runs directory on this OS."""
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "ASHAD" / "controller" / "runs"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "ASHAD" / "controller" / "runs"


def discover_run_dirs(paths: list[Path]) -> list[Path]:
    """Expand a list of run folders or parent `runs/` directories into sorted unique run paths."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = raw.expanduser().resolve()
        if not path.is_dir():
            continue
        if (path / "decisions.jsonl").is_file() or (path / "ledger.jsonl").is_file():
            if path not in seen:
                seen.add(path)
                found.append(path)
            continue
        for child in sorted(path.iterdir()):
            if child.is_dir() and ((child / "decisions.jsonl").is_file() or (child / "ledger.jsonl").is_file()):
                resolved = child.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
    return found


def reconstruct_world_observations(world_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Reconstruct full observations keyed by `observation_id` from `world.jsonl` snapshot/diff records.

    Returns `(obs_by_id, obs_order_by_player)`.
    """
    obs_by_id: dict[str, dict[str, Any]] = {}
    order_by_player: dict[str, list[str]] = defaultdict(list)
    cur_by_player: dict[str, dict[str, Any]] = {}
    if not world_path.is_file():
        return obs_by_id, order_by_player

    with world_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = str(rec.get("player_id") or "")
            oid = str(rec.get("observation_id") or "")
            kind = rec.get("kind")
            if kind == "snapshot" and isinstance(rec.get("observation"), dict):
                obs = copy.deepcopy(rec["observation"])
                cur_by_player[pid] = obs
                if oid:
                    obs_by_id[oid] = copy.deepcopy(obs)
                    order_by_player[pid].append(oid)
            elif kind == "diff" and pid in cur_by_player:
                obs = cur_by_player[pid]
                if oid:
                    obs["observation_id"] = oid
                if rec.get("timestamp") is not None:
                    obs["timestamp"] = rec["timestamp"]
                state = obs.setdefault("state", {})
                for key, val in (rec.get("changed") or {}).items():
                    state[key] = copy.deepcopy(val)
                for key in (rec.get("removed") or ()):
                    state.pop(key, None)
                ents = {
                    e["id"]: e
                    for e in (obs.get("entities") or ())
                    if isinstance(e, dict) and "id" in e
                }
                ediff = rec.get("entities") or {}
                for rid in (ediff.get("removed") or ()):
                    ents.pop(rid, None)
                for e in (ediff.get("added") or ()):
                    if isinstance(e, dict) and "id" in e:
                        ents[e["id"]] = copy.deepcopy(e)
                for e in (ediff.get("changed") or ()):
                    if isinstance(e, dict) and "id" in e:
                        ents[e["id"]] = copy.deepcopy(e)
                obs["entities"] = list(ents.values())
                if oid:
                    obs_by_id[oid] = copy.deepcopy(obs)
                    order_by_player[pid].append(oid)
    return obs_by_id, order_by_player


def _load_run_events(run_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Load decision events, action events, and worker event counts from one run folder."""
    decisions_path = run_dir / "decisions.jsonl"
    actions_path = run_dir / "actions.jsonl"
    if decisions_path.is_file():
        dec_events = read_jsonl(decisions_path)
        act_events = read_jsonl(actions_path) if actions_path.is_file() else []
    else:
        ledger = read_jsonl(run_dir / "ledger.jsonl")
        dec_kinds = {"structured_decision_context", "decision_selected", "timescale_reset"}
        act_kinds = {"structured_action_intent", "structured_action_outcome", "action_result", "batch_stopped"}
        dec_events = [e for e in ledger if e.get("kind") in dec_kinds]
        act_events = [e for e in ledger if e.get("kind") in act_kinds]

    worker_events_count = 0
    workers_dir = run_dir / "workers"
    if workers_dir.is_dir():
        for ev_path in workers_dir.glob("*/events.jsonl"):
            with ev_path.open("r", encoding="utf-8", errors="replace") as fh:
                worker_events_count += sum(1 for line in fh if line.strip())
    return dec_events, act_events, worker_events_count


def _merge_observation(ctx_obs: dict[str, Any] | None, world_obs: dict[str, Any] | None) -> dict[str, Any] | None:
    """Merge live per-turn fields from `decisions.jsonl` with full entities/state from `world.jsonl`.

    `world.jsonl` diffs `state` and `entities` only, so per-turn top-level fields (`inputs`,
    `input_roles`, `unavailable_inputs`, `ready`) come from `structured_decision_context`.
    """
    if not isinstance(ctx_obs, dict) and not isinstance(world_obs, dict):
        return None
    if not isinstance(world_obs, dict):
        return copy.deepcopy(ctx_obs)
    if not isinstance(ctx_obs, dict):
        return copy.deepcopy(world_obs)

    merged = copy.deepcopy(world_obs)
    for key in ("inputs", "input_roles", "unavailable_inputs", "ready", "complete", "active_action", "game", "player_id"):
        if key in ctx_obs:
            merged[key] = copy.deepcopy(ctx_obs[key])
    # Prefer ctx_obs entities: Actor.decision_context logs prompt_observation(seen) with exact runtime order and screen_view.
    if ctx_obs.get("entities"):
        merged["entities"] = copy.deepcopy(ctx_obs["entities"])
    # Overlay any newer state fields from ctx_obs while retaining full world_obs state
    w_state = merged.setdefault("state", {})
    for skey, sval in (ctx_obs.get("state") or {}).items():
        if skey != "items":
            w_state[skey] = copy.deepcopy(sval)
    return merged


def _reconstruct_context(ctx_payload: dict[str, Any], full_obs: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the full decision context dict matching `Actor.decision_context` at runtime."""
    prompt_ctx = ctx_payload.get("prompt_context") or {}
    extra_ctx = ctx_payload.get("context") or {}
    merged: dict[str, Any] = {**extra_ctx, **prompt_ctx}
    merged["observation"] = full_obs
    if "player" not in merged or not isinstance(merged["player"], dict):
        merged["player"] = {"id": ctx_payload.get("player_id") or full_obs.get("player_id") or "player-1"}
    return merged


def _situation_hash(goal: dict[str, Any] | None, obs: dict[str, Any]) -> str:
    sig = situation.signature((goal or {}).get("completion"), obs)
    raw = json.dumps(sig, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _normalize_coord(raw: Any) -> tuple[float, ...] | None:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw[:3]):
        return tuple(round(float(v), 2) for v in raw[:3])
    if isinstance(raw, dict):
        xs = [raw.get(k) for k in ("x", "y", "z") if isinstance(raw.get(k), (int, float)) and not isinstance(raw.get(k), bool)]
        if len(xs) >= 2:
            return tuple(round(float(v), 2) for v in xs)
    return None


def _extract_player_position(obs: dict[str, Any] | None) -> tuple[float, ...] | None:
    """Return logged player coordinates when present in `state.player` or `state.pose.player`."""
    if not isinstance(obs, dict):
        return None
    state = obs.get("state") or {}
    sources = (
        state.get("player") or {},
        (state.get("pose") or {}).get("player") or {},
    )
    for src in sources:
        if not isinstance(src, dict):
            continue
        for key in POSITION_KEYS:
            coord = _normalize_coord(src.get(key))
            if coord is not None:
                return coord
    return None


def _spatial_state_changed(
    before_obs: dict[str, Any],
    after_obs: dict[str, Any] | None,
) -> bool:
    """True when player position or same-island spatial/visibility state changed between observations."""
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


def _world_or_ui_progressed(
    goal: dict[str, Any] | None,
    before_obs: dict[str, Any],
    after_obs: dict[str, Any] | None,
    *,
    include_shared_world_facts: bool = True,
) -> bool:
    """True when goal check, UI screen/windows/dialogue, readiness, held item, inventory, island, or world facts changed.

    Pass `include_shared_world_facts=False` for `wait_for_change` so a teammate's farming/building
    in multiplayer does not make this player's idle wait look like progress.
    """
    if after_obs is None:
        return False
    check = (goal or {}).get("completion")
    if isinstance(check, dict) and check.get("fact"):
        b_met, b_val = agenda.measure(check, before_obs)
        a_met, a_val = agenda.measure(check, after_obs)
        if b_met != a_met or b_val != a_val:
            return True
    b_state = before_obs.get("state") or {}
    a_state = after_obs.get("state") or {}
    if bool(b_state.get("ready")) != bool(a_state.get("ready")):
        return True
    b_facts = b_state.get("facts") or {}
    a_facts = a_state.get("facts") or {}
    if bool(b_facts.get("player_can_act")) != bool(a_facts.get("player_can_act")):
        return True
    if bool(b_facts.get("world_ready")) != bool(a_facts.get("world_ready")):
        return True
    if include_shared_world_facts:
        for fkey in PROGRESS_FACT_KEYS:
            if b_facts.get(fkey) != a_facts.get(fkey):
                return True
    if situation.screen_nodes(before_obs) != situation.screen_nodes(after_obs):
        return True
    if (b_state.get("text_sequence") or {}) != (a_state.get("text_sequence") or {}):
        return True
    if (b_state.get("windows") or []) != (a_state.get("windows") or []):
        return True
    if options.held_item(before_obs) != options.held_item(after_obs):
        return True
    if (facts.held_counts(before_obs) or {}) != (facts.held_counts(after_obs) or {}):
        return True
    b_player = b_state.get("player") or {}
    a_player = a_state.get("player") or {}
    if (b_player.get("island") or b_player.get("zone")) != (a_player.get("island") or a_player.get("zone")):
        return True
    return False


def _observations_progressed(
    goal: dict[str, Any] | None,
    before_obs: dict[str, Any],
    after_obs: dict[str, Any] | None,
) -> bool:
    """True when goal, UI, readiness, inventory, world facts, or player position/spatial state changed."""
    return _world_or_ui_progressed(goal, before_obs, after_obs) or _spatial_state_changed(before_obs, after_obs)


def _is_cardinal_move(cand: CandidateAction) -> str | None:
    if cand.verb == "input":
        name = str(cand.params.get("name") or "")
        if name in CARDINAL_MOVE_INPUTS:
            return name
    return None


def _short_window_negative_keys(
    context: dict[str, Any],
    candidates: list[CandidateAction],
) -> set[str]:
    """Map recent failed / no_effect entries in `short_window` to matching candidate keys."""
    neg_keys: set[str] = set()
    by_verb_target: dict[tuple[str, str], list[str]] = defaultdict(list)
    by_verb_name: dict[tuple[str, str], list[str]] = defaultdict(list)

    for cand in candidates:
        for field in ("label", "scene", "item_id", "plant_id", "npc_name", "node", "player_id"):
            val = cand.params.get(field)
            if val:
                by_verb_target[(cand.verb, str(val).casefold())].append(cand.key)
        if cand.verb == "input" and cand.params.get("name"):
            by_verb_name[("input", str(cand.params["name"]).casefold())].append(cand.key)
        if cand.verb == "select" and cand.params.get("item_id"):
            by_verb_name[("select", str(cand.params["item_id"]).casefold())].append(cand.key)

    for past in context.get("short_window") or ():
        if not isinstance(past, dict):
            continue
        verb = str(past.get("verb") or "")
        params = past.get("parameters") or {}
        matched_keys: set[str] = set()
        if verb == "input" and params.get("name"):
            matched_keys.update(by_verb_name.get(("input", str(params["name"]).casefold()), ()))
        target = str(past.get("target") or "").casefold()
        if target:
            for (cv, ctok), keys in by_verb_target.items():
                if cv == verb and (ctok == target or ctok in target):
                    matched_keys.update(keys)
        if not matched_keys:
            continue
        is_bad = past.get("status") in FAILED_STATUSES or past.get("effect") == "no_effect" or past.get("code") == "no_path"
        if is_bad:
            neg_keys.update(matched_keys)
        elif past.get("status") == "completed" and past.get("effect") != "no_effect":
            neg_keys.difference_update(matched_keys)
    return neg_keys


def _index_action_outcomes(
    act_events: list[dict[str, Any]],
) -> tuple[list[int], list[tuple[int, str, str, str]], dict[str, dict[str, Any]]]:
    """Index action intents by seq and final settled outcomes by action_id."""
    outcome_by_action_id: dict[str, dict[str, Any]] = {}
    intent_by_seq: list[tuple[int, str, str, str]] = []
    for ev in act_events:
        kind = ev.get("kind")
        payload = ev.get("payload") or {}
        if kind == "structured_action_intent":
            aid = str(payload.get("action_id") or "")
            if aid:
                intent_by_seq.append((
                    int(ev.get("seq") or 0),
                    str(payload.get("player_id") or ""),
                    str(payload.get("source_observation") or ""),
                    aid,
                ))
        elif kind == "structured_action_outcome":
            res = payload.get("result") or {}
            aid = str(res.get("action_id") or payload.get("action_id") or "")
            if aid:
                outcome_by_action_id[aid] = res
        elif kind == "action_result":
            res = payload.get("result") or {}
            aid = str(payload.get("action_id") or res.get("action_id") or "")
            if aid and aid not in outcome_by_action_id:
                outcome_by_action_id[aid] = res

    intent_by_seq.sort(key=lambda item: item[0])
    intent_seqs = [item[0] for item in intent_by_seq]
    return intent_seqs, intent_by_seq, outcome_by_action_id


def _find_action_outcome(
    intent_seqs: list[int],
    intent_by_seq: list[tuple[int, str, str, str]],
    outcome_by_action_id: dict[str, dict[str, Any]],
    pid: str,
    obs_id: str,
    sel_seq: int,
    next_sel_seq: int,
) -> dict[str, Any] | None:
    start = bisect_left(intent_seqs, sel_seq)
    for idx in range(start, len(intent_by_seq)):
        iseq, ipid, iobs, aid = intent_by_seq[idx]
        if iseq >= next_sel_seq:
            break
        if ipid == pid and (not obs_id or iobs == obs_id):
            return outcome_by_action_id.get(aid)
    return None


def _filter_cardinal_burst(burst: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate real cardinal movement from blind-move loops using logged position/spatial changes.

    Returns `(kept_items, dropped_items)`.
    """
    dirs = [item["cardinal"] for item in burst]
    has_world_progress = any(item["world_progressed"] for item in burst)
    oscillating = any(OPPOSITE_MOVES.get(d) in dirs for d in dirs)

    explicit_coords = [
        (_extract_player_position(item["before_obs"]), _extract_player_position(item["after_obs"]))
        for item in burst
    ]
    if all(b_pos is not None and a_pos is not None for b_pos, a_pos in explicit_coords):
        kept: list[dict[str, Any]] = []
        dropped: list[dict[str, Any]] = []
        visited: set[tuple[float, ...]] = set()
        for item, (b_pos, a_pos) in zip(burst, explicit_coords):
            assert b_pos is not None and a_pos is not None
            visited.add(b_pos)
            moved = b_pos != a_pos
            revisited = a_pos in visited
            if (not moved or revisited) and not item["world_progressed"]:
                dropped.append(item)
            else:
                item["outcome"].progressed = True
                kept.append(item)
        return kept, dropped

    if oscillating and not has_world_progress:
        return [], burst

    burst_spatial = (
        any(item["progressed"] for item in burst)
        or _spatial_state_changed(burst[0]["before_obs"], burst[-1]["after_obs"])
    )
    if burst_spatial:
        for item in burst:
            item["outcome"].progressed = True
        return burst, []
    return [], burst


def _pair_run_turns(
    run_id: str,
    dec_events: list[dict[str, Any]],
    act_events: list[dict[str, Any]],
    obs_by_id: dict[str, dict[str, Any]],
    order_by_player: dict[str, list[str]],
    *,
    focused_only: bool = False,
) -> tuple[list[DecisionRow], Counter[str], dict[str, int]]:
    """Pair decision contexts, selected actions, and outcomes into filtered DecisionRows."""
    dropped: Counter[str] = Counter()
    raw_stats = {
        "contexts": 0,
        "selections": 0,
        "kept_rows": 0,
        "rows_with_negatives": 0,
        "harvested_negatives": 0,
    }

    intent_seqs, intent_by_seq, outcome_by_action_id = _index_action_outcomes(act_events)

    # Pair each decision_selected with its immediately preceding structured_decision_context per player
    # and index ctx_obs by observation_id so after_obs merges live top-level fields too.
    latest_ctx: dict[str, dict[str, Any]] = {}
    ctx_obs_by_id: dict[str, dict[str, Any]] = {}
    raw_turns: list[dict[str, Any]] = []
    for ev in sorted(dec_events, key=lambda e: int(e.get("seq") or 0)):
        kind = ev.get("kind")
        payload = ev.get("payload") or {}
        pid = str(payload.get("player_id") or "")
        if kind == "structured_decision_context":
            raw_stats["contexts"] += 1
            latest_ctx[pid] = ev
            c_oid = str((payload.get("observation_ref") or {}).get("observation_id") or "")
            c_obs = (payload.get("context") or {}).get("observation")
            if c_oid and isinstance(c_obs, dict):
                ctx_obs_by_id[c_oid] = c_obs
        elif kind == "decision_selected":
            raw_stats["selections"] += 1
            ctx_ev = latest_ctx.get(pid)
            if ctx_ev is None:
                dropped["missing_context"] += 1
                continue
            raw_turns.append({"ctx_ev": ctx_ev, "sel_ev": ev, "player_id": pid})

    # Precompute next observation_id per player to measure post-action progression
    next_obs_id: dict[tuple[str, str], str] = {}
    for pid, oids in order_by_player.items():
        for idx in range(len(oids) - 1):
            next_obs_id[(pid, oids[idx])] = oids[idx + 1]

    # Precompute next selection seq per player to bound intent matching
    next_sel_seq_map: dict[int, int] = {}
    last_idx_by_player: dict[str, int] = {}
    for idx, turn in enumerate(raw_turns):
        pid = turn["player_id"]
        sel_seq = int(turn["sel_ev"].get("seq") or 0)
        if pid in last_idx_by_player:
            next_sel_seq_map[last_idx_by_player[pid]] = sel_seq
        last_idx_by_player[pid] = idx
    for idx in last_idx_by_player.values():
        next_sel_seq_map[idx] = 10**12

    # First pass: reconstruct, canonicalize, and evaluate outcome + cardinal movement bursts per player.
    # Harvested negatives are strictly causal: failures immediately preceding a positive turn on the
    # same situation signature (plus causal short_window failures), never leaking future failures back in time.
    prepared: list[dict[str, Any]] = []
    cardinal_burst_by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
    last_action_by_player: dict[str, tuple[str, str, bool]] = {}  # pid -> (goal_id, key, progressed)
    pending_negs_by_player: dict[str, tuple[str, set[str]]] = {}  # pid -> (sig_hash, failed_keys)

    def record_causal_negative(pid: str, sig_hash: str, key: str) -> None:
        raw_stats["harvested_negatives"] += 1
        prev = pending_negs_by_player.get(pid)
        if prev and prev[0] == sig_hash:
            prev[1].add(key)
        else:
            pending_negs_by_player[pid] = (sig_hash, {key})

    def consume_causal_negatives(pid: str, sig_hash: str) -> set[str]:
        prev = pending_negs_by_player.pop(pid, None)
        if prev and prev[0] == sig_hash:
            return set(prev[1])
        return set()

    def flush_cardinal_burst(pid: str) -> None:
        burst = cardinal_burst_by_player.pop(pid, None)
        if not burst:
            return
        kept, bad = _filter_cardinal_burst(burst)
        if kept:
            first_negs = consume_causal_negatives(pid, kept[0]["sig_hash"])
            kept[0]["causal_neg_keys"] = first_negs
            for item in kept[1:]:
                item["causal_neg_keys"] = set()
            prepared.extend(kept)
        for item in bad:
            dropped["blind_move_loop"] += 1
            record_causal_negative(pid, item["sig_hash"], item["chosen_key"])

    for idx, turn in enumerate(raw_turns):
        ctx_ev = turn["ctx_ev"]
        sel_ev = turn["sel_ev"]
        pid = turn["player_id"]
        ctx_payload = ctx_ev.get("payload") or {}
        sel_payload = sel_ev.get("payload") or {}
        sel_seq = int(sel_ev.get("seq") or 0)

        obs_id = str(
            sel_payload.get("observation_id")
            or (ctx_payload.get("observation_ref") or {}).get("observation_id")
            or ""
        )
        ctx_obs = (ctx_payload.get("context") or {}).get("observation")
        full_obs = _merge_observation(ctx_obs, obs_by_id.get(obs_id))
        if full_obs is None or not full_obs.get("entities"):
            flush_cardinal_burst(pid)
            dropped["missing_world_observation"] += 1
            continue

        action = sel_payload.get("action")
        if not isinstance(action, dict):
            flush_cardinal_burst(pid)
            dropped["missing_action"] += 1
            continue
        if action.get("tool") == "needs_instructions":
            flush_cardinal_burst(pid)
            dropped["needs_instructions"] += 1
            continue

        context = _reconstruct_context(ctx_payload, full_obs)
        goal = context.get("current_goal") or {}
        goal_id = str(goal.get("id") or "")
        sig_hash = _situation_hash(goal, full_obs)

        candidates = build_candidates(context, focused_only=focused_only)
        if len(candidates) < 2:
            flush_cardinal_burst(pid)
            dropped["trivial_menu"] += 1
            continue

        target_id = (action.get("args") or {}).get("target_id")
        target_entity = (
            next((e for e in (full_obs.get("entities") or ()) if e.get("id") == target_id), None)
            if target_id
            else None
        )
        chosen_cand = canonicalize_action(action, target_entity, full_obs, context)
        if chosen_cand is None:
            flush_cardinal_burst(pid)
            dropped["needs_instructions"] += 1
            continue

        key_to_idx = {cand.key: i for i, cand in enumerate(candidates)}
        label_idx = key_to_idx.get(chosen_cand.key)
        if label_idx is None:
            flush_cardinal_burst(pid)
            dropped["unmatched_candidate"] += 1
            continue

        after_oid = next_obs_id.get((pid, obs_id))
        after_obs = _merge_observation(ctx_obs_by_id.get(after_oid), obs_by_id.get(after_oid)) if after_oid else None
        is_wait = action.get("tool") == "wait_for_change"
        world_progressed = _world_or_ui_progressed(
            goal, full_obs, after_obs, include_shared_world_facts=not is_wait
        )
        progressed = world_progressed or _spatial_state_changed(full_obs, after_obs)

        # Evaluate outcome
        cardinal = _is_cardinal_move(chosen_cand)
        if cardinal is None:
            flush_cardinal_burst(pid)

        if is_wait:
            if not world_progressed:
                dropped["idle_wait"] += 1
                record_causal_negative(pid, sig_hash, chosen_cand.key)
                continue
            outcome_obj = DecisionOutcome(status="completed", effect="waited_progressed", code="wait", progressed=True)
        else:
            raw_out = _find_action_outcome(
                intent_seqs, intent_by_seq, outcome_by_action_id, pid, obs_id, sel_seq, next_sel_seq_map[idx]
            )
            if raw_out is None:
                flush_cardinal_burst(pid)
                dropped["missing_outcome"] += 1
                continue
            status = str(raw_out.get("status") or "unknown")
            effect = str(raw_out.get("effect") or "")
            code = str(raw_out.get("error_code") or raw_out.get("effect_code") or "")

            if status in UNSETTLED_STATUSES:
                flush_cardinal_burst(pid)
                dropped["unsettled_action"] += 1
                continue

            if status in FAILED_STATUSES:
                flush_cardinal_burst(pid)
                dropped["failed_action"] += 1
                record_causal_negative(pid, sig_hash, chosen_cand.key)
                continue

            if cardinal is not None:
                if effect == "no_effect":
                    flush_cardinal_burst(pid)
                    dropped["no_effect"] += 1
                    record_causal_negative(pid, sig_hash, chosen_cand.key)
                    continue
                cardinal_burst_by_player[pid].append({
                    "id": f"{run_id}:{pid}:{sel_seq}",
                    "run_id": run_id,
                    "player_id": pid,
                    "seq": sel_seq,
                    "observation_id": obs_id,
                    "source_engine": str(sel_payload.get("engine") or sel_payload.get("model") or "unknown"),
                    "context": context,
                    "sig_hash": sig_hash,
                    "candidates": candidates,
                    "label_index": label_idx,
                    "chosen_key": chosen_cand.key,
                    "cardinal": cardinal,
                    "before_obs": full_obs,
                    "after_obs": after_obs,
                    "world_progressed": world_progressed,
                    "progressed": progressed,
                    "outcome": DecisionOutcome(
                        status=status,
                        effect=effect or "applied",
                        code=code,
                        progressed=progressed,
                    ),
                })
                continue

            if effect == "no_effect" or (effect in ("", "unknown") and not progressed):
                dropped["no_effect"] += 1
                record_causal_negative(pid, sig_hash, chosen_cand.key)
                continue

            # Detect non-cardinal stuck repetition (same key twice in a row with no progress)
            prev_rec = last_action_by_player.get(pid)
            last_action_by_player[pid] = (goal_id, chosen_cand.key, progressed)
            if prev_rec and prev_rec == (goal_id, chosen_cand.key, False) and not progressed:
                dropped["no_progress_repeat"] += 1
                record_causal_negative(pid, sig_hash, chosen_cand.key)
                continue

            outcome_obj = DecisionOutcome(
                status=status,
                effect=effect or "applied",
                code=code,
                progressed=progressed,
            )

        causal_neg_keys = consume_causal_negatives(pid, sig_hash)
        prepared.append({
            "id": f"{run_id}:{pid}:{sel_seq}",
            "run_id": run_id,
            "player_id": pid,
            "seq": sel_seq,
            "observation_id": obs_id,
            "source_engine": str(sel_payload.get("engine") or sel_payload.get("model") or "unknown"),
            "context": context,
            "sig_hash": sig_hash,
            "candidates": candidates,
            "label_index": label_idx,
            "causal_neg_keys": causal_neg_keys,
            "outcome": outcome_obj,
        })

    for pid in list(cardinal_burst_by_player):
        flush_cardinal_burst(pid)
    prepared.sort(key=lambda item: item["seq"])

    # Second pass: materialize DecisionRows with causal same-situation + short_window negatives
    rows: list[DecisionRow] = []
    for item in prepared:
        pid = item["player_id"]
        cands: list[CandidateAction] = item["candidates"]
        label_idx: int = item["label_index"]
        key_to_idx = {cand.key: i for i, cand in enumerate(cands)}

        neg_keys = set(item.get("causal_neg_keys") or ())
        neg_keys |= _short_window_negative_keys(item["context"], cands)

        neg_indices = sorted(
            key_to_idx[k]
            for k in neg_keys
            if k in key_to_idx and key_to_idx[k] != label_idx
        )
        if neg_indices:
            raw_stats["rows_with_negatives"] += 1

        compact_state = extract_compact_state(item["context"])
        state_text = render_state_text(compact_state)
        row = DecisionRow(
            id=item["id"],
            run_id=item["run_id"],
            player_id=pid,
            seq=item["seq"],
            observation_id=item["observation_id"],
            source_engine=item["source_engine"],
            state=compact_state,
            state_text=state_text,
            candidates=cands,
            label_index=label_idx,
            negative_indices=neg_indices,
            outcome=item["outcome"],
        )
        rows.append(row)

    raw_stats["kept_rows"] = len(rows)
    return rows, dropped, raw_stats


def split_by_run(
    rows: list[DecisionRow],
    *,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[list[DecisionRow], list[DecisionRow], list[str], list[str]]:
    """Split rows strictly by `run_id` so no run appears in both train and val."""
    by_run: dict[str, list[DecisionRow]] = defaultdict(list)
    for row in rows:
        by_run[row.run_id].append(row)

    run_ids = sorted(by_run)
    if len(run_ids) < 2:
        raise ValueError(f"Need at least 2 usable runs for a run-level train/val split, got {len(run_ids)}")

    rng = random.Random(seed)
    total = len(rows)
    target_val = max(1, round(total * val_ratio))

    # Deterministic greedy search across shuffled orders to hit target_val without splitting any run
    best_val: set[str] | None = None
    best_gap = 10**9
    for _ in range(64):
        shuffled = list(run_ids)
        rng.shuffle(shuffled)
        chosen: set[str] = set()
        val_count = 0
        for rid in shuffled:
            if len(chosen) + 1 >= len(run_ids):
                break
            c = len(by_run[rid])
            if abs((val_count + c) - target_val) <= abs(val_count - target_val) or not chosen:
                chosen.add(rid)
                val_count += c
        gap = abs(val_count - target_val)
        if chosen and len(chosen) < len(run_ids) and gap < best_gap:
            best_gap = gap
            best_val = chosen

    assert best_val is not None
    train_runs = sorted(r for r in run_ids if r not in best_val)
    val_runs = sorted(best_val)
    assert set(train_runs).isdisjoint(val_runs)

    train_rows = [row for rid in train_runs for row in by_run[rid]]
    val_rows = [row for rid in val_runs for row in by_run[rid]]
    return train_rows, val_rows, train_runs, val_runs


def _percentiles(values: list[int]) -> dict[str, int | float]:
    if not values:
        return {"count": 0, "min": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0, "mean": 0.0}
    ordered = sorted(values)
    n = len(ordered)

    def pct(p: float) -> int:
        return ordered[min(n - 1, int(round((p / 100.0) * (n - 1))))]

    return {
        "count": n,
        "min": ordered[0],
        "p50": pct(50),
        "p90": pct(90),
        "p95": pct(95),
        "p99": pct(99),
        "max": ordered[-1],
        "mean": round(sum(ordered) / n, 1),
    }


def measure_length_stats(
    rows: list[DecisionRow],
    tokenizer_name: str | None = None,
) -> dict[str, Any]:
    """Compute character lengths and (when tokenizer is available) exact token length distribution."""
    prompts = [render_turn_prompt(row.state_text, row.candidates)[0] for row in rows]
    char_lens = [len(p) for p in prompts]
    cand_counts = [len(row.candidates) for row in rows]
    report: dict[str, Any] = {
        "prompt_chars": _percentiles(char_lens),
        "candidates_per_turn": _percentiles(cand_counts),
        "est_tokens_div4": _percentiles([max(1, c // 4) for c in char_lens]),
        "tokenizer": None,
        "exact_tokens": None,
    }
    if tokenizer_name:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
            tok_lens = [len(tok(p, add_special_tokens=True)["input_ids"]) for p in prompts]
            report["tokenizer"] = tokenizer_name
            report["exact_tokens"] = _percentiles(tok_lens)
        except Exception as exc:
            report["tokenizer_error"] = f"{type(exc).__name__}: {exc}"
    return report


def build_dataset(
    runs_dirs: list[Path],
    output_dir: Path,
    *,
    val_ratio: float = 0.20,
    seed: int = 42,
    focused_only: bool = False,
    tokenizer_name: str | None = None,
    write_drive_txt: bool = False,
) -> dict[str, Any]:
    """Build Model 2 train/val JSONL splits and stats from ASHAD run directories."""
    run_dirs = discover_run_dirs(runs_dirs)
    if not run_dirs:
        raise FileNotFoundError(f"No ASHAD run folders found under {[str(p) for p in runs_dirs]}")

    all_rows: list[DecisionRow] = []
    total_dropped: Counter[str] = Counter()
    per_run_summary: list[dict[str, Any]] = []
    total_contexts = 0
    total_selections = 0
    total_worker_events = 0
    total_harvested_neg = 0

    for run_dir in run_dirs:
        run_id = run_dir.name
        world_path = run_dir / "world.jsonl"
        obs_by_id, order_by_player = reconstruct_world_observations(world_path)
        dec_events, act_events, worker_ev_cnt = _load_run_events(run_dir)
        total_worker_events += worker_ev_cnt
        if not obs_by_id:
            per_run_summary.append({
                "run_id": run_id,
                "path": str(run_dir),
                "skipped_reason": "missing_world_jsonl",
                "kept_rows": 0,
            })
            total_dropped["run_missing_world_jsonl"] += 1
            continue

        rows, dropped, rstats = _pair_run_turns(
            run_id, dec_events, act_events, obs_by_id, order_by_player, focused_only=focused_only
        )
        all_rows.extend(rows)
        total_dropped.update(dropped)
        total_contexts += rstats["contexts"]
        total_selections += rstats["selections"]
        total_harvested_neg += rstats["harvested_negatives"]
        per_run_summary.append({
            "run_id": run_id,
            "path": str(run_dir),
            "world_observations": len(obs_by_id),
            "worker_events": worker_ev_cnt,
            **rstats,
            "dropped": dict(sorted(dropped.items())),
        })

    if not all_rows:
        raise RuntimeError(f"Zero usable Model 2 rows extracted across {len(run_dirs)} runs (dropped={dict(total_dropped)})")

    train_rows, val_rows, train_runs, val_runs = split_by_run(all_rows, val_ratio=val_ratio, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_dicts = [r.model_dump() for r in train_rows]
    val_dicts = [r.model_dump() for r in val_rows]
    write_jsonl(output_dir / "train.jsonl", train_dicts)
    write_jsonl(output_dir / "val.jsonl", val_dicts)
    if write_drive_txt:
        write_jsonl(output_dir / "train.jsonl.txt", train_dicts)
        write_jsonl(output_dir / "val.jsonl.txt", val_dicts)

    def _split_summary(split_rows: list[DecisionRow]) -> dict[str, Any]:
        verbs = Counter(r.candidates[r.label_index].verb for r in split_rows)
        engines = Counter(r.source_engine for r in split_rows)
        exact_cnt = sum(1 for r in split_rows if r.candidates[r.label_index].exact_target)
        neg_rows = sum(1 for r in split_rows if r.negative_indices)
        neg_total = sum(len(r.negative_indices) for r in split_rows)
        return {
            "rows": len(split_rows),
            "runs": len({r.run_id for r in split_rows}),
            "label_verbs": dict(sorted(verbs.items())),
            "source_engines": dict(sorted(engines.items())),
            "exact_target_labels": exact_cnt,
            "generic_target_labels": len(split_rows) - exact_cnt,
            "rows_with_negatives": neg_rows,
            "total_negative_annotations": neg_total,
        }

    stats = {
        "runs_dirs": [str(p) for p in runs_dirs],
        "runs_discovered": len(run_dirs),
        "runs_with_usable_rows": len(train_runs) + len(val_runs),
        "total_contexts": total_contexts,
        "total_selections": total_selections,
        "total_worker_events": total_worker_events,
        "usable_rows": len(all_rows),
        "harvested_outcome_negatives": total_harvested_neg,
        "filtered": dict(sorted(total_dropped.items())),
        "focused_only": focused_only,
        "val_ratio": val_ratio,
        "seed": seed,
        "train_runs": train_runs,
        "val_runs": val_runs,
        "run_overlap": sorted(set(train_runs) & set(val_runs)),
        "train": _split_summary(train_rows),
        "val": _split_summary(val_rows),
        "length_stats": measure_length_stats(all_rows, tokenizer_name=tokenizer_name),
        "per_run": per_run_summary,
    }
    write_json(output_dir / "stats.json", stats)
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build Model 2 ranked-choice dataset from ASHAD run folders.")
    p.add_argument(
        "--runs-dir",
        type=Path,
        nargs="+",
        default=[default_ashad_runs_dir()],
        help="One or more ASHAD run directories or parent `runs/` folders.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("work/model2/dataset"),
        help="Output directory for train.jsonl, val.jsonl, and stats.json (gitignored `work/`).",
    )
    p.add_argument("--val-ratio", type=float, default=0.20, help="Target validation fraction split by run (default: 0.20).")
    p.add_argument("--seed", type=int, default=42, help="Deterministic run-split seed.")
    p.add_argument("--focused-only", action="store_true", help="Restrict candidates to options.focused() when non-empty.")
    p.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help=f"Optional HuggingFace tokenizer name for exact token length stats (e.g. {DEFAULT_TOKENIZER}).",
    )
    p.add_argument(
        "--write-drive-txt",
        action="store_true",
        help="Also write train.jsonl.txt and val.jsonl.txt for Google Drive upload (application/octet-stream).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    stats = build_dataset(
        args.runs_dir,
        args.output_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        focused_only=args.focused_only,
        tokenizer_name=args.tokenizer,
        write_drive_txt=args.write_drive_txt,
    )
    print(
        f"Built Model 2 dataset: {stats['train']['rows']} train ({stats['train']['runs']} runs) + "
        f"{stats['val']['rows']} val ({stats['val']['runs']} runs) from {stats['runs_discovered']} discovered runs "
        f"(usable={stats['usable_rows']}, filtered={stats['filtered']}) -> {args.output_dir}"
    )
    print("Length stats:", json.dumps(stats["length_stats"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
