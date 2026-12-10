"""Runtime-aligned state rendering and candidate helpers for Model 2.

Delegates state extraction, state text rendering, and candidate canonicalization directly to
the vendored ASHAD `ashad/logger/model2.py` module (`vendor/logger/model2.py`) so gym training
and live engine logging produce byte-for-byte identical text and candidates.
"""
from __future__ import annotations

from typing import Any

from vendor.actor.picker import options
from vendor.logger import model2 as ashad_model2

from .schema import CandidateAction

EXACT_TARGET_KINDS = ashad_model2.EXACT_TARGET_KINDS
GENERIC_TARGET_KINDS = ashad_model2.GENERIC_TARGET_KINDS
MAX_SCREEN_LABELS = ashad_model2.MAX_SCREEN_LABELS
MAX_RECENT_ACTIONS = ashad_model2.MAX_RECENT_ACTIONS
MAX_GOAL_STEPS = ashad_model2.MAX_GOAL_STEPS
MAX_INVENTORY_ITEMS = ashad_model2.MAX_INVENTORY_ITEMS

extract_compact_state = ashad_model2.extract_compact_state
render_state_text = ashad_model2.render_state_text


def canonicalize_action(
    action: dict[str, Any],
    entity: dict[str, Any] | None,
    observation: dict[str, Any],
    context: dict[str, Any],
) -> CandidateAction | None:
    """Convert one concrete ASHAD picker action into a canonical `CandidateAction`."""
    raw = ashad_model2.canonicalize_action(action, entity, observation, context)
    return CandidateAction.model_validate(raw) if raw is not None else None


def build_candidates(
    context: dict[str, Any],
    *,
    groups: list[dict[str, Any]] | None = None,
    focused_only: bool = False,
) -> list[CandidateAction]:
    """Build the deduplicated, action-level candidate list from a live ASHAD decision context."""
    raw_list = ashad_model2.build_candidates(context, groups=groups, focused_only=focused_only)
    return [CandidateAction.model_validate(item) for item in raw_list]


def resolve_candidate_to_action(
    candidate_key: str,
    context: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Resolve a chosen Model 2 canonical candidate key back to a concrete `(group, action)` at runtime.

    Prefers non-failed targets (excluding recent `no_path` pairs in episodic_strip and short_window).
    """
    observation = context["observation"]
    in_world = ashad_model2._is_in_world(observation)
    groups = options.action_groups(context)

    failed_no_path: set[tuple[str, str]] = set()
    path_ids = {g["id"] for g in (context.get("goal_path") or ()) if isinstance(g, dict) and "id" in g}
    for episode in context.get("episodic_strip") or ():
        if isinstance(episode, dict) and episode.get("stage") in path_ids:
            for act_rec in episode.get("actions") or ():
                if "no_path" in (act_rec.get("codes") or ()):
                    failed_no_path.add((str(act_rec.get("verb") or ""), str(act_rec.get("target_id") or "")))
    for past in context.get("short_window") or ():
        pair = (str(past.get("verb") or ""), str(past.get("target_id") or ""))
        if past.get("status") == "failed" and past.get("code") == "no_path":
            failed_no_path.add(pair)
        elif past.get("status") == "completed":
            failed_no_path.discard(pair)

    matches: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for group in groups:
        entity = group.get("evidence")
        if in_world and isinstance(entity, dict) and entity.get("kind") == "ui" and not entity.get("window"):
            continue
        for action in group.get("actions") or ():
            cand = canonicalize_action(action, entity, observation, context)
            if cand is None or cand.key != candidate_key:
                continue
            args = action.get("args") or {}
            is_failed = int((str(args.get("verb") or ""), str(args.get("target_id") or "")) in failed_no_path)
            matches.append((is_failed, group, action))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    _, group, action = matches[0]
    return group, action


def render_turn_prompt(
    state_text: str,
    candidates: list[CandidateAction],
) -> tuple[str, list[tuple[int, int]]]:
    """Build the single-pass scoring prompt and exact character spans `(start, end)` per candidate.

    Every candidate's span covers its own `[OPT] <candidate text>` slice so the scoring head
    pools exactly the tokens belonging to candidate `i`.
    """
    prefix = f"[STATE]\n{state_text}\n[CANDIDATES]\n"
    chunks = [prefix]
    spans: list[tuple[int, int]] = []
    cursor = len(prefix)
    for cand in candidates:
        segment = f"[OPT] {cand.text}\n"
        start = cursor
        end = cursor + len(segment)
        spans.append((start, end))
        chunks.append(segment)
        cursor = end
    return "".join(chunks), spans
