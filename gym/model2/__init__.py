"""ASHAD Model 2: non-generative action-scoring decision model and data pipeline."""
from __future__ import annotations

from .schema import CandidateAction, DecisionRow, validate_decision_row
from .state import (
    build_candidates,
    canonicalize_action,
    extract_compact_state,
    render_state_text,
    render_turn_prompt,
    resolve_candidate_to_action,
)

__all__ = [
    "CandidateAction",
    "DecisionRow",
    "build_candidates",
    "canonicalize_action",
    "extract_compact_state",
    "render_state_text",
    "render_turn_prompt",
    "resolve_candidate_to_action",
    "validate_decision_row",
]
