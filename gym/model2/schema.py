"""Pydantic contracts and deterministic validators for Model 2 ranked-choice rows."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class CandidateAction(BaseModel):
    """One legal action-level candidate derived from live ASHAD bridge facts."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1, max_length=240)
    verb: str = Field(min_length=1, max_length=40)
    target_kind: str = Field(min_length=1, max_length=40)
    exact_target: bool
    text: str = Field(min_length=1, max_length=320)
    params: dict[str, Any] = Field(default_factory=dict)
    blocked: list[str] = Field(default_factory=list)
    count: int = Field(default=1, ge=1)


class DecisionOutcome(BaseModel):
    """Execution outcome joined from a `model2_outcome` record."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(min_length=1, max_length=40)
    effect: str = Field(default="", max_length=40)
    code: str = Field(default="", max_length=80)
    progressed: bool = True


class DecisionRow(BaseModel):
    """One ranked-choice training/evaluation row built from ASHAD's `model2_turns.jsonl`."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=160)
    run_id: str = Field(min_length=1, max_length=120)
    player_id: str = Field(min_length=1, max_length=60)
    seq: int = Field(ge=0)
    observation_id: str = Field(default="", max_length=160)
    source: str = Field(min_length=1, max_length=80)
    plan_source: str | None = Field(default=None, max_length=80)
    state: dict[str, Any]
    state_text: str = Field(min_length=1)
    candidates: list[CandidateAction] = Field(min_length=2)
    label_index: int = Field(ge=0)
    negative_indices: list[int] = Field(default_factory=list)
    outcome: DecisionOutcome

    @model_validator(mode="after")
    def _check_indices_and_unique_keys(self) -> "DecisionRow":
        n = len(self.candidates)
        if self.label_index >= n:
            raise ValueError(f"label_index {self.label_index} out of range for {n} candidates")
        keys = [c.key for c in self.candidates]
        if len(keys) != len(set(keys)):
            raise ValueError("candidates contain duplicate canonical keys")
        seen_neg: set[int] = set()
        for idx in self.negative_indices:
            if idx < 0 or idx >= n:
                raise ValueError(f"negative_indices entry {idx} out of range for {n} candidates")
            if idx == self.label_index:
                raise ValueError(f"negative_indices cannot include label_index {self.label_index}")
            if idx in seen_neg:
                raise ValueError(f"duplicate negative index {idx}")
            seen_neg.add(idx)
        return self


def validate_decision_row(raw: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate one serialized Model 2 row deterministically."""
    try:
        DecisionRow.model_validate(raw)
    except ValidationError as exc:
        errors = [
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
            for err in exc.errors()
        ]
        return False, errors
    return True, []
