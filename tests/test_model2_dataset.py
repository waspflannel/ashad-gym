"""Unit tests for the Model 2 `model2_turns.jsonl` dataset builder, schema, state rendering, and check."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import pytest

from gym.model2.build_dataset import build_dataset, discover_run_dirs
from gym.model2.check import FIXTURE_DIR, verify_model2_dataset
from gym.model2.schema import DecisionRow, validate_decision_row
from gym.model2.state import render_state_text
from gym.review_csv import read_jsonl, write_jsonl
from vendor.logger import model2 as ashad_model2


def _make_state(
    objective: str = "Chop 4 twigs",
    *,
    check: str = "item_count(item_id=twig) >= 4",
    held: str = "hatchet",
    island: str = "0,0",
    recent: list[dict] | None = None,
) -> dict:
    state: dict = {
        "goal": {"objective": objective, "kind": "leaf", "check": check, "measured": 0, "steps": []},
        "player": {
            "id": "player-1",
            "island": island,
            "activity": "idle_or_walking",
            "ready": True,
            "can_act": True,
            "held": held,
            "hotbar": ["hatchet:1", "worn_hoe:1"],
            "inventory": {"hatchet": 1, "worn_hoe": 1},
        },
        "world": {"money": 100, "islands": ["0,0"]},
    }
    if recent:
        state["recent"] = recent
    return state


def _base_candidates() -> list[dict]:
    return [
        {
            "key": "use_on|tree|scene=fillow_tree|label=fillow tree|tool_required=hatchet",
            "verb": "use_on",
            "target_kind": "tree",
            "exact_target": False,
            "text": "use_on kind=tree scene=fillow_tree label=Fillow Tree tool=hatchet",
            "params": {"scene": "fillow_tree", "label": "Fillow Tree", "tool_required": "hatchet"},
            "blocked": [],
            "count": 1,
        },
        {
            "key": "input:move_left",
            "verb": "input",
            "target_kind": "input",
            "exact_target": True,
            "text": "input name=move_left role=move.left",
            "params": {"name": "move_left", "role": "move.left"},
            "blocked": [],
            "count": 1,
        },
        {
            "key": "input:move_right",
            "verb": "input",
            "target_kind": "input",
            "exact_target": True,
            "text": "input name=move_right role=move.right",
            "params": {"name": "move_right", "role": "move.right"},
            "blocked": [],
            "count": 1,
        },
        {
            "key": "wait:2",
            "verb": "wait",
            "target_kind": "wait",
            "exact_target": True,
            "text": "wait seconds=2",
            "params": {"seconds": 2},
            "blocked": [],
            "count": 1,
        },
        {
            "key": "select:worn_hoe",
            "verb": "select",
            "target_kind": "hotbar",
            "exact_target": True,
            "text": "select item=worn_hoe",
            "params": {"item_id": "worn_hoe"},
            "blocked": [],
            "count": 1,
        },
    ]


def _turn_and_outcome(
    run_id: str,
    seq: int,
    *,
    chosen_index: int,
    source: str = "jev",
    plan_source: str | None = "planner",
    in_world: bool = True,
    state: dict | None = None,
    candidates: list[dict] | None = None,
    status: str = "completed",
    effect: str = "applied",
    error_code: str = "",
    progressed: bool = True,
    world_progressed: bool = True,
    ui_progressed: bool = False,
    goal_progressed: bool = False,
    spatial_progressed: bool = False,
    emit_outcome: bool = True,
    player_id: str = "player-1",
    goal_id: str = "g1",
) -> list[dict]:
    st = state if state is not None else _make_state()
    cands = candidates if candidates is not None else _base_candidates()
    cand = cands[chosen_index]
    is_wait = cand["verb"] == "wait"
    action = (
        {"tool": "wait_for_change", "args": {"seconds": cand["params"]["seconds"]}}
        if is_wait
        else {"tool": "perform_action", "args": {"verb": cand["verb"], "parameters": dict(cand["params"])}}
    )
    records: list[dict] = [
        {
            "kind": "model2_turn",
            "seq": seq,
            "run_id": run_id,
            "turn": seq,
            "player_id": player_id,
            "goal_id": goal_id,
            "stage_id": "s1",
            "timestamp": 1700000000.0 + seq,
            "observation_id": f"{run_id}_obs_{seq}",
            "in_world": in_world,
            "source": source,
            "model": "d1.3-ultra" if source == "jev" else "deterministic",
            "plan_source": plan_source,
            "decision_seq": seq,
            "state": st,
            "state_text": render_state_text(st),
            "candidates": cands,
            "chosen_key": cand["key"],
            "chosen_index": chosen_index,
            "action": action,
            "confidence": 0.9 if source in ("jev", "model2") else None,
            "margin": 0.8 if source in ("jev", "model2") else None,
            "latency_ms": 10,
        }
    ]
    if emit_outcome:
        records.append(
            {
                "kind": "model2_outcome",
                "seq": seq + 1,
                "turn_seq": seq,
                "run_id": run_id,
                "turn": seq,
                "player_id": player_id,
                "goal_id": goal_id,
                "stage_id": "s1",
                "timestamp": 1700000000.5 + seq,
                "action_id": None if is_wait else f"act_{seq}",
                "status": status,
                "effect": effect,
                "no_effect": effect == "no_effect",
                "error_code": error_code,
                "world_progressed": world_progressed,
                "ui_progressed": ui_progressed,
                "goal_progressed": goal_progressed,
                "spatial_progressed": spatial_progressed,
                "progressed": progressed,
                "latency_ms": 20,
                "after_observation_id": f"{run_id}_obs_{seq}_after",
            }
        )
    return records


def test_discover_run_dirs_requires_model2_turns_jsonl() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        legacy = root / "run_legacy"
        legacy.mkdir()
        (legacy / "decisions.jsonl").write_text("{}\n", encoding="utf-8")
        (legacy / "ledger.jsonl").write_text("{}\n", encoding="utf-8")

        new_run = root / "run_new"
        new_run.mkdir()
        (new_run / "model2_turns.jsonl").write_text("", encoding="utf-8")

        gz_run = root / "run_gz"
        gz_run.mkdir()
        write_jsonl(gz_run / "model2_turns.jsonl.gz", [])

        found = discover_run_dirs([root])
        assert [p.name for p in found] == ["run_gz", "run_new"]


def test_build_dataset_filters_negatives_and_source_breakdown() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runs_root = root / "runs"
        out_dir = root / "out"

        # Run A: exercises out_of_world, idle_wait, failed_action (guard_failed),
        #        no_effect, blind_move_loop (oscillation), causal negatives, and kept picks.
        run_a_recs: list[dict] = []
        # 1. out_of_world join turn -> filtered, must NOT leak into causal negatives
        run_a_recs += _turn_and_outcome("run_a", 1, chosen_index=4, source="jev", plan_source="join", in_world=False)
        # 2. idle wait -> filtered + causal negative (wait:2)
        run_a_recs += _turn_and_outcome(
            "run_a", 3, chosen_index=3, source="jev", plan_source="planner",
            effect="no_effect", error_code="wait", progressed=False, world_progressed=False,
        )
        # 3. guard_failed chain -> filtered + causal negative (select:worn_hoe)
        run_a_recs += _turn_and_outcome(
            "run_a", 5, chosen_index=4, source="chain", plan_source="stage_cache",
            status="guard_failed", effect="no_effect", error_code="guard_failed",
            progressed=False, world_progressed=False,
        )
        # 4. oscillating cardinal blind-move loop -> both filtered + causal negatives (move_left, move_right)
        run_a_recs += _turn_and_outcome(
            "run_a", 7, chosen_index=1, source="cloud", plan_source="planner",
            world_progressed=False, spatial_progressed=True, progressed=True,
        )
        run_a_recs += _turn_and_outcome(
            "run_a", 9, chosen_index=2, source="cloud", plan_source="planner",
            world_progressed=False, spatial_progressed=True, progressed=True,
        )
        # 5. positive turn on SAME situation -> inherits causal negatives [1, 2, 3, 4]
        run_a_recs += _turn_and_outcome("run_a", 11, chosen_index=0, source="compiler", plan_source="local_plan")
        # 6. missing outcome -> filtered
        run_a_recs += _turn_and_outcome("run_a", 13, chosen_index=0, source="model2", plan_source="local_plan", emit_outcome=False)
        # 7. non-oscillating real cardinal move -> kept
        run_a_recs += _turn_and_outcome(
            "run_a", 15, chosen_index=2, source="model2", plan_source="brain_direct",
            world_progressed=False, spatial_progressed=True, progressed=True,
        )
        # 8. non-oscillating stuck cardinal move (progressed=False) -> blind_move_loop
        run_a_recs += _turn_and_outcome(
            "run_a", 17, chosen_index=2, source="jev", plan_source="brain_direct",
            world_progressed=False, spatial_progressed=False, progressed=False,
        )
        write_jsonl(runs_root / "run_a" / "model2_turns.jsonl", run_a_recs)

        # Run B (held-out run): productive wait + recent failure negative + normal pick
        run_b_recs: list[dict] = []
        run_b_recs += _turn_and_outcome(
            "run_b", 1, chosen_index=3, source="jev", plan_source="planner",
            effect="waited_progressed", error_code="wait",
            world_progressed=False, goal_progressed=True, progressed=True,
        )
        state_with_recent = _make_state(
            recent=[{"verb": "use_on", "target": "tree Fillow Tree", "status": "failed", "code": "no_path"}]
        )
        run_b_recs += _turn_and_outcome(
            "run_b", 3, chosen_index=4, source="coordinator", plan_source="coordinator",
            state=state_with_recent,
        )
        write_jsonl(runs_root / "run_b" / "model2_turns.jsonl", run_b_recs)

        stats = build_dataset([runs_root], out_dir, val_ratio=0.5, seed=42)
        assert stats["input_format"] == "model2_turns"
        assert stats["run_overlap"] == []
        assert stats["filtered"] == {
            "blind_move_loop": 3,
            "failed_action": 1,
            "idle_wait": 1,
            "missing_outcome": 1,
            "out_of_world": 1,
        }
        assert stats["usable_rows"] == 4

        # Verify by_source accounting balances identically for every source
        for src, info in stats["by_source"].items():
            assert info["total_turns"] == info["usable_rows"] + sum(info["filtered"].values()), src
            assert info["usable_rows"] == info["train_rows"] + info["val_rows"], src

        all_rows = [
            DecisionRow.model_validate(r)
            for r in (*read_jsonl(out_dir / "train.jsonl"), *read_jsonl(out_dir / "val.jsonl"))
        ]
        by_id = {r.id: r for r in all_rows}

        # Turn 11 in run_a received all 4 preceding same-situation causal negatives (1, 2, 3, 4)
        row_a11 = by_id["run_a:player-1:11"]
        assert row_a11.source == "compiler"
        assert row_a11.plan_source == "local_plan"
        assert row_a11.negative_indices == [1, 2, 3, 4]
        assert row_a11.state_text == ashad_model2.render_state_text(row_a11.state)

        # Turn 3 in run_b harvested recent no_path failure on candidate 0
        row_b3 = by_id["run_b:player-1:3"]
        assert row_b3.source == "coordinator"
        assert row_b3.plan_source == "coordinator"
        assert row_b3.negative_indices == [0]

        assert verify_model2_dataset(out_dir) == 0


def test_schema_rejects_legacy_source_engine_field() -> None:
    sample = read_jsonl(FIXTURE_DIR / "train.jsonl")[0]
    ok, errs = validate_decision_row(sample)
    assert ok and not errs

    legacy = dict(sample)
    legacy["source_engine"] = legacy.pop("source")
    ok_legacy, errs_legacy = validate_decision_row(legacy)
    assert not ok_legacy
    assert any("source" in e for e in errs_legacy)


def test_checked_in_fixture_passes_verify() -> None:
    assert verify_model2_dataset(FIXTURE_DIR) == 0
    stats = json.loads((FIXTURE_DIR / "stats.json").read_text(encoding="utf-8"))
    assert stats["input_format"] == "model2_turns"
    assert set(stats["by_source"]) == {
        "chain", "cloud", "compiler", "coordinator", "jev", "model2", "stage_cache"
    }
