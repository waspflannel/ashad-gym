"""Build Model 2 ranked-choice datasets from ASHAD `model2_turns.jsonl` run logs.

Reads only `model2_turns.jsonl` from each run directory, joins `model2_turn` records to
`model2_outcome` records via `turn_seq == seq`, keeps `in_world == true` gameplay turns only,
filters idle waits, `no_effect`, failed/unsettled actions, stuck repeats, and blind-move loops,
attaches causal outcome-based negatives, records `source` and `plan_source`, and splits
strictly by `run_id`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any

from pydantic import ValidationError

from gym.review_csv import resolve_jsonl_path, write_json, write_jsonl

from .schema import CandidateAction, DecisionOutcome, DecisionRow
from .state import render_state_text, render_turn_prompt

CARDINAL_MOVE_INPUTS = frozenset({"move_up", "move_down", "move_left", "move_right"})
OPPOSITE_MOVES = {
    "move_up": "move_down",
    "move_down": "move_up",
    "move_left": "move_right",
    "move_right": "move_left",
}
FAILED_STATUSES = frozenset({
    "failed",
    "rejected",
    "expired",
    "cancelled",
    "partial",
    "guard_failed",
    "unknown",
})
UNSETTLED_STATUSES = frozenset({"running", "accepted"})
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
    """Expand run folders or parent `runs/` directories into sorted unique runs with `model2_turns.jsonl`."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = raw.expanduser().resolve()
        if not path.is_dir():
            continue
        if resolve_jsonl_path(path / "model2_turns.jsonl").is_file():
            if path not in seen:
                seen.add(path)
                found.append(path)
            continue
        for child in sorted(path.iterdir()):
            if child.is_dir() and resolve_jsonl_path(child / "model2_turns.jsonl").is_file():
                resolved = child.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
    return found


def _load_model2_log(path: Path) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], int]:
    """Load `model2_turn` and `model2_outcome` records from one `model2_turns.jsonl` file."""
    target = resolve_jsonl_path(path)
    turns: list[dict[str, Any]] = []
    outcomes: dict[int, dict[str, Any]] = {}
    malformed = 0

    opener = gzip.open if target.suffix == ".gz" else open
    with opener(target, "rt", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if not isinstance(rec, dict):
                malformed += 1
                continue
            kind = rec.get("kind")
            if kind == "model2_turn":
                seq = rec.get("seq")
                if isinstance(seq, int) and not isinstance(seq, bool):
                    turns.append(rec)
                else:
                    malformed += 1
            elif kind == "model2_outcome":
                turn_seq = rec.get("turn_seq")
                if isinstance(turn_seq, int) and not isinstance(turn_seq, bool):
                    prev = outcomes.get(turn_seq)
                    prev_seq = prev.get("seq", -1) if isinstance(prev, dict) else -1
                    rec_seq = rec.get("seq") if isinstance(rec.get("seq"), int) else 0
                    if prev is None or rec_seq >= prev_seq:
                        outcomes[turn_seq] = rec
                else:
                    malformed += 1

    turns.sort(key=lambda r: int(r["seq"]))
    return turns, outcomes, malformed


def _situation_hash(state: dict[str, Any], candidates: list[CandidateAction]) -> str:
    """Hash the compact situation (goal check, UI screen/windows/dialogue, held item, island, closest target)."""
    goal = state.get("goal") or {}
    player = state.get("player") or {}
    ui = state.get("ui") or {}
    screen_nodes = sorted({
        str(c.params["node"])
        for c in candidates
        if c.target_kind == "ui" and c.params.get("node")
    })
    sig = {
        "check": str(goal.get("check") or ""),
        "screen": screen_nodes,
        "windows": ui.get("windows") or [],
        "text_sequence": ui.get("text_sequence") or {},
        "held": str(player.get("held") or ""),
        "island": str(player.get("island") or ""),
        "closest": str(player.get("closest") or ""),
    }
    raw = json.dumps(sig, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _is_cardinal_move(cand: CandidateAction) -> str | None:
    if cand.verb == "input":
        name = str(cand.params.get("name") or "")
        if name in CARDINAL_MOVE_INPUTS:
            return name
    return None


def _recent_negative_keys(
    state: dict[str, Any],
    candidates: list[CandidateAction],
) -> set[str]:
    """Map recent failed / `no_effect` / `no_path` entries in `state['recent']` to candidate keys."""
    neg_keys: set[str] = set()
    by_verb_target: dict[tuple[str, str], list[str]] = defaultdict(list)
    by_select_item: dict[str, list[str]] = defaultdict(list)

    for cand in candidates:
        for field in ("label", "scene", "item_id", "plant_id", "npc_name", "node", "player_id", "name"):
            val = cand.params.get(field)
            if val:
                by_verb_target[(cand.verb, str(val).casefold())].append(cand.key)
        if cand.verb == "select" and cand.params.get("item_id"):
            by_select_item[str(cand.params["item_id"]).casefold()].append(cand.key)

    for past in state.get("recent") or ():
        if not isinstance(past, dict):
            continue
        verb = str(past.get("verb") or "")
        target = str(past.get("target") or "").casefold()
        matched_keys: set[str] = set()
        if target:
            if verb in ("input", "select") and target in by_select_item:
                matched_keys.update(by_select_item[target])
            for (cv, ctok), keys in by_verb_target.items():
                if cv == verb and (ctok == target or ctok in target):
                    matched_keys.update(keys)
        if not matched_keys:
            continue
        is_bad = (
            past.get("status") in FAILED_STATUSES
            or past.get("effect") == "no_effect"
            or past.get("code") == "no_path"
        )
        if is_bad:
            neg_keys.update(matched_keys)
        elif past.get("status") == "completed" and past.get("effect") != "no_effect":
            neg_keys.difference_update(matched_keys)
    return neg_keys


def _filter_cardinal_burst(burst: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate real cardinal movement from blind-move loops using logged progression flags.

    Returns `(kept_items, dropped_items)`.
    """
    dirs = [item["cardinal"] for item in burst]
    has_non_spatial = any(
        item["goal_progressed"] or item["ui_progressed"] or item["world_progressed"]
        for item in burst
    )
    oscillating = any(OPPOSITE_MOVES.get(d) in dirs for d in dirs)
    if oscillating and not has_non_spatial:
        return [], burst

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for item in burst:
        if item["progressed"]:
            item["outcome"].progressed = True
            kept.append(item)
        else:
            dropped.append(item)
    return kept, dropped


def _build_run_rows(
    run_id: str,
    turns: list[dict[str, Any]],
    outcomes_by_turn_seq: dict[int, dict[str, Any]],
) -> tuple[
    list[DecisionRow],
    Counter[str],
    dict[str, int],
    Counter[str],
    Counter[str],
    dict[str, Counter[str]],
]:
    """Join `model2_turn` + `model2_outcome` records for one run into filtered `DecisionRow`s."""
    dropped: Counter[str] = Counter()
    source_totals: Counter[str] = Counter()
    source_in_world: Counter[str] = Counter()
    source_filtered: dict[str, Counter[str]] = defaultdict(Counter)
    raw_stats = {
        "turns": len(turns),
        "outcomes": len(outcomes_by_turn_seq),
        "in_world_turns": 0,
        "kept_rows": 0,
        "rows_with_negatives": 0,
        "harvested_negatives": 0,
    }

    prepared: list[dict[str, Any]] = []
    cardinal_burst_by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
    last_action_by_player: dict[str, tuple[str, str, bool]] = {}  # pid -> (goal_key, key, progressed)
    pending_negs_by_player: dict[str, tuple[str, set[str]]] = {}  # pid -> (sig_hash, failed_keys)

    def record_drop(source: str, reason: str) -> None:
        dropped[reason] += 1
        source_filtered[source][reason] += 1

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
            record_drop(item["source"], "blind_move_loop")
            record_causal_negative(pid, item["sig_hash"], item["chosen_key"])

    for turn in turns:
        source = str(turn.get("source") or "unknown").strip() or "unknown"
        raw_plan_source = turn.get("plan_source")
        plan_source = (
            str(raw_plan_source).strip()
            if isinstance(raw_plan_source, str) and raw_plan_source.strip()
            else None
        )
        pid = str(turn.get("player_id") or "player-1")
        seq = int(turn["seq"])
        source_totals[source] += 1

        if turn.get("in_world") is not True:
            flush_cardinal_burst(pid)
            record_drop(source, "out_of_world")
            continue
        raw_stats["in_world_turns"] += 1
        source_in_world[source] += 1

        state = turn.get("state")
        if not isinstance(state, dict) or not state:
            flush_cardinal_burst(pid)
            record_drop(source, "invalid_turn")
            continue

        raw_cands = turn.get("candidates")
        if not isinstance(raw_cands, list):
            flush_cardinal_burst(pid)
            record_drop(source, "invalid_candidates")
            continue
        try:
            candidates = [CandidateAction.model_validate(c) for c in raw_cands]
        except ValidationError:
            flush_cardinal_burst(pid)
            record_drop(source, "invalid_candidates")
            continue

        if len(candidates) < 2:
            flush_cardinal_burst(pid)
            record_drop(source, "trivial_menu")
            continue

        if len({c.key for c in candidates}) != len(candidates):
            flush_cardinal_burst(pid)
            record_drop(source, "invalid_candidates")
            continue

        action = turn.get("action") or {}
        if isinstance(action, dict) and action.get("tool") == "needs_instructions":
            flush_cardinal_burst(pid)
            record_drop(source, "needs_instructions")
            continue

        chosen_index = turn.get("chosen_index")
        chosen_key = str(turn.get("chosen_key") or "")
        if (
            not isinstance(chosen_index, int)
            or isinstance(chosen_index, bool)
            or chosen_index < 0
            or chosen_index >= len(candidates)
            or (chosen_key and candidates[chosen_index].key != chosen_key)
        ):
            flush_cardinal_burst(pid)
            record_drop(source, "unmatched_candidate")
            continue

        chosen_cand = candidates[chosen_index]
        sig_hash = _situation_hash(state, candidates)
        goal_key = str(turn.get("goal_id") or (state.get("goal") or {}).get("objective") or "")
        obs_id = str(turn.get("observation_id") or "")

        raw_out = outcomes_by_turn_seq.get(seq)
        if raw_out is None:
            flush_cardinal_burst(pid)
            record_drop(source, "missing_outcome")
            continue

        status = str(raw_out.get("status") or "unknown")
        effect = str(raw_out.get("effect") or "")
        no_effect = bool(raw_out.get("no_effect")) or effect == "no_effect"
        error_code = str(raw_out.get("error_code") or "")
        goal_progressed = bool(raw_out.get("goal_progressed"))
        ui_progressed = bool(raw_out.get("ui_progressed"))
        world_progressed = bool(raw_out.get("world_progressed"))
        progressed = bool(raw_out.get("progressed"))

        is_wait = (
            (isinstance(action, dict) and action.get("tool") == "wait_for_change")
            or chosen_cand.verb == "wait"
        )
        cardinal = _is_cardinal_move(chosen_cand)
        if cardinal is None:
            flush_cardinal_burst(pid)

        if status in UNSETTLED_STATUSES:
            flush_cardinal_burst(pid)
            record_drop(source, "unsettled_action")
            continue

        if status in FAILED_STATUSES or status != "completed":
            flush_cardinal_burst(pid)
            record_drop(source, "failed_action")
            record_causal_negative(pid, sig_hash, chosen_cand.key)
            continue

        if is_wait:
            if not progressed or no_effect:
                record_drop(source, "idle_wait")
                record_causal_negative(pid, sig_hash, chosen_cand.key)
                continue
            outcome_obj = DecisionOutcome(
                status=status,
                effect=effect or "waited_progressed",
                code=error_code or "wait",
                progressed=True,
            )
        elif cardinal is not None:
            if no_effect:
                flush_cardinal_burst(pid)
                record_drop(source, "no_effect")
                record_causal_negative(pid, sig_hash, chosen_cand.key)
                continue
            cardinal_burst_by_player[pid].append({
                "id": f"{run_id}:{pid}:{seq}",
                "run_id": run_id,
                "player_id": pid,
                "seq": seq,
                "observation_id": obs_id,
                "source": source,
                "plan_source": plan_source,
                "state": state,
                "sig_hash": sig_hash,
                "candidates": candidates,
                "label_index": chosen_index,
                "chosen_key": chosen_cand.key,
                "cardinal": cardinal,
                "goal_progressed": goal_progressed,
                "ui_progressed": ui_progressed,
                "world_progressed": world_progressed,
                "progressed": progressed,
                "outcome": DecisionOutcome(
                    status=status,
                    effect=effect or "applied",
                    code=error_code,
                    progressed=progressed,
                ),
            })
            continue
        else:
            if no_effect or (effect in ("", "unknown") and not progressed):
                record_drop(source, "no_effect")
                record_causal_negative(pid, sig_hash, chosen_cand.key)
                continue

            prev_rec = last_action_by_player.get(pid)
            last_action_by_player[pid] = (goal_key, chosen_cand.key, progressed)
            if prev_rec and prev_rec == (goal_key, chosen_cand.key, False) and not progressed:
                record_drop(source, "no_progress_repeat")
                record_causal_negative(pid, sig_hash, chosen_cand.key)
                continue

            outcome_obj = DecisionOutcome(
                status=status,
                effect=effect or "applied",
                code=error_code,
                progressed=progressed,
            )

        causal_neg_keys = consume_causal_negatives(pid, sig_hash)
        prepared.append({
            "id": f"{run_id}:{pid}:{seq}",
            "run_id": run_id,
            "player_id": pid,
            "seq": seq,
            "observation_id": obs_id,
            "source": source,
            "plan_source": plan_source,
            "state": state,
            "sig_hash": sig_hash,
            "candidates": candidates,
            "label_index": chosen_index,
            "causal_neg_keys": causal_neg_keys,
            "outcome": outcome_obj,
        })

    for pid in list(cardinal_burst_by_player):
        flush_cardinal_burst(pid)
    prepared.sort(key=lambda item: item["seq"])

    rows: list[DecisionRow] = []
    for item in prepared:
        cands: list[CandidateAction] = item["candidates"]
        label_idx: int = item["label_index"]
        key_to_idx = {cand.key: i for i, cand in enumerate(cands)}

        neg_keys = set(item.get("causal_neg_keys") or ())
        neg_keys |= _recent_negative_keys(item["state"], cands)

        neg_indices = sorted(
            key_to_idx[k]
            for k in neg_keys
            if k in key_to_idx and key_to_idx[k] != label_idx
        )
        if neg_indices:
            raw_stats["rows_with_negatives"] += 1

        state_text = render_state_text(item["state"])
        rows.append(
            DecisionRow(
                id=item["id"],
                run_id=item["run_id"],
                player_id=item["player_id"],
                seq=item["seq"],
                observation_id=item["observation_id"],
                source=item["source"],
                plan_source=item["plan_source"],
                state=item["state"],
                state_text=state_text,
                candidates=cands,
                label_index=label_idx,
                negative_indices=neg_indices,
                outcome=item["outcome"],
            )
        )

    raw_stats["kept_rows"] = len(rows)
    return rows, dropped, raw_stats, source_totals, source_in_world, source_filtered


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


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def build_dataset(
    runs_dirs: list[Path],
    output_dir: Path,
    *,
    val_ratio: float = 0.20,
    seed: int = 42,
    tokenizer_name: str | None = None,
    write_drive_txt: bool = False,
) -> dict[str, Any]:
    """Build Model 2 train/val JSONL splits and stats from `model2_turns.jsonl` run folders."""
    run_dirs = discover_run_dirs(runs_dirs)
    if not run_dirs:
        raise FileNotFoundError(
            f"No ASHAD run folders containing model2_turns.jsonl found under {[str(p) for p in runs_dirs]}"
        )

    all_rows: list[DecisionRow] = []
    total_dropped: Counter[str] = Counter()
    total_source_turns: Counter[str] = Counter()
    total_source_in_world: Counter[str] = Counter()
    total_source_filtered: dict[str, Counter[str]] = defaultdict(Counter)
    per_run_summary: list[dict[str, Any]] = []
    total_turns = 0
    total_outcomes = 0
    total_in_world_turns = 0
    total_harvested_neg = 0
    total_malformed_lines = 0

    for run_dir in run_dirs:
        run_id = run_dir.name
        turns, outcomes, malformed = _load_model2_log(run_dir / "model2_turns.jsonl")
        total_malformed_lines += malformed
        rows, dropped, rstats, src_tot, src_inw, src_filt = _build_run_rows(run_id, turns, outcomes)
        all_rows.extend(rows)
        total_dropped.update(dropped)
        total_source_turns.update(src_tot)
        total_source_in_world.update(src_inw)
        for src, cnts in src_filt.items():
            total_source_filtered[src].update(cnts)
        total_turns += rstats["turns"]
        total_outcomes += rstats["outcomes"]
        total_in_world_turns += rstats["in_world_turns"]
        total_harvested_neg += rstats["harvested_negatives"]
        run_sources = Counter(r.source for r in rows)
        per_run_summary.append({
            "run_id": run_id,
            "path": _display_path(run_dir),
            "malformed_lines": malformed,
            **rstats,
            "sources": dict(sorted(run_sources.items())),
            "dropped": dict(sorted(dropped.items())),
        })

    if not all_rows:
        raise RuntimeError(
            f"Zero usable Model 2 rows extracted across {len(run_dirs)} runs (filtered={dict(total_dropped)})"
        )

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
        sources = Counter(r.source for r in split_rows)
        plan_sources = Counter(r.plan_source or "none" for r in split_rows)
        exact_cnt = sum(1 for r in split_rows if r.candidates[r.label_index].exact_target)
        neg_rows = sum(1 for r in split_rows if r.negative_indices)
        neg_total = sum(len(r.negative_indices) for r in split_rows)
        return {
            "rows": len(split_rows),
            "runs": len({r.run_id for r in split_rows}),
            "label_verbs": dict(sorted(verbs.items())),
            "sources": dict(sorted(sources.items())),
            "plan_sources": dict(sorted(plan_sources.items())),
            "exact_target_labels": exact_cnt,
            "generic_target_labels": len(split_rows) - exact_cnt,
            "rows_with_negatives": neg_rows,
            "total_negative_annotations": neg_total,
        }

    train_by_src = Counter(r.source for r in train_rows)
    val_by_src = Counter(r.source for r in val_rows)
    plan_by_src: dict[str, Counter[str]] = defaultdict(Counter)
    for r in all_rows:
        plan_by_src[r.source][r.plan_source or "none"] += 1

    all_sources = sorted(set(total_source_turns) | set(train_by_src) | set(val_by_src))
    by_source: dict[str, dict[str, Any]] = {}
    for src in all_sources:
        kept_src = train_by_src[src] + val_by_src[src]
        by_source[src] = {
            "total_turns": total_source_turns[src],
            "in_world_turns": total_source_in_world[src],
            "usable_rows": kept_src,
            "train_rows": train_by_src[src],
            "val_rows": val_by_src[src],
            "filtered": dict(sorted(total_source_filtered[src].items())),
            "plan_sources": dict(sorted(plan_by_src[src].items())),
        }

    stats = {
        "input_format": "model2_turns",
        "runs_dirs": [_display_path(p) for p in runs_dirs],
        "runs_discovered": len(run_dirs),
        "runs_with_usable_rows": len(train_runs) + len(val_runs),
        "total_turns": total_turns,
        "total_outcomes": total_outcomes,
        "in_world_turns": total_in_world_turns,
        "malformed_lines": total_malformed_lines,
        "usable_rows": len(all_rows),
        "harvested_outcome_negatives": total_harvested_neg,
        "filtered": dict(sorted(total_dropped.items())),
        "by_source": by_source,
        "plan_sources": dict(sorted(Counter(r.plan_source or "none" for r in all_rows).items())),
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
    p = argparse.ArgumentParser(
        description="Build Model 2 ranked-choice dataset from ASHAD model2_turns.jsonl logs."
    )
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
        tokenizer_name=args.tokenizer,
        write_drive_txt=args.write_drive_txt,
    )
    src_summary = ", ".join(
        f"{src}={info['usable_rows']}/{info['total_turns']}"
        for src, info in stats["by_source"].items()
    )
    print(
        f"Built Model 2 dataset: {stats['train']['rows']} train ({stats['train']['runs']} runs) + "
        f"{stats['val']['rows']} val ({stats['val']['runs']} runs) from {stats['runs_discovered']} discovered runs "
        f"(usable={stats['usable_rows']}, sources=[{src_summary}], filtered={stats['filtered']}) -> {args.output_dir}"
    )
    print("Length stats:", json.dumps(stats["length_stats"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
