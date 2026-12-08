"""Canonical JSONL I/O and readable CSV review exporter for Model 1 V2 data pipeline.

Every pipeline stage reads/writes structured JSONL as the source of truth and can emit
a clean human-readable `review.csv` showing:
  id | category | mode | expect_escalate | goal | world_summary |
  tasks_to_create | detailed_tasks | schema_ok | judge_ok | judge_notes
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
import csv
import gzip
import json
import os
from pathlib import Path
import tempfile
from typing import TextIO

from vendor.model1 import ESCALATE_TOKEN

REVIEW_CSV_COLUMNS = [
    "id",
    "category",
    "family",
    "mode",
    "expect_escalate",
    "goal",
    "world_summary",
    "tasks_to_create",
    "detailed_tasks",
    "schema_ok",
    "judge_ok",
    "judge_notes",
]


def _jsonl_base_name(name: str) -> str | None:
    for suffix in (".jsonl.gz", ".jsonl.txt", ".jsonl"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return None


def replace_jsonl_suffix(path: Path, new_suffix: str) -> Path:
    """Replace `.jsonl`, `.jsonl.txt`, or `.jsonl.gz` suffix cleanly with `new_suffix`."""
    base = _jsonl_base_name(path.name)
    if base is not None:
        return path.with_name(base + new_suffix)
    return path.with_suffix(new_suffix)


def resolve_jsonl_path(path: Path) -> Path:
    """Resolve `.jsonl`, `.jsonl.txt`, or `.jsonl.gz` path directly."""
    if path.is_file():
        return path
    base = _jsonl_base_name(path.name)
    if base is None:
        return path
    for suffix in (".jsonl", ".jsonl.txt", ".jsonl.gz"):
        alt = path.with_name(base + suffix)
        if alt.is_file():
            return alt
    return path


def read_jsonl(path: Path) -> list[dict]:
    target = resolve_jsonl_path(path)
    if not target.is_file():
        return []
    rows: list[dict] = []
    opener = gzip.open if target.suffix == ".gz" else open
    with opener(target, "rt", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            rows.append(json.loads(raw))
    return rows


def _atomic_write(path: Path, encoding: str, write_fn: Callable[[TextIO], None], *, newline: str = "\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline=newline) as fh:
            write_fn(fh)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    if path.suffix == ".gz":
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as raw_fh:
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=9, mtime=0) as gz:
                    for row in rows:
                        gz.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return

    def _write(fh: TextIO) -> None:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    _atomic_write(path, "utf-8", _write)


def write_json(path: Path, payload: dict) -> None:
    _atomic_write(path, "utf-8", lambda fh: fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n"))


def summarize_world(snapshot: dict) -> str:
    """Compact human-readable summary of live world_state for CSV inspection."""
    parts: list[str] = []
    w = snapshot.get("world") or {}
    parts.append(f"money={w.get('money', 0)} tokens={w.get('island_tokens', 0)}")
    islands = w.get("unlocked_islands") or []
    parts.append(f"islands=[{','.join(islands)}]")
    stations = [k for k, v in (w.get("placed_stations") or {}).items() if v and k not in ("rocket_ship", "moar_npc", "moar_station")]
    if stations:
        parts.append(f"stations=[{','.join(sorted(stations))}]")
    if w.get("unlocked_recipes"):
        parts.append(f"unlocked_recipes=[{','.join(w['unlocked_recipes'][:5])}]")
    if w.get("completed_quests"):
        parts.append(f"quests_done=[{','.join(w['completed_quests'][:4])}]")
    if w.get("gates"):
        open_g = [k for k, v in sorted((w.get("gates") or {}).items()) if v]
        closed_g = [k for k, v in sorted((w.get("gates") or {}).items()) if not v]
        if open_g or closed_g:
            parts.append(f"gates(open={len(open_g)},closed={len(closed_g)})")

    for p in snapshot.get("players") or []:
        inv = {k: v for k, v in (p.get("inventory") or {}).items() if v}
        hb = set(p.get("hotbar") or [])
        non_base = {k: v for k, v in inv.items() if k not in ("hatchet", "mattock", "worn_hoe", "watering_plate")}
        missing_hb = [k for k in inv if k not in hb]
        pstr = f"{p['id']}@{p.get('island', '0,0')}"
        if non_base:
            pstr += " inv=" + ",".join(f"{k}:{v}" for k, v in sorted(non_base.items()))
        if missing_hb:
            pstr += " backpack_only=" + ",".join(sorted(missing_hb))
        parts.append(pstr)

    farm = w.get("farm") or {}
    farm_bits = []
    if farm.get("tiles_tilled"):
        farm_bits.append(f"tilled={farm['tiles_tilled']}")
    for k in ("crops_planted", "crops_watered", "crops_harvestable"):
        if farm.get(k):
            farm_bits.append(f"{k.replace('crops_', '')}={farm[k]}")
    if farm_bits:
        parts.append("farm(" + " ".join(farm_bits) + ")")

    rmap = snapshot.get("resource_map") or {}
    if not rmap:
        parts.append("resource_map=EMPTY")
    else:
        r_bits = []
        for sc, by_isl in sorted(rmap.items()):
            counts = "/".join(f"{isl}:{cnt}" for isl, cnt in sorted(by_isl.items()))
            r_bits.append(f"{sc}({counts})")
        parts.append("res=" + " ".join(r_bits[:6]))

    return " | ".join(parts)


def summarize_tasks_to_create(plan: dict | str | None) -> str:
    """Format Column 2 ('tasks to create': goal_spec + task_plan DAG) cleanly for CSV review."""
    if plan is None:
        return ""
    if plan == ESCALATE_TOKEN:
        return ESCALATE_TOKEN
    if not isinstance(plan, dict):
        return str(plan)

    lines: list[str] = []
    gs = plan.get("goal_spec") or {}
    preds = gs.get("predicates") or []
    xfers = gs.get("transfers") or []
    if preds:
        p_strs = []
        for p in preds:
            args = ",".join(f"{a['name']}={a['value']}" for a in p.get("args") or [])
            who = p.get("player") or p.get("scope")
            rel = "+delta " if p.get("baseline_relative") else ""
            p_strs.append(f"[{p.get('id')}:{who}] {p.get('fact')}({args}) {p.get('op')} {rel}{p.get('value')}")
        lines.append("PREDICATES: " + "; ".join(p_strs))
    if xfers:
        x_strs = [f"[{x.get('id')}] {x.get('giver')}->{x.get('receiver')} {x.get('count')}x {x.get('item_id')}" for x in xfers]
        lines.append("TRANSFERS: " + "; ".join(x_strs))

    tp = plan.get("task_plan") or {}
    tasks = tp.get("add_tasks") or []
    if tasks:
        t_strs = []
        for t in tasks:
            deps = f" deps={t['depends_on']}" if t.get("depends_on") else ""
            st = f" @{t['station_key']}" if t.get("station_key") else ""
            t_strs.append(f"{t.get('id')}(p{t.get('priority')}){st}{deps}: {t.get('objective')}")
        lines.append("TASKS: " + " -> ".join(t_strs))
    links = tp.get("link_transfer_prereqs") or []
    if links:
        l_strs = [f"{lk.get('transfer_give_id')}<-{lk.get('add_depends_on')}" for lk in links]
        lines.append("XFER_PREREQS: " + "; ".join(l_strs))
    return "\n".join(lines)


def summarize_detailed_tasks(plan: dict | str | None) -> str:
    """Format Column 3 ('detailed tasks': stage_plans steps/subgoals) cleanly for CSV review."""
    if plan is None:
        return ""
    if plan == ESCALATE_TOKEN:
        return ESCALATE_TOKEN
    if not isinstance(plan, dict):
        return ""

    stages = plan.get("stage_plans") or {}
    if not stages:
        return "(direct stages only)"

    lines: list[str] = []
    for sid, dec in stages.items():
        if not isinstance(dec, dict):
            continue
        mode = dec.get("mode")
        if mode == "steps":
            steps = [_fmt_step(s) for s in dec.get("steps") or []]
            lines.append(f"{sid}: " + " -> ".join(steps))
        elif mode == "subgoals":
            sg_strs = []
            for sg in dec.get("subgoals") or []:
                steps = [_fmt_step(s) for s in sg.get("steps") or []]
                body = " -> ".join(steps) if steps else "(container)"
                sg_strs.append(f"{sg.get('key')}[{body}]")
            lines.append(f"{sid}: " + " ; ".join(sg_strs))
        else:
            lines.append(f"{sid}: mode={mode}")
    return "\n".join(lines)


def _fmt_step(s: dict) -> str:
    ctrl = s.get("control") or "?"
    item = f" item={s['item']}" if s.get("item") else ""
    cnt = f" x{s['count']}" if s.get("count") not in (None, 1) else ""
    tgt = f" ({s['targets']})" if s.get("targets") else ""
    return f"{ctrl}{item}{cnt}{tgt}"


def write_review_csv(path: Path, rows: Iterable[dict]) -> None:
    """Write a human-readable review CSV from scenario/plan/judged JSONL rows."""
    def _write(fh: TextIO) -> None:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            snap = row.get("snapshot") or {}
            plan = row.get("plan")
            schema_chk = row.get("schema_check") or {}
            judge_chk = row.get("judge_check") or {}

            schema_ok = schema_chk.get("ok")
            judge_ok = judge_chk.get("ok")

            notes_parts: list[str] = []
            if schema_chk.get("errors"):
                notes_parts.append("SCHEMA: " + " | ".join(str(e) for e in schema_chk["errors"][:3]))
            if judge_chk.get("summary"):
                notes_parts.append("JUDGE: " + str(judge_chk["summary"]))
            if judge_chk.get("defects"):
                notes_parts.append("DEFECTS: " + " | ".join(str(d) for d in judge_chk["defects"][:4]))

            writer.writerow({
                "id": row.get("id", ""),
                "category": row.get("category", ""),
                "family": row.get("family", ""),
                "mode": snap.get("mode", ""),
                "expect_escalate": row.get("expect_escalate", ""),
                "goal": snap.get("goal", ""),
                "world_summary": summarize_world(snap),
                "tasks_to_create": summarize_tasks_to_create(plan),
                "detailed_tasks": summarize_detailed_tasks(plan),
                "schema_ok": "" if schema_ok is None else str(bool(schema_ok)),
                "judge_ok": "" if judge_ok is None else str(bool(judge_ok)),
                "judge_notes": " || ".join(notes_parts),
            })

    _atomic_write(path, "utf-8-sig", _write, newline="")
