"""Run Model 1 inference through Jinference and Gate 1, then summarize optional independent Gate 2 results."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from vendor import model1
from vendor.model1 import ESCALATE_TOKEN
from .agronauts_catalog import load_agronauts_world
from .llm_client import rows_by_id
from .review_csv import read_jsonl, write_json, write_jsonl, write_review_csv
from .schema import validate_bundle


def _load_eval_rows(val_path: Path) -> list[dict]:
    raw = read_jsonl(val_path)
    rows: list[dict] = []
    for idx, item in enumerate(raw, 1):
        # Support either val_meta.jsonl (has `snapshot` & `plan`) or standard chat val.jsonl (`messages`)
        if "snapshot" in item:
            rows.append({
                "id": item.get("id") or f"val_{idx:05d}",
                "category": item.get("category") or "unknown",
                "family": item.get("family") or "",
                "expect_escalate": item.get("plan") == ESCALATE_TOKEN,
                "target_items": item.get("target_items") or [],
                "target_buildings": item.get("target_buildings") or [],
                "target_quests": item.get("target_quests") or [],
                "snapshot": item["snapshot"],
                "gold_plan": item.get("plan"),
            })
        elif isinstance(item.get("messages"), list) and len(item["messages"]) == 3:
            snap = json.loads(item["messages"][1]["content"])
            asst = item["messages"][2]["content"].strip()
            gold = ESCALATE_TOKEN if asst == ESCALATE_TOKEN else json.loads(asst)
            rows.append({
                "id": f"val_{idx:05d}",
                "category": "escalate" if gold == ESCALATE_TOKEN else "val",
                "family": "",
                "expect_escalate": gold == ESCALATE_TOKEN,
                "target_items": [],
                "target_buildings": [],
                "target_quests": [],
                "snapshot": snap,
                "gold_plan": gold,
            })
    return rows


async def run_eval(args: argparse.Namespace) -> int:
    world = load_agronauts_world()
    rows = _load_eval_rows(args.val_file)
    if not rows:
        raise FileNotFoundError(f"No evaluation rows found in {args.val_file}")
    if args.limit is not None and args.limit > 0:
        rows = rows[: args.limit]

    settings = {
        key: value
        for key, value in (("jinference_host", args.host), ("jinference_port", args.port), ("jinference_model_path", args.model_path))
        if value is not None
    }
    config = model1.config_from_settings(settings)
    st = model1.status(settings)
    if not st["ready"]:
        raise RuntimeError(st["message"])
    served_model = st["model"]
    print(f"Evaluating {served_model} at {config.url} on {len(rows)} rows")
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    results: list[dict] = []

    # Run local Jinference inference sequentially (single GPU)
    for idx, row in enumerate(rows, 1):
        t0 = time.perf_counter()
        outcome, bundle = await model1.plan(row["snapshot"], config=config, model=served_model)
        latency_s = round(time.perf_counter() - t0, 3)

        if outcome == "escalate":
            pred_plan: dict | str | None = ESCALATE_TOKEN
            ok, errs, hall = validate_bundle(row["snapshot"], None, world)
        elif outcome == "bundle" and isinstance(bundle, dict):
            pred_plan = bundle
            ok, errs, hall = validate_bundle(row["snapshot"], bundle, world)
        else:
            pred_plan = None
            ok, errs, hall = False, [f"model1 outcome={outcome!r}"], []

        rec = {
            **row,
            "plan": pred_plan,
            "model1_outcome": outcome,
            "latency_s": latency_s,
            "schema_check": {
                "ok": ok,
                "errors": errs,
                "hallucinated_ids": hall,
            },
        }
        results.append(rec)
        print(f"  [infer {idx}/{len(rows)}] {row['id']} ({row['category']}) -> {outcome} gate1={'PASS' if ok else 'FAIL'} ({latency_s:.2f}s)", flush=True)

    out_dir = args.output_dir
    write_jsonl(out_dir / "eval_results.jsonl", results)
    write_review_csv(out_dir / "eval_review.csv", results)
    run = {
        "model": served_model,
        "val_file": str(args.val_file),
        "started_at": started_at,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    write_summary(results, run, out_dir)
    return 0


def write_summary(results: list[dict], run: dict, out_dir: Path, *, judged: bool = False) -> None:
    # Compute rich evaluation summary
    n = len(results)
    contract_ok = sum(1 for r in results if r["model1_outcome"] in ("bundle", "escalate"))
    gate1_ok = sum(1 for r in results if r["schema_check"]["ok"])
    hallucinated = sum(len(r["schema_check"]["hallucinated_ids"]) for r in results)
    gate2_ok = sum(1 for r in results if r["schema_check"]["ok"] and (r.get("judge_check") or {}).get("ok"))

    gold_esc = [r for r in results if r["expect_escalate"]]
    pred_esc = [r for r in results if r["model1_outcome"] == "escalate"]
    tp_esc = sum(1 for r in gold_esc if r["model1_outcome"] == "escalate")
    esc_recall = round(100.0 * tp_esc / len(gold_esc), 2) if gold_esc else None
    esc_precision = round(100.0 * tp_esc / len(pred_esc), 2) if pred_esc else None

    by_cat: dict[str, dict[str, int]] = {}
    failed_dims: Counter[str] = Counter()
    for r in results:
        cat = r["category"]
        b = by_cat.setdefault(cat, {"total": 0, "contract_ok": 0, "gate1_ok": 0, "gate2_ok": 0})
        b["total"] += 1
        if r["model1_outcome"] in ("bundle", "escalate"):
            b["contract_ok"] += 1
        if r["schema_check"]["ok"]:
            b["gate1_ok"] += 1
        if r["schema_check"]["ok"] and (r.get("judge_check") or {}).get("ok"):
            b["gate2_ok"] += 1
        for k, v in ((r.get("judge_check") or {}).get("checks") or {}).items():
            if v is False:
                failed_dims[k] += 1

    avg_lat = round(sum(r["latency_s"] for r in results) / n, 3) if n else 0.0
    summary = {
        **run,
        "total": n,
        "contract_valid_rate_pct": round(100.0 * contract_ok / n, 2) if n else 0.0,
        "gate1_schema_pass_rate_pct": round(100.0 * gate1_ok / n, 2) if n else 0.0,
        "gate2_judge_pass_rate_pct": round(100.0 * gate2_ok / n, 2) if judged and n else None,
        "total_hallucinated_ids": hallucinated,
        "escalation_recall_pct": esc_recall,
        "escalation_precision_pct": esc_precision,
        "avg_latency_s": avg_lat,
        "failed_rubric_dimensions": dict(sorted(failed_dims.items())),
        "by_category": dict(sorted(by_cat.items())),
    }

    write_json(out_dir / "eval_summary.json", summary)
    print("\n=== Model 1 Evaluation Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-file", type=Path, default=Path("datasets/model1/v2_colab_ready/val_meta.jsonl"), help="Held-out val_meta.jsonl or val.jsonl.")
    p.add_argument("--output-dir", type=Path, default=Path("work/eval"), help="Output directory for eval_results.jsonl, eval_review.csv, eval_summary.json.")
    p.add_argument("--host", type=str, default=None, help=f"Jinference host (default: {model1.DEFAULT_HOST}).")
    p.add_argument("--port", type=int, default=None, help=f"Jinference port (default: {model1.DEFAULT_PORT}).")
    p.add_argument(
        "--model-path",
        type=str,
        default=None,
        help=f"Model 1 GGUF Jinference serves (default: ASHAD's default path); its file stem is the served model id ({model1.MODEL_NAME}).",
    )
    p.add_argument("--judged", type=Path, help="Summarize Gate 2 results for this output directory without rerunning inference.")
    p.add_argument("--limit", type=int, default=None, help="Optional cap on number of val rows to evaluate.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.judged:
        originals = rows_by_id(args.output_dir / "eval_results.jsonl")
        judged = rows_by_id(args.judged)
        if not originals or originals.keys() != judged.keys() or any(
            {key: value for key, value in judged[row_id].items() if key != "judge_check"} != row
            or "judge_check" not in judged[row_id]
            for row_id, row in originals.items()
        ):
            raise ValueError("Judged rows must match this inference run")
        path = args.output_dir / "eval_summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        run = {key: summary[key] for key in ("model", "val_file", "started_at", "elapsed_seconds")}
        write_summary(list(judged.values()), run, args.output_dir, judged=True)
        return 0
    return asyncio.run(run_eval(args))


if __name__ == "__main__":
    raise SystemExit(main())
