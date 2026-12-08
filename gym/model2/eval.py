"""Evaluate Model 2 checkpoints and deterministic baselines on held-out run splits.

Reports:
  - Baselines: `first_candidate`, `most_frequent_verb`, `uniform_random`
  - Model 2: top-1 accuracy, top-3 accuracy, MRR, negative avoidance rate
  - Calibration: NLL (pre/post temperature), 10-bin ECE, Brier score
  - Escalation rate vs selective accuracy curve across confidence thresholds
  - Online single-decision latency (p50/p95/mean ms) on CPU and GPU (when available)
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import json
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F

from gym.review_csv import read_jsonl, resolve_jsonl_path, write_json

from .model import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_MIN_MARGIN,
    collate_encoded_turns,
    encode_turn,
    load_scorer_checkpoint,
    score_to_prediction,
    select_escalation_threshold,
)
from .schema import DecisionRow


def _load_rows(path: Path) -> list[DecisionRow]:
    resolved = resolve_jsonl_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    return [DecisionRow.model_validate(raw) for raw in read_jsonl(resolved)]


def compute_baselines(val_rows: list[DecisionRow], train_rows: list[DecisionRow] | None = None) -> dict[str, Any]:
    """Compute deterministic baseline scores on `val_rows`."""
    n = len(val_rows)
    if n == 0:
        return {}

    # 1. First candidate baseline
    first_top1 = sum(1 for r in val_rows if r.label_index == 0)
    first_top3 = sum(1 for r in val_rows if r.label_index < 3)

    # 2. Most frequent verb baseline (fitted on train_rows if provided, else val_rows)
    fit_rows = train_rows if train_rows else val_rows
    verb_counts = Counter(r.candidates[r.label_index].verb for r in fit_rows)
    most_common_verb = verb_counts.most_common(1)[0][0] if verb_counts else ""
    verb_rank = {verb: rank for rank, (verb, _) in enumerate(verb_counts.most_common())}

    mfv_top1 = 0
    mfv_top3 = 0
    for r in val_rows:
        ranked = sorted(
            range(len(r.candidates)),
            key=lambda i: (verb_rank.get(r.candidates[i].verb, 10**6), i),
        )
        if ranked[0] == r.label_index:
            mfv_top1 += 1
        if r.label_index in ranked[:3]:
            mfv_top3 += 1

    # 3. Analytical uniform random baseline
    rand_top1 = sum(1.0 / len(r.candidates) for r in val_rows) / n
    rand_top3 = sum(min(3, len(r.candidates)) / len(r.candidates) for r in val_rows) / n

    return {
        "rows": n,
        "first_candidate": {
            "top1_accuracy": round(first_top1 / n, 4),
            "top3_accuracy": round(first_top3 / n, 4),
        },
        "most_frequent_verb": {
            "top_verb": most_common_verb,
            "fitted_on": "train" if train_rows else "val",
            "top1_accuracy": round(mfv_top1 / n, 4),
            "top3_accuracy": round(mfv_top3 / n, 4),
        },
        "uniform_random": {
            "top1_accuracy": round(rand_top1, 4),
            "top3_accuracy": round(rand_top3, 4),
        },
    }


def compute_calibration_metrics(
    logits_list: list[torch.Tensor],
    labels: list[int],
    *,
    temperature: float,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute pre/post-temperature NLL, 10-bin ECE, and multiclass Brier score."""
    n = len(logits_list)
    if n == 0:
        return {}

    nll_raw = 0.0
    nll_cal = 0.0
    brier = 0.0
    confs: list[float] = []
    corrects: list[float] = []

    temp = max(1e-3, float(temperature))
    for logits, label in zip(logits_list, labels):
        f_logits = logits.detach().float()
        nll_raw -= float(F.log_softmax(f_logits, dim=0)[label].item())
        cal_log_p = F.log_softmax(f_logits / temp, dim=0)
        nll_cal -= float(cal_log_p[label].item())

        probs = torch.exp(cal_log_p)
        top_prob, top_idx = torch.max(probs, dim=0)
        confs.append(float(top_prob.item()))
        corrects.append(1.0 if int(top_idx.item()) == label else 0.0)

        one_hot = torch.zeros_like(probs)
        one_hot[label] = 1.0
        brier += float(((probs - one_hot) ** 2).sum().item())

    ece = 0.0
    bins_report: list[dict[str, Any]] = []
    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        in_bin = [
            (c, ok)
            for c, ok in zip(confs, corrects)
            if (c >= lo if b == 0 else c > lo) and c <= hi
        ]
        if not in_bin:
            continue
        avg_conf = sum(c for c, _ in in_bin) / len(in_bin)
        avg_acc = sum(ok for _, ok in in_bin) / len(in_bin)
        ece += (len(in_bin) / n) * abs(avg_acc - avg_conf)
        bins_report.append({
            "bin": f"({lo:.1f},{hi:.1f}]",
            "count": len(in_bin),
            "avg_confidence": round(avg_conf, 4),
            "avg_accuracy": round(avg_acc, 4),
        })

    return {
        "temperature": temperature,
        "nll_before_temp": round(nll_raw / n, 5),
        "nll_after_temp": round(nll_cal / n, 5),
        "ece_10bin": round(ece, 5),
        "brier_score": round(brier / n, 5),
        "reliability_bins": bins_report,
    }


@torch.inference_mode()
def _benchmark_loaded_scorer(
    scorer: Any,
    tokenizer: Any,
    calibration: dict[str, Any],
    rows: list[DecisionRow],
    *,
    device: str,
    dtype: torch.dtype | None,
    max_length: int,
    num_runs: int,
) -> dict[str, Any]:
    """Measure single-decision online inference latency (batch size 1) on an already-loaded scorer."""
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    sample_rows = [rows[i % len(rows)] for i in range(max(1, num_runs))]
    temp = float(calibration.get("temperature", 1.0))
    tau = float(calibration.get("confidence_threshold", 0.35))
    margin = float(calibration.get("min_margin", DEFAULT_MIN_MARGIN))
    autocast = torch.amp.autocast("cuda", dtype=dtype) if (device == "cuda" and dtype is not None) else contextlib.nullcontext()

    # Warmup
    warm_enc = encode_turn(tokenizer, sample_rows[0].state_text, sample_rows[0].candidates, max_length=max_length)
    ids, mask, spans = collate_encoded_turns([warm_enc], pad_id)
    with autocast:
        _ = scorer(ids.to(device), mask.to(device), spans)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    end_to_end_ms: list[float] = []
    forward_ms: list[float] = []
    for r in sample_rows:
        t0 = time.perf_counter()
        enc = encode_turn(tokenizer, r.state_text, r.candidates, max_length=max_length)
        ids, mask, spans = collate_encoded_turns([enc], pad_id)
        ids = ids.to(device)
        mask = mask.to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t_fwd = time.perf_counter()
        with autocast:
            logits = scorer(ids, mask, spans)[0]
        if device == "cuda":
            torch.cuda.synchronize()
        t_after = time.perf_counter()
        _ = score_to_prediction(logits, r.candidates, temperature=temp, confidence_threshold=tau, min_margin=margin)
        t_end = time.perf_counter()
        forward_ms.append((t_after - t_fwd) * 1000.0)
        end_to_end_ms.append((t_end - t0) * 1000.0)

    def _stats(vals: list[float]) -> dict[str, float]:
        ordered = sorted(vals)
        n = len(ordered)
        return {
            "p50_ms": round(ordered[n // 2], 2),
            "p95_ms": round(ordered[min(n - 1, int(round(0.95 * (n - 1))))], 2),
            "mean_ms": round(sum(ordered) / n, 2),
        }

    out: dict[str, Any] = {
        "device": device,
        "available": True,
        "runs": len(sample_rows),
        "forward_only": _stats(forward_ms),
        "end_to_end": _stats(end_to_end_ms),
    }
    if device == "cuda":
        out["gpu_name"] = torch.cuda.get_device_name(0)
        out["max_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    return out


@torch.inference_mode()
def benchmark_latency(
    checkpoint_dir: Path,
    rows: list[DecisionRow],
    *,
    device: str,
    max_length: int,
    num_runs: int = 25,
) -> dict[str, Any]:
    """Load checkpoint onto `device` and measure single-decision online inference latency."""
    if device == "cuda" and not torch.cuda.is_available():
        return {"device": "cuda", "available": False}

    dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device == "cuda"
        else None
    )
    scorer, tokenizer, _, calibration = load_scorer_checkpoint(checkpoint_dir, device=device, dtype=dtype)
    return _benchmark_loaded_scorer(
        scorer, tokenizer, calibration, rows, device=device, dtype=dtype, max_length=max_length, num_runs=num_runs
    )


@torch.inference_mode()
def evaluate_checkpoint(
    checkpoint_dir: Path,
    val_rows: list[DecisionRow],
    *,
    device: str = "auto",
    latency_runs: int = 25,
) -> dict[str, Any]:
    """Run full accuracy, calibration, escalation-curve, negative-avoidance, and latency eval."""
    eval_device = "cuda" if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else "cpu"
    dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if eval_device == "cuda"
        else None
    )
    scorer, tokenizer, meta, calibration = load_scorer_checkpoint(checkpoint_dir, device=eval_device, dtype=dtype)
    max_length = int(meta.get("max_length", DEFAULT_MAX_LENGTH))
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    temp = float(calibration.get("temperature", 1.0))
    tau = float(calibration.get("confidence_threshold", 0.35))
    min_margin = float(calibration.get("min_margin", DEFAULT_MIN_MARGIN))
    autocast = torch.amp.autocast("cuda", dtype=dtype) if (eval_device == "cuda" and dtype is not None) else contextlib.nullcontext()

    logits_list: list[torch.Tensor] = []
    labels: list[int] = []
    top1_hits = 0
    top3_hits = 0
    mrr_sum = 0.0
    neg_rows = 0
    neg_avoided = 0
    pos_minus_neg_margins: list[float] = []
    by_verb: dict[str, dict[str, int]] = {}
    accepted_correct = 0
    accepted_total = 0

    for r in val_rows:
        enc = encode_turn(tokenizer, r.state_text, r.candidates, max_length=max_length)
        ids, mask, spans = collate_encoded_turns([enc], pad_id)
        with autocast:
            logits = scorer(ids.to(eval_device), mask.to(eval_device), spans)[0].detach().cpu().float()
        logits_list.append(logits)
        labels.append(r.label_index)

        ranked = torch.argsort(logits, descending=True).tolist()
        rank_pos = ranked.index(r.label_index) + 1
        hit1 = rank_pos == 1
        hit3 = rank_pos <= 3
        top1_hits += int(hit1)
        top3_hits += int(hit3)
        mrr_sum += 1.0 / rank_pos

        gold_verb = r.candidates[r.label_index].verb
        vb = by_verb.setdefault(gold_verb, {"total": 0, "top1": 0, "top3": 0})
        vb["total"] += 1
        vb["top1"] += int(hit1)
        vb["top3"] += int(hit3)

        if r.negative_indices:
            neg_rows += 1
            if ranked[0] not in r.negative_indices:
                neg_avoided += 1
            pos_val = float(logits[r.label_index].item())
            max_neg = max(float(logits[ni].item()) for ni in r.negative_indices)
            pos_minus_neg_margins.append(pos_val - max_neg)

        pred = score_to_prediction(logits, r.candidates, temperature=temp, confidence_threshold=tau, min_margin=min_margin)
        if not pred["escalate"]:
            accepted_total += 1
            accepted_correct += int(pred["chosen_index"] == r.label_index)

    n = len(val_rows)
    cal_metrics = compute_calibration_metrics(logits_list, labels, temperature=temp)
    esc_curve = select_escalation_threshold(
        logits_list,
        labels,
        temperature=temp,
        target_precision=float(calibration.get("target_precision", 0.90)),
        min_margin=min_margin,
    )["curve"]

    # Reuse the already-loaded scorer for eval_device latency, then free GPU memory before CPU check.
    if eval_device == "cuda":
        gpu_latency = _benchmark_loaded_scorer(
            scorer, tokenizer, calibration, val_rows, device="cuda", dtype=dtype, max_length=max_length, num_runs=latency_runs
        )
        del scorer
        torch.cuda.empty_cache()
        cpu_runs = latency_runs if meta.get("tiny_smoke") else min(5, latency_runs)
        cpu_latency = benchmark_latency(checkpoint_dir, val_rows, device="cpu", max_length=max_length, num_runs=cpu_runs)
    else:
        cpu_latency = _benchmark_loaded_scorer(
            scorer, tokenizer, calibration, val_rows, device="cpu", dtype=None, max_length=max_length, num_runs=latency_runs
        )
        del scorer
        gpu_latency = {"device": "cuda", "available": False}
    latency = {"cpu": cpu_latency, "gpu": gpu_latency}

    return {
        "checkpoint": str(checkpoint_dir),
        "base_model": meta.get("base_model"),
        "tiny_smoke": bool(meta.get("tiny_smoke")),
        "rows": n,
        "top1_accuracy": round(top1_hits / max(1, n), 4),
        "top3_accuracy": round(top3_hits / max(1, n), 4),
        "mrr": round(mrr_sum / max(1, n), 4),
        "operating_point": {
            "confidence_threshold": tau,
            "min_margin": min_margin,
            "coverage": round(accepted_total / max(1, n), 4),
            "escalation_rate": round(1.0 - (accepted_total / max(1, n)), 4),
            "selective_accuracy": round(accepted_correct / accepted_total, 4) if accepted_total else None,
            "accepted_count": accepted_total,
        },
        "outcome_negatives": {
            "rows_with_negatives": neg_rows,
            "negative_avoidance_rate": round(neg_avoided / neg_rows, 4) if neg_rows else None,
            "mean_pos_minus_worst_neg_logit": (
                round(sum(pos_minus_neg_margins) / len(pos_minus_neg_margins), 4)
                if pos_minus_neg_margins
                else None
            ),
        },
        "calibration": cal_metrics,
        "escalation_curve": esc_curve,
        "by_verb": {
            v: {
                "total": d["total"],
                "top1_accuracy": round(d["top1"] / d["total"], 4),
                "top3_accuracy": round(d["top3"] / d["total"], 4),
            }
            for v, d in sorted(by_verb.items())
        },
        "latency": latency,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate ASHAD Model 2 decision scorer and baselines.")
    p.add_argument("--val-file", type=Path, default=Path("work/model2/active_runs/val.jsonl"))
    p.add_argument("--train-file", type=Path, default=None, help="Optional train.jsonl to fit most-frequent-verb baseline (defaults to sibling train.jsonl).")
    p.add_argument("--checkpoint", type=Path, default=None, help="Trained Model 2 checkpoint directory.")
    p.add_argument("--output-dir", type=Path, default=Path("work/model2/eval"))
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--latency-runs", type=int, default=25)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    val_rows = _load_rows(args.val_file)
    train_path = args.train_file or args.val_file.with_name("train.jsonl")
    train_rows = _load_rows(train_path) if resolve_jsonl_path(train_path).is_file() else None

    report: dict[str, Any] = {
        "val_file": str(args.val_file),
        "baselines": compute_baselines(val_rows, train_rows),
        "model": None,
    }
    if args.checkpoint is not None:
        report["model"] = evaluate_checkpoint(
            args.checkpoint,
            val_rows,
            device=args.device,
            latency_runs=args.latency_runs,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "eval_report.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
