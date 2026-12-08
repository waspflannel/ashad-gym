"""Train Model 2: clean Qwen3.5-0.8B + listwise candidate scoring head + val calibration."""
from __future__ import annotations

import argparse
import contextlib
import math
from pathlib import Path
import random
import time
from typing import Any

import torch

from gym.review_csv import read_jsonl, resolve_jsonl_path, write_json

from .build_dataset import measure_length_stats
from .model import (
    DEFAULT_BASE_MODEL,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MIN_MARGIN,
    DecisionScorerModel,
    collate_encoded_turns,
    compute_decision_loss,
    create_scorer_and_tokenizer,
    encode_turn,
    fit_temperature,
    save_scorer_checkpoint,
    select_escalation_threshold,
)
from .schema import DecisionRow


def _load_split(path: Path) -> list[DecisionRow]:
    resolved = resolve_jsonl_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Model 2 split not found: {path}")
    return [DecisionRow.model_validate(raw) for raw in read_jsonl(resolved)]


def _permute_row_candidates(row: DecisionRow, rng: random.Random) -> DecisionRow:
    """Shuffle candidate order so the causal backbone cannot exploit candidate list position."""
    n = len(row.candidates)
    order = list(range(n))
    rng.shuffle(order)
    inv = {old_idx: new_idx for new_idx, old_idx in enumerate(order)}
    return DecisionRow(
        **{
            **row.model_dump(),
            "candidates": [row.candidates[i].model_dump() for i in order],
            "label_index": inv[row.label_index],
            "negative_indices": sorted(inv[i] for i in row.negative_indices),
        }
    )


def _select_device(requested: str) -> tuple[str, torch.dtype | None]:
    if requested == "cpu":
        return "cpu", None
    if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    return "cpu", None


def _autocast_ctx(device: str, dtype: torch.dtype | None):
    if device == "cuda" and dtype is not None:
        return torch.amp.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


@torch.inference_mode()
def evaluate_split(
    scorer: DecisionScorerModel,
    tokenizer: Any,
    rows: list[DecisionRow],
    *,
    max_length: int,
    batch_size: int,
    device: str,
    dtype: torch.dtype | None = None,
    neg_weight: float,
    neg_margin: float,
) -> tuple[dict[str, Any], list[torch.Tensor], list[int]]:
    scorer.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[int] = []
    losses: list[float] = []
    top1_hits = 0
    top3_hits = 0

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        encoded = [encode_turn(tokenizer, r.state_text, r.candidates, max_length=max_length) for r in batch]
        input_ids, attention_mask, spans = collate_encoded_turns(encoded, pad_id)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        with _autocast_ctx(device, dtype):
            batch_logits = scorer(input_ids, attention_mask, spans)

        labels = [r.label_index for r in batch]
        negs = [r.negative_indices for r in batch]
        loss = compute_decision_loss(batch_logits, labels, negs, neg_weight=neg_weight, neg_margin=neg_margin)
        losses.append(float(loss.item()) * len(batch))

        for logits, label in zip(batch_logits, labels):
            cpu_logits = logits.detach().cpu().float()
            all_logits.append(cpu_logits)
            all_labels.append(label)
            topk = torch.topk(cpu_logits, k=min(3, cpu_logits.numel())).indices.tolist()
            if topk[0] == label:
                top1_hits += 1
            if label in topk:
                top3_hits += 1

    n = len(rows)
    metrics = {
        "rows": n,
        "loss": round(sum(losses) / max(1, n), 5),
        "top1_accuracy": round(top1_hits / max(1, n), 4),
        "top3_accuracy": round(top3_hits / max(1, n), 4),
    }
    return metrics, all_logits, all_labels


def train_model2(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_rows = _load_split(args.dataset_dir / "train.jsonl")
    val_rows = _load_split(args.dataset_dir / "val.jsonl")
    if not train_rows or not val_rows:
        raise ValueError("Both train.jsonl and val.jsonl must contain rows")

    overlap = sorted({r.run_id for r in train_rows} & {r.run_id for r in val_rows})
    if overlap:
        raise ValueError(f"Run leakage detected between train and val splits: {overlap}")

    device, dtype = _select_device(args.device)
    print(f"Device: {device} (dtype={dtype or 'float32'})", flush=True)
    print(f"Loaded {len(train_rows)} train + {len(val_rows)} val rows from {args.dataset_dir}", flush=True)

    use_lora = args.lora and not args.tiny_smoke
    # On fp16 GPUs (e.g. T4), full fine-tuning needs fp32 master weights for GradScaler + autocast.
    load_dtype = None if (dtype == torch.float16 and not use_lora) else dtype
    scorer, tokenizer, meta = create_scorer_and_tokenizer(
        base_model=args.base_model,
        use_lora=use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        head_hidden_dim=args.head_hidden_dim,
        dropout=args.dropout,
        tiny_smoke=args.tiny_smoke,
        device=device,
        dtype=load_dtype,
    )
    meta["max_length"] = args.max_length

    if device == "cuda" and not args.tiny_smoke and hasattr(scorer.backbone, "gradient_checkpointing_enable"):
        scorer.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if use_lora and hasattr(scorer.backbone, "enable_input_require_grads"):
            scorer.backbone.enable_input_require_grads()

    # Report exact token lengths using the active tokenizer
    train_len_stats = measure_length_stats(train_rows, tokenizer_name=None)
    val_len_stats = measure_length_stats(val_rows, tokenizer_name=None)
    train_toks = [len(encode_turn(tokenizer, r.state_text, r.candidates, max_length=args.max_length).input_ids) for r in train_rows]
    val_toks = [len(encode_turn(tokenizer, r.state_text, r.candidates, max_length=args.max_length).input_ids) for r in val_rows]
    print(
        f"Token lengths (max_length={args.max_length}): "
        f"train min={min(train_toks)} p50={sorted(train_toks)[len(train_toks)//2]} max={max(train_toks)} | "
        f"val min={min(val_toks)} p50={sorted(val_toks)[len(val_toks)//2]} max={max(val_toks)}",
        flush=True,
    )

    trainable_params = sum(p.numel() for p in scorer.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in scorer.parameters())
    print(f"Parameters: {trainable_params:,} trainable / {total_params:,} total ({100.0 * trainable_params / total_params:.2f}%)", flush=True)

    backbone_params = [p for p in scorer.backbone.parameters() if p.requires_grad]
    head_params = [p for p in scorer.head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.head_lr, "weight_decay": args.weight_decay},
        ]
    )

    steps_per_epoch = max(1, math.ceil(len(train_rows) / (args.batch_size * args.grad_accum)))
    total_steps = args.max_steps if args.max_steps else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_scaler = device == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    rng = random.Random(args.seed)
    started = time.perf_counter()

    best_val_loss = float("inf")
    best_backbone_state: dict[str, torch.Tensor] | None = None
    best_head_state: dict[str, torch.Tensor] | None = None
    best_val_logits: list[torch.Tensor] = []
    best_val_labels: list[int] = []
    trainable_backbone_keys = {k for k, p in scorer.backbone.named_parameters() if p.requires_grad}
    history: list[dict[str, Any]] = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        scorer.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        epoch_loss = 0.0
        seen_rows = 0
        optimizer.zero_grad(set_to_none=True)
        num_batches = math.ceil(len(order) / args.batch_size)

        for batch_idx in range(num_batches):
            start = batch_idx * args.batch_size
            batch_idxs = order[start : start + args.batch_size]
            batch = [
                _permute_row_candidates(train_rows[i], rng) if args.shuffle_candidates else train_rows[i]
                for i in batch_idxs
            ]
            encoded = [encode_turn(tokenizer, r.state_text, r.candidates, max_length=args.max_length) for r in batch]
            input_ids, attention_mask, spans = collate_encoded_turns(encoded, pad_id)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            window_start = (batch_idx // args.grad_accum) * args.grad_accum
            accum_steps = min(args.grad_accum, num_batches - window_start)

            with _autocast_ctx(device, dtype):
                batch_logits = scorer(input_ids, attention_mask, spans)
                labels = [r.label_index for r in batch]
                negs = [r.negative_indices for r in batch]
                loss = compute_decision_loss(
                    batch_logits, labels, negs, neg_weight=args.neg_weight, neg_margin=args.neg_margin
                )
            scaled_loss = loss / accum_steps
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            epoch_loss += float(loss.item()) * len(batch)
            seen_rows += len(batch)

            is_window_end = (batch_idx - window_start + 1) == accum_steps
            if is_window_end:
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if args.max_steps and global_step >= args.max_steps:
                    break

        val_metrics, val_logits, val_labels = evaluate_split(
            scorer,
            tokenizer,
            val_rows,
            max_length=args.max_length,
            batch_size=args.batch_size,
            device=device,
            dtype=dtype,
            neg_weight=args.neg_weight,
            neg_margin=args.neg_margin,
        )
        train_loss = round(epoch_loss / max(1, seen_rows), 5)
        entry = {"epoch": epoch, "step": global_step, "train_loss": train_loss, **val_metrics}
        history.append(entry)
        print(
            f"Epoch {epoch}/{args.epochs} (step={global_step}): "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_top1={val_metrics['top1_accuracy']:.4f} val_top3={val_metrics['top3_accuracy']:.4f}",
            flush=True,
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_head_state = {k: v.detach().cpu().clone() for k, v in scorer.head.state_dict().items()}
            best_backbone_state = {
                k: v.detach().cpu().clone()
                for k, v in scorer.backbone.state_dict().items()
                if k in trainable_backbone_keys
            }
            best_val_logits = val_logits
            best_val_labels = val_labels

        if args.max_steps and global_step >= args.max_steps:
            break

    if best_head_state is not None:
        scorer.head.load_state_dict(best_head_state)
    if best_backbone_state is not None:
        scorer.backbone.load_state_dict(best_backbone_state, strict=False)

    # Fit post-hoc temperature scaling and escalation threshold on validation logits
    temperature = fit_temperature(best_val_logits, best_val_labels)
    calibration = select_escalation_threshold(
        best_val_logits,
        best_val_labels,
        temperature=temperature,
        target_precision=args.target_precision,
        min_margin=args.min_margin,
    )

    save_scorer_checkpoint(args.output_dir, scorer, tokenizer, meta, calibration)

    summary = {
        "base_model": args.base_model,
        "tiny_smoke": args.tiny_smoke,
        "use_lora": meta["use_lora"],
        "device": device,
        "dataset_dir": str(args.dataset_dir),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "best_val_loss": round(best_val_loss, 5),
        "calibration": {k: v for k, v in calibration.items() if k != "curve"},
        "token_lengths": {
            "train_chars": train_len_stats["prompt_chars"],
            "val_chars": val_len_stats["prompt_chars"],
            "train_max_tok": max(train_toks),
            "val_max_tok": max(val_toks),
        },
        "history": history,
    }
    write_json(args.output_dir / "train_summary.json", summary)
    print(
        f"Saved Model 2 checkpoint -> {args.output_dir} "
        f"(temp={calibration['temperature']}, threshold={calibration['confidence_threshold']}, "
        f"val_sel_acc={calibration['val_selective_accuracy']}, val_esc_rate={calibration['val_escalation_rate']})",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train ASHAD Model 2 (Qwen3.5-0.8B + scoring head).")
    p.add_argument("--dataset-dir", type=Path, default=Path("work/model2/active_runs"), help="Directory containing train.jsonl and val.jsonl.")
    p.add_argument("--output-dir", type=Path, default=Path("models/model2/run"), help="Checkpoint output directory.")
    p.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL, help=f"Clean base model (default: {DEFAULT_BASE_MODEL}).")
    p.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH, help=f"Max token length (default: {DEFAULT_MAX_LENGTH}).")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4, help="Backbone / LoRA learning rate.")
    p.add_argument("--head-lr", type=float, default=1e-3, help="Scoring head learning rate.")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--neg-weight", type=float, default=0.5, help="Weight on outcome-negative margin loss.")
    p.add_argument("--neg-margin", type=float, default=1.0, help="Margin pushing known failed/no_effect negatives below positive.")
    p.add_argument("--head-hidden-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lora", action=argparse.BooleanOptionalAction, default=True, help="Use LoRA adapters on backbone (default: true).")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--shuffle-candidates", action=argparse.BooleanOptionalAction, default=True, help="Shuffle candidate order during training.")
    p.add_argument("--target-precision", type=float, default=0.90, help="Target selective accuracy when picking escalation threshold on val.")
    p.add_argument("--min-margin", type=float, default=DEFAULT_MIN_MARGIN, help="Minimum top1-top2 probability margin.")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--tiny-smoke", action="store_true", help="Run fast offline smoke test with a tiny randomly-initialized Qwen2 backbone.")
    p.add_argument("--max-steps", type=int, default=None, help="Optional max optimizer steps cap.")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    train_model2(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
