#!/usr/bin/env python3
"""ASHAD Model #1 — standalone Colab training script (Qwen3-4B QLoRA).

Standalone trainer for a GPU machine. Run from a clone of ashad-gym.
"""
from __future__ import annotations

import gc
import gzip
import inspect
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYTHONUNBUFFERED", "1")
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

# Unsloth must be imported before transformers / trl / peft.
import unsloth  # noqa: F401
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

import torch
from datasets import Dataset
from transformers import AutoTokenizer, DataCollatorForSeq2Seq
from trl import SFTConfig, SFTTrainer


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_MODEL = "unsloth/Qwen3-4B"

MAX_SEQ_LENGTH = 18432  # Covers compacted v2_colab_ready (max 10,572) and seed300/combined batches (~16k compacted, 17,435 raw) with zero truncation.
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.0
SEED = 3407

DATASET_DIR = Path(__file__).resolve().parents[1] / "datasets/model1/v2_colab_ready"
DRIVE_ROOT = Path(os.environ.get("ASHAD_MODEL1_OUTPUT", "models/model1"))
TRAIN_PATH = DATASET_DIR / "train.jsonl"
VAL_PATH = DATASET_DIR / "val.jsonl"
CHECKPOINT_DIR = DRIVE_ROOT / "checkpoints"
OUTPUT_DIR = DRIVE_ROOT / "output"

NUM_EPOCHS = 3
LEARNING_RATE = 1e-4
PER_DEVICE_BATCH_SIZE = 1  # A100 40GB/80GB memory-safe at MAX_SEQ_LENGTH=18432 with Unsloth gradient checkpointing.
GRAD_ACCUM_STEPS = 8       # 1 x 8 = effective batch 8.
EVAL_EVERY_STEPS = 50
SAVE_EVERY_STEPS = 50
WARMUP_RATIO = 0.03
MAX_NEW_TOKENS = 4096  # Matches ashad/model1.py ANSWER_TOKENS.
MAX_STEPS = None

ESCALATE_TOKEN = "<|escalate|>"
REQUIRED_BUNDLE_KEYS = ("goal_spec", "task_plan", "stage_plans")
REQUIRED_SNAPSHOT_KEYS = ("goal", "player_count", "mode", "players", "world", "resource_map")
QWEN_INSTRUCTION_PART = "<|im_start|>user\n"
QWEN_RESPONSE_PART = "<|im_start|>assistant\n"
QWEN_RESPONSE_END = "<|im_end|>"

RESUME_FROM_CHECKPOINT = True
EVAL_MAX_SAMPLES = 50  # Fast Colab smoke eval; run gym/eval_model1.py locally for full Gate 1 + Gate 2 scoring.
# Merging a 4-bit QLoRA adapter into 16-bit Qwen3-4B or quantizing below q8_0 breaks escalation and drops required
# fields (see gym/export_model1_gguf.py). Keep these False and export q8_0 locally from lora_adapter/.
EXPORT_MERGED_16BIT = False
EXPORT_Q4_K_M = False
EXPORT_Q6_K = False


def log(*args, **kwargs) -> None:
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def resolve_jsonl_path(path: Path) -> Path:
    """Resolve `.jsonl`, `.jsonl.txt`, or `.jsonl.gz` path directly."""
    if path.is_file():
        return path
    name = path.name
    base = None
    for suffix in (".jsonl.gz", ".jsonl.txt", ".jsonl"):
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            break
    if base is None:
        return path
    for suffix in (".jsonl", ".jsonl.txt", ".jsonl.gz"):
        alt = path.with_name(base + suffix)
        if alt.is_file():
            return alt
    return path


def read_jsonl(path: Path) -> list[dict]:
    target = resolve_jsonl_path(path)
    rows = []
    opener = gzip.open if target.suffix == ".gz" else open
    with opener(target, "rt", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            rec["_line"] = line_no
            rows.append(rec)
    return rows


def format_issues(rec: dict) -> list[str]:
    issues = []
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 3:
        return ["record must have messages: [{role: system|user|assistant, content: ...}] (exactly 3)"]
    roles = [m.get("role") if isinstance(m, dict) else None for m in msgs]
    if roles != ["system", "user", "assistant"]:
        issues.append(f"unexpected roles: {roles}")
    if not all(isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"].strip() for m in msgs):
        issues.append("all message contents must be non-empty strings")
        return issues
    try:
        snap = json.loads(msgs[1]["content"])
        missing = [k for k in REQUIRED_SNAPSHOT_KEYS if k not in snap]
        if missing:
            issues.append(f"user snapshot missing keys: {missing}")
    except json.JSONDecodeError as exc:
        issues.append(f"user content is not JSON: {exc}")
    asst = msgs[2]["content"].strip()
    if asst != ESCALATE_TOKEN:
        try:
            bundle = json.loads(asst)
            if not isinstance(bundle, dict) or set(bundle.keys()) != set(REQUIRED_BUNDLE_KEYS):
                got = sorted(bundle.keys()) if isinstance(bundle, dict) else type(bundle).__name__
                issues.append(f"assistant JSON must have exact keys {list(REQUIRED_BUNDLE_KEYS)}, got {got}")
        except json.JSONDecodeError as exc:
            issues.append(f"assistant is neither {ESCALATE_TOKEN} nor valid JSON: {exc}")
    return issues


def inspect_split(name: str, rows: list[dict]) -> dict:
    issues_shown = 0
    bad = 0
    escalations = 0
    modes = Counter()
    for rec in rows:
        problems = format_issues(rec)
        if problems:
            bad += 1
            if issues_shown < 8:
                log(f"  {name} line {rec.get('_line')}: {problems}")
                issues_shown += 1
            continue
        asst = rec["messages"][2]["content"].strip()
        if asst == ESCALATE_TOKEN:
            escalations += 1
        snap = json.loads(rec["messages"][1]["content"])
        modes[snap.get("mode") or "unknown"] += 1
    n = len(rows)
    report = {
        "rows": n,
        "valid": n - bad,
        "invalid": bad,
        "escalations": escalations,
        "escalation_ratio": round(escalations / n, 4) if n else 0.0,
        "modes": dict(modes),
    }
    log(
        f"{name}: {report['valid']}/{n} valid, "
        f"escalations={escalations} ({100 * report['escalation_ratio']:.2f}%), "
        f"modes={report['modes']}"
    )
    return report


def apply_chat(tokenizer, messages, add_generation_prompt=False):
    kwargs = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def token_lengths(tokenizer, rows: list[dict]) -> list[int]:
    lengths = []
    for rec in rows:
        text = apply_chat(tokenizer, rec["messages"], add_generation_prompt=False)
        lengths.append(len(tokenizer(text, add_special_tokens=False)["input_ids"]))
    return lengths


def describe_lengths(name: str, lengths: list[int]) -> None:
    if not lengths:
        log(f"{name}: no lengths")
        return
    ordered = sorted(lengths)
    n = len(ordered)

    def pct(p: float) -> int:
        return ordered[min(n - 1, int(round((p / 100) * (n - 1))))]

    over = sum(1 for L in ordered if L > MAX_SEQ_LENGTH)
    log(
        f"{name} tokens (enable_thinking=False): "
        f"min={ordered[0]}, p50={pct(50)}, p95={pct(95)}, max={ordered[-1]}, "
        f"over_{MAX_SEQ_LENGTH}={over} ({100 * over / n:.1f}%)"
    )
    buckets = [0, 512, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 10**9]
    labels = ["<512", "512-1k", "1k-2k", "2k-3k", "3k-4k", "4k-6k", "6k-8k", "8k-12k", "12k-16k", ">16k"]
    counts = [0] * (len(buckets) - 1)
    for L in ordered:
        for i in range(len(buckets) - 1):
            if buckets[i] <= L < buckets[i + 1]:
                counts[i] += 1
                break
    log("  " + ", ".join(f"{lab}:{cnt}" for lab, cnt in zip(labels, counts) if cnt))


def assert_no_truncation(name: str, rows: list[dict], lengths: list[int], max_seq_length: int) -> None:
    """Fail loudly if any training or validation row would be truncated by `max_seq_length`."""
    over = [
        (rec.get("_line", idx), length)
        for idx, (rec, length) in enumerate(zip(rows, lengths), 1)
        if length > max_seq_length
    ]
    if over:
        preview = ", ".join(f"line {ln}={tok}tok" for ln, tok in over[:8])
        raise ValueError(
            f"{name} has {len(over)} row(s) exceeding MAX_SEQ_LENGTH={max_seq_length} "
            f"(max={max(lengths)} tokens; offending: {preview}). "
            "Raise MAX_SEQ_LENGTH or compact plans so zero rows are truncated."
        )


def latest_checkpoint(root: Path) -> str | None:
    ckpts = sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return str(ckpts[-1]) if ckpts else None


def clean_completion(text: str) -> str:
    think_re = re.compile(r"<think>.*?</think>", re.DOTALL)
    fence_re = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
    text = think_re.sub("", text)
    text = text.strip()
    text = fence_re.sub("", text).strip()
    return text


def classify_output(text: str) -> tuple[str, dict | None]:
    if text == ESCALATE_TOKEN:
        return "escalate", None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return "invalid", None
    if isinstance(obj, dict) and set(obj.keys()) == set(REQUIRED_BUNDLE_KEYS):
        return "bundle", obj
    return "json_wrong_keys", obj if isinstance(obj, dict) else None


def gold_kind(rec: dict) -> str:
    asst = rec["messages"][2]["content"].strip()
    return "escalate" if asst == ESCALATE_TOKEN else "bundle"


def main() -> None:
    log("Python:", sys.version.split()[0])
    log("Torch:", torch.__version__)
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU detected on this VM.")

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    log(f"GPU: {torch.cuda.get_device_name(0)}")
    log(f"VRAM: {vram_gb:.1f} GB")
    log(f"CUDA: {torch.version.cuda}")
    log(f"bf16 supported: {torch.cuda.is_bf16_supported()}")

    DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log("BASE_MODEL:", BASE_MODEL)
    log("MAX_SEQ_LENGTH:", MAX_SEQ_LENGTH)
    log("LoRA:", f"r={LORA_R}, alpha={LORA_ALPHA}, dropout={LORA_DROPOUT}")
    log("Train:", TRAIN_PATH)
    log("Val:  ", VAL_PATH)
    log("Checkpoints:", CHECKPOINT_DIR)
    log("Output:", OUTPUT_DIR)
    log(
        "Training:",
        f"epochs={NUM_EPOCHS}, lr={LEARNING_RATE}, "
        f"batch={PER_DEVICE_BATCH_SIZE}, grad_accum={GRAD_ACCUM_STEPS}, "
        f"effective_batch={PER_DEVICE_BATCH_SIZE * GRAD_ACCUM_STEPS}",
    )

    train_path = resolve_jsonl_path(TRAIN_PATH)
    val_path = resolve_jsonl_path(VAL_PATH)
    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError(f"Missing train.jsonl[.txt|.gz] or val.jsonl[.txt|.gz] under {DATASET_DIR}")

    log("Dataset files found.")
    log(f"  train: {train_path.name} ({train_path.stat().st_size / (1024 ** 2):.2f} MiB)")
    log(f"  val:   {val_path.name} ({val_path.stat().st_size / (1024 ** 2):.2f} MiB)")

    # ----- Load and inspect the dataset -----
    train_rows = read_jsonl(train_path)
    val_rows = read_jsonl(val_path)
    log(f"Loaded {len(train_rows)} train + {len(val_rows)} val rows\n")
    log("Format check:")
    train_report = inspect_split("train", train_rows)
    val_report = inspect_split("val", val_rows)
    if train_report["invalid"] or val_report["invalid"]:
        raise ValueError("Dataset format check failed. Fix train.jsonl / val.jsonl before training.")

    log("\nLoading tokenizer for length stats:", BASE_MODEL)
    tokenizer_preview = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    log("\nToken length distribution:")
    train_lengths = token_lengths(tokenizer_preview, train_rows)
    val_lengths = token_lengths(tokenizer_preview, val_rows)
    describe_lengths("train", train_lengths)
    describe_lengths("val", val_lengths)
    assert_no_truncation("train", train_rows, train_lengths, MAX_SEQ_LENGTH)
    assert_no_truncation("val", val_rows, val_lengths, MAX_SEQ_LENGTH)

    log("\nExample user snapshot (train[0], truncated):")
    log(train_rows[0]["messages"][1]["content"][:800])
    log("\nExample assistant target (train[0], truncated):")
    log(train_rows[0]["messages"][2]["content"][:800])

    # ----- Load the base model in 4-bit QLoRA -----
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        use_rslora=False,
        loftq_config=None,
    )

    try:
        from unsloth.chat_templates import get_chat_template

        tokenizer = get_chat_template(tokenizer, chat_template="qwen-3")
    except Exception as exc:
        log(f"get_chat_template('qwen-3') skipped ({exc}); using the tokenizer's native Qwen3 template.")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"Loaded {BASE_MODEL} in 4-bit QLoRA")
    log(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    log(f"VRAM after load: {torch.cuda.max_memory_reserved() / 1024**3:.2f} GB reserved")

    # ----- Qwen3 chat template + SFTTrainer (assistant-only loss) -----
    def render_chat(messages, add_generation_prompt=False):
        return apply_chat(tokenizer, messages, add_generation_prompt=add_generation_prompt)

    def to_sft_dataset(split_name: str, rows: list[dict]) -> Dataset:
        texts = [render_chat(rec["messages"], add_generation_prompt=False) for rec in rows]
        lengths = [len(tokenizer(text, add_special_tokens=False)["input_ids"]) for text in texts]
        assert_no_truncation(split_name, rows, lengths, MAX_SEQ_LENGTH)
        return Dataset.from_dict({"text": texts, "messages": [rec["messages"] for rec in rows]})

    train_dataset = to_sft_dataset("train", train_rows)
    val_dataset = to_sft_dataset("val", val_rows)
    log("Rendered", len(train_dataset), "train and", len(val_dataset), "val examples")
    log("--- chat template preview (first 800 chars) ---")
    log(train_dataset[0]["text"][:800])
    log("--- end of preview ---")

    batches_per_epoch = math.ceil(len(train_dataset) / PER_DEVICE_BATCH_SIZE)
    update_steps_per_epoch = batches_per_epoch / GRAD_ACCUM_STEPS
    planned_steps = int(MAX_STEPS) if MAX_STEPS else math.ceil(update_steps_per_epoch * NUM_EPOCHS)
    scaled_interval = max(10, min(EVAL_EVERY_STEPS, max(1, int(update_steps_per_epoch // 2))))

    sft_arg_kwargs = dict(
        output_dir=str(CHECKPOINT_DIR),
        dataset_text_field="text",
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        per_device_eval_batch_size=max(1, PER_DEVICE_BATCH_SIZE),
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        warmup_ratio=WARMUP_RATIO,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        logging_steps=10,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=scaled_interval,
        save_strategy="steps",
        save_steps=scaled_interval,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=SEED,
        report_to="none",
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
    )
    if MAX_STEPS:
        sft_arg_kwargs["max_steps"] = int(MAX_STEPS)
        sft_arg_kwargs["num_train_epochs"] = 1

    sft_config_params = inspect.signature(SFTConfig.__init__).parameters
    if "max_seq_length" in sft_config_params:
        sft_arg_kwargs["max_seq_length"] = MAX_SEQ_LENGTH
    if "max_length" in sft_config_params:
        sft_arg_kwargs["max_length"] = MAX_SEQ_LENGTH
    if "packing" in sft_config_params:
        sft_arg_kwargs["packing"] = False

    # TRL 1.15 SFTConfig dropped warmup_ratio; convert to warmup_steps.
    if "warmup_ratio" not in sft_config_params and "warmup_steps" in sft_config_params:
        warmup_steps = int(WARMUP_RATIO * planned_steps)
        sft_arg_kwargs.pop("warmup_ratio", None)
        sft_arg_kwargs["warmup_steps"] = warmup_steps
        log(
            f"SFTConfig has no warmup_ratio; using warmup_steps={warmup_steps} "
            f"(ratio {WARMUP_RATIO} of planned {planned_steps} steps)"
        )

    unknown = [k for k in sft_arg_kwargs if k not in sft_config_params]
    if unknown:
        log("Dropping unsupported SFTConfig kwargs:", unknown)
        for k in unknown:
            sft_arg_kwargs.pop(k)

    sft_args = SFTConfig(**sft_arg_kwargs)

    trainer_kwargs = dict(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=sft_args,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
    )
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_params and "dataset_text_field" not in sft_arg_kwargs:
        trainer_kwargs["dataset_text_field"] = "text"

    trainer = SFTTrainer(**trainer_kwargs)

    trainer = train_on_responses_only(
        trainer,
        instruction_part=QWEN_INSTRUCTION_PART,
        response_part=QWEN_RESPONSE_PART,
    )

    sample_labels = trainer.train_dataset[0]["labels"]
    n_masked = sum(1 for x in sample_labels if x == -100)
    n_trained = sum(1 for x in sample_labels if x != -100)
    log(
        f"Response-only mask on train[0]: {n_masked} prompt tokens masked, "
        f"{n_trained} assistant tokens trained, end marker {QWEN_RESPONSE_END!r} is in the template: "
        f"{QWEN_RESPONSE_END in train_dataset[0]['text']}"
    )
    if n_trained == 0:
        raise RuntimeError(
            "train_on_responses_only masked the entire sequence. "
            "Check that the rendered text contains <|im_start|>assistant\\n and <|im_end|>."
        )

    # ----- Train -----
    resume_path = latest_checkpoint(CHECKPOINT_DIR) if RESUME_FROM_CHECKPOINT else None
    if resume_path:
        log("Resuming from", resume_path)
    else:
        log("Starting a fresh training run. Checkpoints →", CHECKPOINT_DIR)

    trainer_stats = trainer.train(resume_from_checkpoint=resume_path)

    adapter_dir = OUTPUT_DIR / "lora_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    log("Saved LoRA adapter to", adapter_dir)
    log(trainer_stats)

    # ----- Evaluate on val.jsonl -----
    FastLanguageModel.for_inference(model)

    def generate_one(messages: list[dict]) -> tuple[str, float]:
        prompt = render_chat(messages[:2], add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        latency = time.perf_counter() - t0
        new_tokens = out[0, inputs["input_ids"].shape[-1]:]
        text = clean_completion(tokenizer.decode(new_tokens, skip_special_tokens=True))
        return text, latency

    eval_rows = val_rows if EVAL_MAX_SAMPLES is None else val_rows[:EVAL_MAX_SAMPLES]
    log(f"Evaluating {len(eval_rows)} / {len(val_rows)} val rows...\n")

    rows_out = []
    for i, rec in enumerate(eval_rows, 1):
        pred_text, latency = generate_one(rec["messages"])
        kind, bundle = classify_output(pred_text)
        gold = gold_kind(rec)
        rows_out.append(
            {
                "i": i,
                "gold": gold,
                "pred_kind": kind,
                "latency_s": latency,
                "pred_preview": pred_text[:240],
            }
        )
        if i == 1 or i % 25 == 0 or i == len(eval_rows):
            log(f"  [{i}/{len(eval_rows)}] gold={gold} pred={kind} latency={latency:.2f}s")

    n = len(rows_out)
    gold_esc = [r for r in rows_out if r["gold"] == "escalate"]
    gold_bundle = [r for r in rows_out if r["gold"] == "bundle"]
    esc_correct = sum(1 for r in gold_esc if r["pred_kind"] == "escalate")
    parsed = sum(1 for r in gold_bundle if r["pred_kind"] in {"bundle", "json_wrong_keys"})
    exact_keys = sum(1 for r in gold_bundle if r["pred_kind"] == "bundle")
    valid_overall = sum(
        1
        for r in rows_out
        if (r["gold"] == "escalate" and r["pred_kind"] == "escalate")
        or (r["gold"] == "bundle" and r["pred_kind"] == "bundle")
    )
    avg_latency = sum(r["latency_s"] for r in rows_out) / n if n else 0.0

    metrics = {
        "n": n,
        "gold_escalate": len(gold_esc),
        "gold_bundle": len(gold_bundle),
        "escalate_accuracy": round(esc_correct / len(gold_esc), 4) if gold_esc else None,
        "json_parse_rate": round(parsed / len(gold_bundle), 4) if gold_bundle else None,
        "required_keys_rate": round(exact_keys / len(gold_bundle), 4) if gold_bundle else None,
        "overall_valid_rate": round(valid_overall / n, 4) if n else None,
        "avg_latency_s": round(avg_latency, 3),
    }
    log("\nValidation metrics:")
    log(json.dumps(metrics, indent=2))

    metrics_path = OUTPUT_DIR / "val_eval_metrics.json"
    metrics_path.write_text(json.dumps({"metrics": metrics, "rows": rows_out}, indent=2), encoding="utf-8")
    log("Wrote", metrics_path)

    log("\nFirst 5 predictions:")
    for r in rows_out[:5]:
        log(f"- gold={r['gold']} pred={r['pred_kind']} ({r['latency_s']:.2f}s): {r['pred_preview']!r}")

    # ----- Optional merged / GGUF export (disabled by default; use gym/export_model1_gguf.py locally) -----
    quant_methods = []
    if EXPORT_Q4_K_M:
        quant_methods.append("q4_k_m")
    if EXPORT_Q6_K:
        quant_methods.append("q6_k")

    if EXPORT_MERGED_16BIT or quant_methods:
        merged_dir = OUTPUT_DIR / "merged_16bit"
        gguf_dir = OUTPUT_DIR / "gguf"
        merged_dir.mkdir(parents=True, exist_ok=True)
        gguf_dir.mkdir(parents=True, exist_ok=True)

        gc.collect()
        torch.cuda.empty_cache()

        if EXPORT_MERGED_16BIT:
            log("Merging LoRA into 16-bit weights →", merged_dir)
            model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
            log("Merged 16-bit model saved.")

        for method in quant_methods:
            dest = gguf_dir / method
            dest.mkdir(parents=True, exist_ok=True)
            log(f"\nExporting {method} GGUF → {dest}")
            model.save_pretrained_gguf(str(dest), tokenizer, quantization_method=method)
            log(f"Finished {method}.")
    else:
        log("\nSkipping Colab 16-bit/GGUF export. Download output/lora_adapter/ and run gym/export_model1_gguf.py locally for Q8_0.")

    log("\nFiles under", OUTPUT_DIR, ":")
    for path in sorted(OUTPUT_DIR.rglob("*")):
        if path.is_file():
            size_mb = path.stat().st_size / (1024 ** 2)
            log(f"  {path.relative_to(OUTPUT_DIR)}  ({size_mb:.1f} MB)")

    log("\nExport finished.")
    log("Outputs are under /content/model1/output/ (lora_adapter/, and optional merged_16bit/ or gguf/).")
    log("Use gym/export_model1_gguf.py locally to merge lora_adapter/ into 4-bit Qwen3-4B and build Q8_0 GGUF for Ollama.")


if __name__ == "__main__":
    main()
