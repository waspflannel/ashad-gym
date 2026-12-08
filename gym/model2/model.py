"""Model 2 architecture: clean Qwen3.5-0.8B backbone + listwise candidate scoring head.

Non-generative decision model: runs one forward pass over `[STATE] + [CANDIDATES]`,
mean-pools each candidate's token span, scores every candidate with an MLP head,
applies validation-fitted temperature scaling, and computes chance-normalized confidence
and winner margin for escalation.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import CandidateAction
from .state import render_turn_prompt

DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_MAX_LENGTH = 2048
DEFAULT_CONFIDENCE_THRESHOLD = 0.35
DEFAULT_MIN_MARGIN = 0.10


def _resolve_hidden_size(config: Any) -> int:
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
        return int(text_cfg.hidden_size)
    if hasattr(config, "hidden_size"):
        return int(config.hidden_size)
    raise ValueError(f"Could not determine hidden_size from config {type(config).__name__}")


def _extract_text_backbone(model: nn.Module) -> nn.Module:
    """Return the text-only transformer backbone from a possibly multimodal HF AutoModel."""
    if hasattr(model, "language_model") and isinstance(model.language_model, nn.Module):
        return model.language_model
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "language_model") and isinstance(inner.language_model, nn.Module):
        return inner.language_model
    return model


class CandidateScoringHead(nn.Module):
    """Lightweight MLP head mapping pooled candidate hidden states to scalar decision logits."""

    def __init__(self, hidden_size: int, head_hidden_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, head_hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(head_hidden_dim, 1)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        x = self.norm(pooled)
        x = self.drop(self.act(self.fc1(x)))
        return self.fc2(x).squeeze(-1)


class DecisionScorerModel(nn.Module):
    """Single-pass listwise candidate scorer over a clean Qwen3.5-0.8B (or tiny smoke) backbone."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        *,
        head_hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.hidden_size = hidden_size
        self.head_hidden_dim = head_hidden_dim
        self.dropout = dropout
        self.head = CandidateScoringHead(hidden_size, head_hidden_dim=head_hidden_dim, dropout=dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_spans: list[list[tuple[int, int]]],
    ) -> list[torch.Tensor]:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state.to(dtype=torch.float32)  # [B, L, H]
        seq_len = hidden.shape[1]

        batch_logits: list[torch.Tensor] = []
        for batch_idx, spans in enumerate(candidate_spans):
            pooled_vecs: list[torch.Tensor] = []
            for tok_start, tok_end in spans:
                s = max(0, min(tok_start, seq_len - 1))
                e = max(s + 1, min(tok_end, seq_len))
                pooled_vecs.append(hidden[batch_idx, s:e, :].mean(dim=0))
            stacked = torch.stack(pooled_vecs, dim=0)  # [C, H]
            batch_logits.append(self.head(stacked))  # [C]
        return batch_logits


def compute_decision_loss(
    batch_logits: list[torch.Tensor],
    labels: list[int],
    negatives: list[list[int]],
    *,
    neg_weight: float = 0.5,
    neg_margin: float = 1.0,
) -> torch.Tensor:
    """Listwise cross-entropy loss plus margin penalty pushing known failed/no_effect negatives down."""
    losses: list[torch.Tensor] = []
    for logits, label_idx, neg_idxs in zip(batch_logits, labels, negatives):
        target = torch.tensor([label_idx], dtype=torch.long, device=logits.device)
        ce = F.cross_entropy(logits.unsqueeze(0), target)
        if neg_idxs and neg_weight > 0.0:
            neg_tensor = torch.tensor(neg_idxs, dtype=torch.long, device=logits.device)
            pos_logit = logits[label_idx]
            neg_logits = logits.index_select(0, neg_tensor)
            neg_loss = F.softplus(neg_logits - pos_logit + neg_margin).mean()
            losses.append(ce + neg_weight * neg_loss)
        else:
            losses.append(ce)
    return torch.stack(losses).mean()


@dataclass
class EncodedTurn:
    input_ids: list[int]
    attention_mask: list[int]
    candidate_spans: list[tuple[int, int]]


def encode_turn(
    tokenizer: Any,
    state_text: str,
    candidates: list[CandidateAction],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> EncodedTurn:
    """Tokenize one decision turn and align exact `[tok_start, tok_end)` spans per candidate."""
    prompt, char_spans = render_turn_prompt(state_text, candidates)
    enc = tokenizer(
        prompt,
        add_special_tokens=True,
        truncation=False,
        return_offsets_mapping=True,
    )
    if len(enc["input_ids"]) > max_length:
        cand_block = prompt[char_spans[0][0] :] if char_spans else ""
        cand_tokens = len(tokenizer("[STATE]\n\n[CANDIDATES]\n" + cand_block, add_special_tokens=True)["input_ids"])
        budget_state_tokens = max(0, max_length - cand_tokens - 8)
        if budget_state_tokens > 0:
            state_ids = tokenizer(state_text, add_special_tokens=False)["input_ids"][:budget_state_tokens]
            trimmed_state = tokenizer.decode(state_ids, skip_special_tokens=True)
        else:
            trimmed_state = ""
        prompt, char_spans = render_turn_prompt(trimmed_state, candidates)
        enc = tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )

    input_ids: list[int] = list(enc["input_ids"])
    attention_mask: list[int] = list(enc["attention_mask"])
    offsets: list[tuple[int, int]] = [tuple(pair) for pair in enc["offset_mapping"]]
    seq_len = len(input_ids)

    tok_spans: list[tuple[int, int]] = []
    for c_start, c_end in char_spans:
        matched = [
            idx
            for idx, (o_start, o_end) in enumerate(offsets)
            if o_end > o_start and o_end > c_start and o_start < c_end
        ]
        if matched:
            tok_spans.append((matched[0], matched[-1] + 1))
        else:
            tok_spans.append((max(0, seq_len - 1), seq_len))
    return EncodedTurn(input_ids=input_ids, attention_mask=attention_mask, candidate_spans=tok_spans)


def collate_encoded_turns(
    turns: list[EncodedTurn],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, list[list[tuple[int, int]]]]:
    """Right-pad a batch of EncodedTurn items into tensors."""
    max_len = max(len(t.input_ids) for t in turns)
    batch_ids: list[list[int]] = []
    batch_mask: list[list[int]] = []
    batch_spans: list[list[tuple[int, int]]] = []
    for t in turns:
        pad = max_len - len(t.input_ids)
        batch_ids.append(t.input_ids + [pad_token_id] * pad)
        batch_mask.append(t.attention_mask + [0] * pad)
        batch_spans.append(t.candidate_spans)
    return (
        torch.tensor(batch_ids, dtype=torch.long),
        torch.tensor(batch_mask, dtype=torch.long),
        batch_spans,
    )


def score_to_prediction(
    logits: torch.Tensor,
    candidates: list[CandidateAction],
    *,
    temperature: float = 1.0,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> dict[str, Any]:
    """Convert raw candidate logits into calibrated probabilities, confidence, and escalation signal."""
    if not candidates or logits.numel() != len(candidates):
        raise ValueError(f"Expected non-empty matching logits and candidates, got {logits.numel()} vs {len(candidates)}")
    temp = max(1e-3, float(temperature))
    probs_t = torch.softmax(logits.detach().to(dtype=torch.float32) / temp, dim=0)
    probs = [float(p) for p in probs_t.tolist()]
    n = len(probs)
    ranked = sorted(range(n), key=lambda i: probs[i], reverse=True)
    top_idx = ranked[0]
    top_prob = probs[top_idx]
    second_prob = probs[ranked[1]] if n > 1 else 0.0
    margin = top_prob - second_prob
    confidence = max(0.0, (top_prob - (1.0 / n)) / (1.0 - (1.0 / n))) if n > 1 else top_prob

    entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    norm_entropy = entropy / math.log(n) if n > 1 else 0.0

    escalation_reason = ""
    if confidence < confidence_threshold:
        escalation_reason = "low_confidence"
    elif margin < min_margin:
        escalation_reason = "no_clear_winner"

    return {
        "chosen_index": top_idx,
        "chosen_key": candidates[top_idx].key,
        "chosen_verb": candidates[top_idx].verb,
        "probabilities": probs,
        "top_prob": round(top_prob, 6),
        "margin": round(margin, 6),
        "confidence": round(confidence, 6),
        "norm_entropy": round(norm_entropy, 6),
        "escalate": bool(escalation_reason),
        "escalation_reason": escalation_reason,
    }


def fit_temperature(val_logits: list[torch.Tensor], val_labels: list[int]) -> float:
    """Fit post-hoc scalar temperature `T > 0` minimizing validation negative log-likelihood."""
    if not val_logits:
        return 1.0
    best_t = 1.0
    best_nll = float("inf")
    # Coarse-to-fine deterministic log-space grid search (stable on any val size without divergence)
    for t in (math.exp(-1.5 + 0.1 * i) for i in range(46)):
        nll = 0.0
        for logits, label in zip(val_logits, val_labels):
            log_p = F.log_softmax(logits.detach().float() / t, dim=0)
            nll -= float(log_p[label].item())
        nll /= len(val_logits)
        if nll < best_nll:
            best_nll = nll
            best_t = t
    # Local refinement around best_t
    step = best_t * 0.05
    for k in range(-10, 11):
        t = max(0.05, best_t + k * step * 0.2)
        nll = 0.0
        for logits, label in zip(val_logits, val_labels):
            log_p = F.log_softmax(logits.detach().float() / t, dim=0)
            nll -= float(log_p[label].item())
        nll /= len(val_logits)
        if nll < best_nll:
            best_nll = nll
            best_t = t
    return round(best_t, 4)


def select_escalation_threshold(
    val_logits: list[torch.Tensor],
    val_labels: list[int],
    *,
    temperature: float,
    target_precision: float = 0.90,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> dict[str, Any]:
    """Choose the lowest confidence threshold on val that achieves `target_precision` (else best F1/coverage)."""
    scored: list[tuple[float, float, bool]] = []
    for logits, label in zip(val_logits, val_labels):
        probs = torch.softmax(logits.detach().float() / max(1e-3, temperature), dim=0)
        n = probs.numel()
        top_vals, top_idxs = torch.topk(probs, k=min(2, n))
        top_idx = int(top_idxs[0].item())
        p1 = float(top_vals[0].item())
        p2 = float(top_vals[1].item()) if n > 1 else 0.0
        conf = max(0.0, (p1 - 1.0 / n) / (1.0 - 1.0 / n)) if n > 1 else p1
        scored.append((conf, p1 - p2, top_idx == label))

    thresholds = [round(0.05 * i, 2) for i in range(0, 20)]
    curve: list[dict[str, Any]] = []

    for tau in thresholds:
        accepted = [ok for conf, margin, ok in scored if conf >= tau and margin >= min_margin]
        n_tot = len(scored)
        n_acc = len(accepted)
        cov = (n_acc / n_tot) if n_tot else 0.0
        esc = 1.0 - cov
        acc = (sum(accepted) / n_acc) if n_acc else None
        curve.append({
            "threshold": tau,
            "min_margin": min_margin,
            "coverage": round(cov, 4),
            "escalation_rate": round(esc, 4),
            "accepted_count": n_acc,
            "selective_accuracy": round(acc, 4) if acc is not None else None,
        })

    # Maximize coverage among thresholds hitting target_precision; break ties toward higher confidence threshold.
    meeting = [
        pt for pt in curve
        if pt["selective_accuracy"] is not None and pt["selective_accuracy"] >= target_precision and pt["coverage"] >= 0.10
    ]
    if meeting:
        chosen = max(meeting, key=lambda pt: (pt["coverage"], pt["threshold"]))
    else:
        # Pick threshold maximizing selective_accuracy * sqrt(coverage) when target_precision isn't met
        viable = [pt for pt in curve if pt["selective_accuracy"] is not None and pt["coverage"] > 0]
        if viable:
            chosen = max(viable, key=lambda pt: (pt["selective_accuracy"] * math.sqrt(pt["coverage"]), pt["threshold"]))
        else:
            chosen = {"threshold": DEFAULT_CONFIDENCE_THRESHOLD, "min_margin": min_margin, "coverage": 0.0, "escalation_rate": 1.0, "selective_accuracy": None}

    return {
        "temperature": temperature,
        "confidence_threshold": chosen["threshold"],
        "min_margin": min_margin,
        "target_precision": target_precision,
        "val_selective_accuracy": chosen["selective_accuracy"],
        "val_escalation_rate": chosen["escalation_rate"],
        "val_coverage": chosen["coverage"],
        "curve": curve,
    }


def create_scorer_and_tokenizer(
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    use_lora: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    head_hidden_dim: int = 256,
    dropout: float = 0.1,
    tiny_smoke: bool = False,
    device: str = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[DecisionScorerModel, Any, dict[str, Any]]:
    """Build a fresh DecisionScorerModel + tokenizer from clean Qwen3.5-0.8B or a tiny smoke config."""
    from transformers import AutoModel, AutoTokenizer, Qwen2Config, Qwen2Model

    if tiny_smoke:
        # Tiny randomly-initialized Qwen2-architecture backbone for fast offline CPU smoke verification.
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tiny_cfg = Qwen2Config(
            vocab_size=len(tokenizer),
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=2048,
        )
        backbone = Qwen2Model(tiny_cfg)
        hidden_size = tiny_cfg.hidden_size
        head_hidden_dim = min(head_hidden_dim, 128)
        scorer = DecisionScorerModel(backbone, hidden_size, head_hidden_dim=head_hidden_dim, dropout=dropout)
        scorer.to(device)
        meta = {
            "base_model": base_model,
            "tiny_smoke": True,
            "tiny_config": tiny_cfg.to_dict(),
            "hidden_size": hidden_size,
            "head_hidden_dim": head_hidden_dim,
            "dropout": dropout,
            "use_lora": False,
        }
        return scorer, tokenizer, meta

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if dtype is not None:
        load_kwargs["dtype"] = dtype
    raw_model = AutoModel.from_pretrained(base_model, **load_kwargs)
    backbone = _extract_text_backbone(raw_model)
    hidden_size = _resolve_hidden_size(raw_model.config)

    if use_lora:
        from peft import LoraConfig, get_peft_model

        # Target standard attention and MLP projections across both Gated DeltaNet and full-attention layers.
        candidate_targets = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "in_proj_qkv", "in_proj_z", "out_proj",
        ]
        present_leaf_names = {name.rsplit(".", 1)[-1] for name, mod in backbone.named_modules() if isinstance(mod, nn.Linear)}
        target_modules = [m for m in candidate_targets if m in present_leaf_names]
        if not target_modules:
            raise RuntimeError(f"No LoRA linear target modules found in {base_model}")
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=target_modules,
        )
        backbone = get_peft_model(backbone, lora_cfg)

    scorer = DecisionScorerModel(backbone, hidden_size, head_hidden_dim=head_hidden_dim, dropout=dropout)
    scorer.to(device)
    meta = {
        "base_model": base_model,
        "tiny_smoke": False,
        "hidden_size": hidden_size,
        "head_hidden_dim": head_hidden_dim,
        "dropout": dropout,
        "use_lora": use_lora,
        "lora_r": lora_r if use_lora else None,
        "lora_alpha": lora_alpha if use_lora else None,
    }
    return scorer, tokenizer, meta


def save_scorer_checkpoint(
    output_dir: Path,
    scorer: DecisionScorerModel,
    tokenizer: Any,
    meta: dict[str, Any],
    calibration: dict[str, Any],
) -> None:
    """Persist backbone/LoRA adapter, scoring head, tokenizer, config, and calibration."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if meta.get("use_lora"):
        scorer.backbone.save_pretrained(str(output_dir / "adapter"))
    else:
        scorer.backbone.save_pretrained(str(output_dir / "backbone"))
    tokenizer.save_pretrained(str(output_dir / "tokenizer"))
    torch.save(scorer.head.state_dict(), output_dir / "scoring_head.pt")
    (output_dir / "scorer_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (output_dir / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")


def load_scorer_checkpoint(
    checkpoint_dir: Path,
    *,
    device: str = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[DecisionScorerModel, Any, dict[str, Any], dict[str, Any]]:
    """Reload a saved Model 2 checkpoint for evaluation or runtime inference."""
    from transformers import AutoModel, AutoTokenizer, Qwen2Model

    meta = json.loads((checkpoint_dir / "scorer_config.json").read_text(encoding="utf-8"))
    calibration = json.loads((checkpoint_dir / "calibration.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir / "tokenizer"), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if meta.get("tiny_smoke"):
        backbone = Qwen2Model.from_pretrained(str(checkpoint_dir / "backbone"))
    elif meta.get("use_lora"):
        from peft import PeftModel

        load_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if dtype is not None:
            load_kwargs["dtype"] = dtype
        raw_model = AutoModel.from_pretrained(meta["base_model"], **load_kwargs)
        base_backbone = _extract_text_backbone(raw_model)
        backbone = PeftModel.from_pretrained(base_backbone, str(checkpoint_dir / "adapter"))
    else:
        load_kwargs = {"trust_remote_code": True}
        if dtype is not None:
            load_kwargs["dtype"] = dtype
        backbone = AutoModel.from_pretrained(str(checkpoint_dir / "backbone"), **load_kwargs)

    scorer = DecisionScorerModel(
        backbone,
        int(meta["hidden_size"]),
        head_hidden_dim=int(meta["head_hidden_dim"]),
        dropout=float(meta["dropout"]),
    )
    head_state = torch.load(checkpoint_dir / "scoring_head.pt", map_location="cpu", weights_only=True)
    scorer.head.load_state_dict(head_state)
    scorer.to(device)
    scorer.eval()
    return scorer, tokenizer, meta, calibration
