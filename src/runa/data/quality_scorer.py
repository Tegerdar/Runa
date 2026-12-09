"""FineWeb-Edu-style distilled quality scoring (judge -> distill -> bf16 score)."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from runa.data.stage_sources import iter_records

LV_QUALITY_RUBRIC_PROMPT = """\
You are grading a Latvian text document for training a high-capability language model.
Score from 0 to 5:
0 = spam, SEO garbage, broken encoding, ASCII-stripped Latvian, or incoherent machine translation.
1 = minimal educational value, clickbait, or heavy boilerplate/ads.
2 = ordinary web prose or news with acceptable Latvian grammar.
3 = clear informative, technical, or cultural writing with natural Latvian diacritics and cases.
4 = textbook-grade, structured, or deeply informative Latvian prose suitable for education.
5 = exemplary academic, STEM, literary, or instructional Latvian text with rich reasoning.

Reply with ONLY a single integer from 0 to 5 on the first line: `Score: <0-5>`.

Document:
{text}
"""

_SCORE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:score|rating|vērtējums)\s*:\s*(-?\d+)(?:\s*/\s*5)?", re.IGNORECASE),
    re.compile(r"^\s*(-?\d+)\s*(?:/\s*5)?\s*$"),
    re.compile(r"\b(-?\d+)\s*/\s*5\b"),
)


def parse_rubric_score(response: str) -> int | None:
    """Extract an integer quality score in [0, 5] from an LLM judge response."""
    cleaned = response.strip()
    if not cleaned:
        return None
    for pattern in _SCORE_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            val = int(match.group(1))
            if 0 <= val <= 5:
                return val
            return None
    return None


def _rank_average_ties(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=np.float64)
    sorted_vals = values[order]
    n = values.shape[0]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return 0.0
    a_c = a - np.mean(a)
    b_c = b - np.mean(b)
    denom = float(np.sqrt(np.sum(a_c * a_c) * np.sum(b_c * b_c)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(a_c * b_c) / denom)


def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> float:
    t = y_true >= threshold
    p = y_pred >= threshold
    tp = int(np.sum(t & p))
    fp = int(np.sum((~t) & p))
    fn = int(np.sum(t & (~p)))
    denom = 2 * tp + fp + fn
    return (2.0 * tp / float(denom)) if denom > 0 else 0.0


def compute_scorer_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    mid_threshold: float = 2.5,
    hq_threshold: float = 4.0,
) -> dict[str, float]:
    """Compute regression and bucket-threshold calibration metrics for quality distillation."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty sequences of matching length.")

    diff = yp - yt
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    pearson_r = _safe_pearson(yt, yp)
    spearman_rho = _safe_pearson(_rank_average_ties(yt), _rank_average_ties(yp))
    return {
        "mse": round(mse, 6),
        "mae": round(mae, 6),
        "pearson_r": round(pearson_r, 6),
        "spearman_rho": round(spearman_rho, 6),
        "f1_mid": round(_binary_f1(yt, yp, mid_threshold), 6),
        "f1_hq": round(_binary_f1(yt, yp, hq_threshold), 6),
    }


def _call_vllm_chat(
    endpoint: str,
    model: str,
    prompt: str,
    api_key: str = "EMPTY",
    max_tokens: int = 256,
    temperature: float = 0.0,
) -> str:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = data["choices"][0]["message"].get("content")
    return raw if isinstance(raw, str) else ""


def _cmd_judge(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_count = 0
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as handle:
            done_count = sum(1 for line in handle if line.strip())

    docs: list[str] = []
    for idx, record in enumerate(iter_records(in_path)):
        if idx < done_count:
            continue
        text = record.get(args.text_field)
        if isinstance(text, str):
            docs.append(text[: args.max_chars])
        if args.limit and (done_count + len(docs)) >= args.limit:
            break

    def _grade(doc_text: str) -> tuple[str, int | None]:
        prompt = LV_QUALITY_RUBRIC_PROMPT.format(text=doc_text)
        reply = _call_vllm_chat(args.endpoint, args.model, prompt, api_key=args.api_key)
        return doc_text, parse_rubric_score(reply)

    written = 0
    unparsed = 0
    hist: Counter[int] = Counter()
    t0 = time.perf_counter()
    with (
        out_path.open("a", encoding="utf-8") as out_f,
        ThreadPoolExecutor(max_workers=args.concurrency) as pool,
    ):
        for doc_text, score in pool.map(_grade, docs):
            if score is None:
                unparsed += 1
                continue
            hist[score] += 1
            out_f.write(
                json.dumps({"text": doc_text, "score": score}, ensure_ascii=False) + "\n"
            )
            written += 1

    elapsed = time.perf_counter() - t0
    dps = written / elapsed if elapsed > 0 else 0.0
    ordered_hist = {k: hist.get(k, 0) for k in range(6)}
    print(
        f"Judged +{written} docs (unparsed={unparsed}, total checkpoint={done_count + written}, "
        f"{dps:.1f} docs/s) | hist={ordered_hist} -> {out_path}"
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    rows = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    random.Random(args.seed).shuffle(rows)
    split_idx = max(1, int(len(rows) * 0.95))
    train_rows, val_rows = rows[:split_idx], rows[split_idx:]

    tok = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.backbone,
        num_labels=1,
        problem_type="regression",
    )

    class _ScoreDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = self.items[idx]
            enc = tok(item["text"], truncation=True, max_length=args.max_length, padding="max_length")
            enc["labels"] = float(item["score"])
            return {k: torch.tensor(v) for k, v in enc.items()}

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        weight_decay=0.01,
        seed=args.seed,
        bf16=torch.cuda.is_available(),
        eval_strategy="epoch" if val_rows else "no",
        save_strategy="epoch",
        logging_steps=50,
    )
    val_ds = _ScoreDataset(val_rows) if val_rows else None
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=_ScoreDataset(train_rows),
        eval_dataset=val_ds,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)
    if val_ds is not None:
        pred_out = trainer.predict(val_ds)
        preds = np.asarray(pred_out.predictions).reshape(-1).tolist()
        targets = [float(r["score"]) for r in val_rows]
        metrics = compute_scorer_metrics(targets, preds)
        (Path(args.output_dir) / "val_metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Validation calibration metrics: {metrics}")
    print(f"Saved distilled quality scorer to {args.output_dir}")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    if device == "cuda":
        model = model.to(torch.bfloat16)
    model.eval()

    mid_path = Path(args.out_mid)
    hq_path = Path(args.out_hq)
    mid_path.parent.mkdir(parents=True, exist_ok=True)
    hq_path.parent.mkdir(parents=True, exist_ok=True)

    counts = {"dropped": 0, "mid": 0, "hq": 0}
    batch: list[dict[str, Any]] = []

    def _flush_batch(mid_f: Any, hq_f: Any) -> None:
        if not batch:
            return
        texts = [str(r[args.text_field]) for r in batch]
        enc = tok(
            texts,
            truncation=True,
            max_length=args.max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            scores = model(**enc).logits.squeeze(-1).float().cpu().tolist()
        if isinstance(scores, float):
            scores = [scores]
        for rec, score in zip(batch, scores, strict=True):
            rec_out = dict(rec)
            rec_out["quality_score"] = round(float(score), 4)
            if score >= args.hq_threshold:
                hq_f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                counts["hq"] += 1
            elif score >= args.mid_threshold:
                mid_f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                counts["mid"] += 1
            else:
                counts["dropped"] += 1
        batch.clear()

    t0 = time.perf_counter()
    with (
        mid_path.open("w", encoding="utf-8") as mid_f,
        hq_path.open("w", encoding="utf-8") as hq_f,
    ):
        for rec in iter_records(args.input):
            if isinstance(rec.get(args.text_field), str):
                batch.append(rec)
            if len(batch) >= args.batch_size:
                _flush_batch(mid_f, hq_f)
        _flush_batch(mid_f, hq_f)

    elapsed = time.perf_counter() - t0
    total = counts["dropped"] + counts["mid"] + counts["hq"]
    dps = total / elapsed if elapsed > 0 else 0.0
    print(f"Scored corpus -> {counts} ({total} docs in {elapsed:.1f}s, {dps:.1f} docs/s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Distilled Latvian quality scoring pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_judge = sub.add_parser("judge", help="Score sample docs with a vLLM LLM-as-Judge.")
    p_judge.add_argument("--input", required=True)
    p_judge.add_argument("--output", required=True)
    p_judge.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    p_judge.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    p_judge.add_argument("--api-key", default="EMPTY")
    p_judge.add_argument("--text-field", default="text")
    p_judge.add_argument("--max-chars", type=int, default=4000)
    p_judge.add_argument("--limit", type=int, default=80000)
    p_judge.add_argument("--concurrency", type=int, default=32)

    p_train = sub.add_parser("train", help="Fine-tune regression scorer on judged docs.")
    p_train.add_argument("--input", required=True)
    p_train.add_argument("--output-dir", required=True)
    p_train.add_argument("--backbone", default="xlm-roberta-base")
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--lr", type=float, default=2e-5)
    p_train.add_argument("--max-length", type=int, default=512)
    p_train.add_argument("--seed", type=int, default=42)

    p_score = sub.add_parser("score", help="Score JSONL docs into lv_web_mid and lv_web_hq.")
    p_score.add_argument("--input", required=True)
    p_score.add_argument("--model-dir", required=True)
    p_score.add_argument("--out-mid", required=True)
    p_score.add_argument("--out-hq", required=True)
    p_score.add_argument("--text-field", default="text")
    p_score.add_argument("--mid-threshold", type=float, default=2.5)
    p_score.add_argument("--hq-threshold", type=float, default=4.0)
    p_score.add_argument("--batch-size", type=int, default=64)
    p_score.add_argument("--max-length", type=int, default=512)

    args = parser.parse_args(argv)
    if args.command == "judge":
        return _cmd_judge(args)
    if args.command == "train":
        return _cmd_train(args)
    return _cmd_score(args)


if __name__ == "__main__":
    raise SystemExit(main())
