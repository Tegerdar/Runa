"""Latvian-specific text hygiene, diacritic integrity, and repetition filtering."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from runa.data.stage_sources import iter_records

LATVIAN_DIACRITICS: frozenset[str] = frozenset("āčēģīķļņšūžĀČĒĢĪĶĻŅŠŪŽ")


@dataclass(frozen=True)
class LatvianHygieneConfig:
    """Thresholds for filtering broken ASCII-stripped, repetitive, or noisy Latvian text."""

    min_chars: int = 150
    max_chars: int = 200_000
    min_alpha_ratio: float = 0.60
    min_lv_diacritic_ratio: float = 0.025
    max_dup_line_ratio: float = 0.30
    max_top_5gram_ratio: float = 0.15
    min_lid_score: float = 0.65


def latvian_diacritic_ratio(text: str) -> float:
    """Return fraction of alphabetic characters that carry a Latvian diacritic."""
    alpha_count = 0
    diacritic_count = 0
    for ch in text:
        if ch.isalpha():
            alpha_count += 1
            if ch in LATVIAN_DIACRITICS:
                diacritic_count += 1
    return (diacritic_count / float(alpha_count)) if alpha_count > 0 else 0.0


def duplicate_line_ratio(text: str) -> float:
    """Return fraction of non-empty lines that duplicate an earlier line."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 1:
        return 0.0
    unique_count = len(set(lines))
    return (len(lines) - unique_count) / float(len(lines))


def top_ngram_repetition_ratio(text: str, n: int = 5) -> float:
    """Return share of all n-grams covered by the single most frequent n-gram."""
    words = text.lower().split()
    if len(words) < 2 * n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    most_common_count = Counter(ngrams).most_common(1)[0][1]
    if most_common_count <= 1:
        return 0.0
    return most_common_count / float(len(ngrams))


def passes_latvian_hygiene(
    text: str,
    cfg: LatvianHygieneConfig = LatvianHygieneConfig(),
    lid_score: float | None = None,
) -> tuple[bool, str]:
    """Validate text length, Latvian diacritic presence, and repetition bounds."""
    normalized = unicodedata.normalize("NFC", text).strip()
    if len(normalized) < cfg.min_chars:
        return False, "too_short"
    if len(normalized) > cfg.max_chars:
        return False, "too_long"
    if lid_score is not None and lid_score < cfg.min_lid_score:
        return False, "low_lid"

    alpha_ratio = sum(1 for ch in normalized if ch.isalpha()) / float(len(normalized))
    if alpha_ratio < cfg.min_alpha_ratio:
        return False, "low_alpha"

    if latvian_diacritic_ratio(normalized) < cfg.min_lv_diacritic_ratio:
        return False, "low_lv_diacritics"

    if duplicate_line_ratio(normalized) > cfg.max_dup_line_ratio:
        return False, "dup_lines"

    if top_ngram_repetition_ratio(normalized, n=5) > cfg.max_top_5gram_ratio:
        return False, "ngram_repetition"

    return True, "ok"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Filter Latvian JSONL/Parquet documents by hygiene rules."
    )
    parser.add_argument("--input", required=True, help="Input JSONL, Parquet, or directory.")
    parser.add_argument("--output", required=True, help="Filtered output JSONL path.")
    parser.add_argument("--text-field", default="text", help="Record field containing text.")
    parser.add_argument("--lid-field", default="lid_score", help="Optional fastText score field.")
    parser.add_argument("--worker-id", type=int, default=0, help="Worker index for sharded reads.")
    parser.add_argument("--num-workers", type=int, default=1, help="Total workers for sharded reads.")
    args = parser.parse_args(argv)

    cfg = LatvianHygieneConfig()
    reasons: Counter[str] = Counter()
    kept = 0
    total = 0

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for record in iter_records(
            args.input,
            worker_id=args.worker_id,
            num_workers=args.num_workers,
        ):
            total += 1
            text = record.get(args.text_field)
            if not isinstance(text, str):
                reasons["missing_text"] += 1
                continue
            raw_lid = record.get(args.lid_field)
            if raw_lid is None and isinstance(record.get("metadata"), dict):
                raw_lid = record["metadata"].get(args.lid_field)
            lid_score = float(raw_lid) if raw_lid is not None else None
            ok, reason = passes_latvian_hygiene(text, cfg=cfg, lid_score=lid_score)
            reasons[reason] += 1
            if ok:
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                kept += 1

    print(f"Hygiene kept {kept}/{total} docs -> {out_path} | stats={dict(reasons)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
