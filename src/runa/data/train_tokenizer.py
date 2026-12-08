"""CLI to train a Latvian-first BPE tokenizer and report Engram/fertility stats."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from runa.data.sources import (
    clean_text,
    is_validation_doc,
    iter_hf_source,
    iter_local_texts,
    iter_weighted_streams,
    load_phase0_config,
)
from runa.data.tokenizer import (
    benchmark_tokenizer,
    build_engram_canonical_map,
    save_tokenizer,
    train_bpe_tokenizer,
)

LV_PROBE_SENTENCES = (
    "Šodien Rīgā un visā Latvijā gaidāms mainīgs mākoņu daudzums, bet vējš pierims.",
    "Kā zāle aug pie mājas, tā arī jaunie vārdi un locījumi glabājas atmiņā.",
    "Lūdzam pārbaudīt: četrdesmit septiņi āboli, ģimene, šķūnis, žogs un ūdens.",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a custom Runa BPE tokenizer.")
    parser.add_argument("--config", default="configs/phase0_data.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--output",
        default="data/tokenizer/runa_49k.json",
        help="Output path for trained tokenizer JSON.",
    )
    parser.add_argument(
        "--local-files",
        nargs="*",
        default=None,
        help="Optional local .txt/.jsonl files instead of streaming Hugging Face sources.",
    )
    parser.add_argument("--max-docs", type=int, default=None, help="Override max training docs.")
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Override max training UTF-8 bytes.",
    )
    parser.add_argument(
        "--weight-by",
        choices=("bytes", "docs"),
        default=None,
        help="Weighted stream interleaving mode (defaults to config tokenizer.weight_by).",
    )
    parser.add_argument("--vocab-size", type=int, default=None, help="Override vocab size.")
    parser.add_argument(
        "--save-val-holdout",
        default=None,
        help="Optional JSONL path to save held-out validation documents skipped during training.",
    )
    args = parser.parse_args(argv)

    cfg = load_phase0_config(args.config)
    max_docs = args.max_docs if args.max_docs is not None else cfg.tokenizer.max_docs
    max_bytes = args.max_bytes if args.max_bytes is not None else cfg.tokenizer.max_bytes
    weight_by = args.weight_by if args.weight_by is not None else cfg.tokenizer.weight_by
    vocab_size = args.vocab_size if args.vocab_size is not None else cfg.tokenizer.vocab_size

    source_counts: Counter[str] = Counter()
    source_bytes: Counter[str] = Counter()
    val_holdout_docs: list[tuple[str, str]] = []

    def _doc_iterator():
        trained_docs = 0
        trained_bytes = 0
        if args.local_files:
            raw_stream = (
                ("local", cleaned)
                for raw in iter_local_texts(args.local_files)
                if (cleaned := clean_text(raw, cfg.filtering)) is not None
            )
        else:
            streams = [(s.name, iter_hf_source(s), s.weight) for s in cfg.sources]
            raw_stream = iter_weighted_streams(
                streams=streams,
                filter_cfg=cfg.filtering,
                seed=cfg.shards.seed,
                max_docs=None,
                max_bytes=None,
                weight_by=weight_by,
            )

        for src_name, cleaned in raw_stream:
            if is_validation_doc(cleaned, val_ratio=cfg.shards.val_ratio, seed=cfg.shards.seed):
                val_holdout_docs.append((src_name, cleaned))
                continue

            doc_bytes = len(cleaned.encode())
            source_counts[src_name] += 1
            source_bytes[src_name] += doc_bytes
            trained_docs += 1
            trained_bytes += doc_bytes
            yield cleaned

            if max_docs is not None and trained_docs >= max_docs:
                break
            if max_bytes is not None and trained_bytes >= max_bytes:
                break

    tokenizer = train_bpe_tokenizer(
        texts=_doc_iterator(),
        vocab_size=vocab_size,
        min_frequency=cfg.tokenizer.min_frequency,
        special_tokens=cfg.tokenizer.special_tokens,
    )
    saved_path = save_tokenizer(tokenizer, args.output)

    if args.save_val_holdout:
        holdout_path = Path(args.save_val_holdout)
        holdout_path.parent.mkdir(parents=True, exist_ok=True)
        with holdout_path.open("w", encoding="utf-8") as handle:
            for src_name, text in val_holdout_docs:
                handle.write(
                    json.dumps({"source": src_name, "text": text}, ensure_ascii=False) + "\n"
                )
        print(f"Saved {len(val_holdout_docs)} held-out validation docs to {holdout_path}")

    trained_vocab = tokenizer.get_vocab_size()
    _, num_canonical = build_engram_canonical_map(tokenizer)
    compression = (1.0 - num_canonical / trained_vocab) * 100.0 if trained_vocab > 0 else 0.0

    total_docs = sum(source_counts.values())
    total_bytes = sum(source_bytes.values())
    print(f"Saved tokenizer to {saved_path}")
    print(
        f"Training mix ({weight_by}): {total_docs:,} docs, "
        f"{total_bytes / 1e6:.2f} MB ({total_bytes:,} B)"
    )
    for src_name in sorted(source_counts):
        b = source_bytes[src_name]
        pct = (b / total_bytes * 100.0) if total_bytes > 0 else 0.0
        print(f"  {src_name:16s}: docs={source_counts[src_name]:6d} | MB={b / 1e6:7.2f} ({pct:5.2f}%)")
    print(
        f"Vocab size: {trained_vocab} | Engram canonical IDs: {num_canonical} (-{compression:.1f}%)"
    )

    if val_holdout_docs:
        lv_texts = [t for s, t in val_holdout_docs if s.startswith("lv")]
        if lv_texts:
            lv_stats = benchmark_tokenizer(tokenizer, lv_texts)
            print(
                f"Held-out LV ({lv_stats['total_docs']} docs): "
                f"fertility={lv_stats['fertility']:.3f} tok/word, "
                f"bytes/tok={lv_stats['bytes_per_token']:.3f}, "
                f"roundtrip={lv_stats['roundtrip_exact_rate']:.4f}"
            )
        domain_bpt: dict[str, float] = {}
        for src_name in sorted({s for s, _ in val_holdout_docs}):
            docs = [t for s, t in val_holdout_docs if s == src_name]
            d_stats = benchmark_tokenizer(tokenizer, docs)
            domain_bpt[src_name] = float(d_stats["bytes_per_token"])
            print(
                f"  Val {src_name:14s} ({d_stats['total_docs']:4d} docs): "
                f"fert={d_stats['fertility']:.3f}, B/tok={d_stats['bytes_per_token']:.3f}, "
                f"RT={d_stats['roundtrip_exact_rate']:.4f}"
            )
        target_weights = {s.name: s.weight for s in cfg.sources if s.weight > 0.0}
        if target_weights and all(k in domain_bpt and domain_bpt[k] > 0.0 for k in target_weights):
            w_sum = sum(target_weights.values())
            w_inv = sum(w / domain_bpt[k] for k, w in target_weights.items())
            print(f"  Weighted Pretraining B/tok: {w_sum / w_inv:.4f}")
    else:
        stats = benchmark_tokenizer(tokenizer, list(LV_PROBE_SENTENCES))
        print(
            f"Eval stats ({stats['total_docs']} docs): "
            f"fertility={stats['fertility']:.3f} tok/word, "
            f"bytes/tok={stats['bytes_per_token']:.3f}, "
            f"roundtrip={stats['roundtrip_exact_rate']:.4f}"
        )

    print("\nLatvian probe tokenizations:")
    for sent in LV_PROBE_SENTENCES:
        enc = tokenizer.encode(sent, add_special_tokens=False)
        pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in enc.ids]
        print(f"  [{len(enc.ids)} tok] {pieces}")
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    if "--local-files" not in sys.argv:
        os._exit(exit_code)
    raise SystemExit(exit_code)
