"""CLI to train a Latvian-first BPE tokenizer and report Engram/fertility stats."""

from __future__ import annotations

import argparse
from collections import Counter

from runa.data.sources import (
    clean_text,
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
        default="data/tokenizer/runa_32k.json",
        help="Output path for trained tokenizer JSON.",
    )
    parser.add_argument(
        "--local-files",
        nargs="*",
        default=None,
        help="Optional local .txt/.jsonl files instead of streaming Hugging Face sources.",
    )
    parser.add_argument("--max-docs", type=int, default=None, help="Override max training docs.")
    parser.add_argument("--vocab-size", type=int, default=None, help="Override vocab size.")
    args = parser.parse_args(argv)

    cfg = load_phase0_config(args.config)
    max_docs = args.max_docs if args.max_docs is not None else cfg.tokenizer.max_docs
    vocab_size = args.vocab_size if args.vocab_size is not None else cfg.tokenizer.vocab_size

    source_counts: Counter[str] = Counter()
    probe_docs: list[str] = []

    def _doc_iterator():
        if args.local_files:
            yielded = 0
            for raw in iter_local_texts(args.local_files):
                cleaned = clean_text(raw, cfg.filtering)
                if cleaned is None:
                    continue
                source_counts["local"] += 1
                if len(probe_docs) < 200:
                    probe_docs.append(cleaned)
                yield cleaned
                yielded += 1
                if max_docs is not None and yielded >= max_docs:
                    break
        else:
            streams = [(s.name, iter_hf_source(s), s.weight) for s in cfg.sources]
            for src_name, cleaned in iter_weighted_streams(
                streams=streams,
                filter_cfg=cfg.filtering,
                seed=cfg.shards.seed,
                max_docs=max_docs,
            ):
                source_counts[src_name] += 1
                if len(probe_docs) < 200 and src_name.startswith("lv"):
                    probe_docs.append(cleaned)
                yield cleaned

    tokenizer = train_bpe_tokenizer(
        texts=_doc_iterator(),
        vocab_size=vocab_size,
        min_frequency=cfg.tokenizer.min_frequency,
        special_tokens=cfg.tokenizer.special_tokens,
    )
    saved_path = save_tokenizer(tokenizer, args.output)

    trained_vocab = tokenizer.get_vocab_size()
    _, num_canonical = build_engram_canonical_map(tokenizer)
    compression = (1.0 - num_canonical / trained_vocab) * 100.0 if trained_vocab > 0 else 0.0

    print(f"Saved tokenizer to {saved_path}")
    print(f"Docs trained: {sum(source_counts.values())} -> {dict(source_counts)}")
    print(f"Vocab size: {trained_vocab} | Engram canonical IDs: {num_canonical} (-{compression:.1f}%)")

    eval_texts = probe_docs if probe_docs else list(LV_PROBE_SENTENCES)
    stats = benchmark_tokenizer(tokenizer, eval_texts)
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
    raise SystemExit(main())
