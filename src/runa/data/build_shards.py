"""CLI to tokenize documents and write train/val binary token shards + manifest.json."""

from __future__ import annotations

import argparse
from collections import Counter

from runa.data.shards import ShardWriter, write_manifest
from runa.data.sources import (
    clean_text,
    is_validation_doc,
    iter_hf_source,
    iter_local_texts,
    iter_weighted_streams,
    load_phase0_config,
)
from runa.data.tokenizer import load_tokenizer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build binary train/val token shards.")
    parser.add_argument("--config", default="configs/phase0_data.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--tokenizer",
        default="data/tokenizer/runa_49k.json",
        help="Path to trained Runa tokenizer JSON.",
    )
    parser.add_argument("--output-dir", default="data/shards", help="Directory for output shards.")
    parser.add_argument(
        "--local-files",
        nargs="*",
        default=None,
        help="Optional local .txt/.jsonl files instead of streaming Hugging Face sources.",
    )
    parser.add_argument("--max-docs", type=int, default=None, help="Maximum documents to shard.")
    parser.add_argument(
        "--weight-by",
        choices=("bytes", "docs"),
        default=None,
        help="Weighted stream interleaving mode (defaults to config tokenizer.weight_by).",
    )
    args = parser.parse_args(argv)

    cfg = load_phase0_config(args.config)
    tokenizer = load_tokenizer(args.tokenizer)
    vocab_size = tokenizer.get_vocab_size()
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("Tokenizer is missing required '<|eos|>' special token.")

    train_writer = ShardWriter(
        output_dir=args.output_dir,
        prefix="train",
        vocab_size=vocab_size,
        eos_id=eos_id,
        tokens_per_shard=cfg.shards.tokens_per_shard,
        dtype=cfg.shards.dtype,
    )
    val_writer = ShardWriter(
        output_dir=args.output_dir,
        prefix="val",
        vocab_size=vocab_size,
        eos_id=eos_id,
        tokens_per_shard=cfg.shards.tokens_per_shard,
        dtype=cfg.shards.dtype,
    )

    weight_by = args.weight_by if args.weight_by is not None else cfg.tokenizer.weight_by
    source_counts: Counter[str] = Counter()
    source_byte_counts: Counter[str] = Counter()
    if args.local_files:
        doc_stream = (
            ("local", cleaned)
            for raw in iter_local_texts(args.local_files)
            if (cleaned := clean_text(raw, cfg.filtering)) is not None
        )
    else:
        streams = [(s.name, iter_hf_source(s), s.weight) for s in cfg.sources]
        doc_stream = iter_weighted_streams(
            streams=streams,
            filter_cfg=cfg.filtering,
            seed=cfg.shards.seed,
            max_docs=args.max_docs,
            weight_by=weight_by,
        )

    processed = 0
    for src_name, cleaned in doc_stream:
        source_counts[src_name] += 1
        doc_bytes = len(cleaned.encode())
        source_byte_counts[src_name] += doc_bytes
        token_ids = tokenizer.encode(cleaned, add_special_tokens=False).ids
        if is_validation_doc(cleaned, val_ratio=cfg.shards.val_ratio, seed=cfg.shards.seed):
            val_writer.add_document(token_ids, doc_bytes)
        else:
            train_writer.add_document(token_ids, doc_bytes)
        processed += 1
        if args.local_files and args.max_docs is not None and processed >= args.max_docs:
            break

    train_shards = train_writer.close()
    val_shards = val_writer.close()

    manifest = {
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "dtype": cfg.shards.dtype,
        "tokens_per_shard": cfg.shards.tokens_per_shard,
        "val_ratio": cfg.shards.val_ratio,
        "seed": cfg.shards.seed,
        "weight_by": weight_by,
        "source_doc_counts": dict(source_counts),
        "source_byte_counts": dict(source_byte_counts),
        "train": {
            "num_shards": len(train_shards),
            "total_tokens": sum(s["num_tokens"] for s in train_shards),
            "total_bytes": sum(s["num_bytes"] for s in train_shards),
            "total_docs": sum(s["num_docs"] for s in train_shards),
            "shards": train_shards,
        },
        "val": {
            "num_shards": len(val_shards),
            "total_tokens": sum(s["num_tokens"] for s in val_shards),
            "total_bytes": sum(s["num_bytes"] for s in val_shards),
            "total_docs": sum(s["num_docs"] for s in val_shards),
            "shards": val_shards,
        },
    }
    manifest_path = write_manifest(args.output_dir, manifest)

    print(
        f"Wrote {len(train_shards)} train shards ({manifest['train']['total_tokens']} tokens) and "
        f"{len(val_shards)} val shards ({manifest['val']['total_tokens']} tokens) "
        f"-> {manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
