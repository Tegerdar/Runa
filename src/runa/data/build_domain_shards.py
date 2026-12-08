"""Build per-domain RUNA0001 binary shard pools with BOS/EOS framing and 8k val split."""

from __future__ import annotations

import argparse
import unicodedata
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from runa.data.shards import ShardWriter, write_manifest
from runa.data.sources import is_validation_doc, iter_local_texts
from runa.data.tokenizer import load_tokenizer


def _iter_input_texts(paths: Sequence[str | Path], text_field: str = "text") -> Iterator[str]:
    for raw_path in paths:
        path = Path(raw_path)
        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(path, columns=[text_field])
            for val in table[text_field].to_pylist():
                if isinstance(val, str):
                    yield val
        else:
            yield from iter_local_texts([path], text_field=text_field)


def build_domain_shards(
    domain: str,
    input_paths: Sequence[str | Path],
    tokenizer_path: str | Path,
    output_dir: str | Path,
    tokens_per_shard: int = 250_000_000,
    val_ratio: float = 0.005,
    long_ctx_min_tokens: int = 8_192,
    add_bos: bool = True,
    seed: int = 42,
    dtype: str = "uint16",
    text_field: str = "text",
) -> dict[str, Any]:
    """Tokenize a cleaned domain pool into train, val, and 8k+ long-context binary shards."""
    tokenizer = load_tokenizer(tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("Tokenizer is missing '<|eos|>' special token.")
    bos_id = tokenizer.token_to_id("<|bos|>") if add_bos else None
    if add_bos and bos_id is None:
        raise ValueError("Tokenizer is missing '<|bos|>' special token.")

    out_root = Path(output_dir)
    train_writer = ShardWriter(
        output_dir=out_root / domain,
        prefix="train",
        vocab_size=vocab_size,
        eos_id=eos_id,
        bos_id=bos_id,
        tokens_per_shard=tokens_per_shard,
        dtype=dtype,
    )
    val_writer = ShardWriter(
        output_dir=out_root / "val" / domain,
        prefix="val",
        vocab_size=vocab_size,
        eos_id=eos_id,
        bos_id=bos_id,
        tokens_per_shard=tokens_per_shard,
        dtype=dtype,
    )
    long_writer = ShardWriter(
        output_dir=out_root / "val" / f"{domain}_long8k",
        prefix="val",
        vocab_size=vocab_size,
        eos_id=eos_id,
        bos_id=bos_id,
        tokens_per_shard=tokens_per_shard,
        dtype=dtype,
    )

    for raw_text in _iter_input_texts(input_paths, text_field=text_field):
        cleaned = unicodedata.normalize("NFC", raw_text).strip()
        if not cleaned:
            continue
        token_ids = tokenizer.encode(cleaned, add_special_tokens=False).ids
        doc_bytes = len(cleaned.encode())
        if is_validation_doc(cleaned, val_ratio=val_ratio, seed=seed):
            val_writer.add_document(token_ids, doc_bytes)
            if len(token_ids) >= long_ctx_min_tokens:
                long_writer.add_document(token_ids, doc_bytes)
        else:
            train_writer.add_document(token_ids, doc_bytes)

    train_shards = train_writer.close()
    val_shards = val_writer.close()
    long_shards = long_writer.close()

    manifest: dict[str, Any] = {
        "domain": domain,
        "vocab_size": vocab_size,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "dtype": dtype,
        "tokens_per_shard": tokens_per_shard,
        "val_ratio": val_ratio,
        "long_ctx_min_tokens": long_ctx_min_tokens,
        "seed": seed,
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
        "val_long8k": {
            "num_shards": len(long_shards),
            "total_tokens": sum(s["num_tokens"] for s in long_shards),
            "total_bytes": sum(s["num_bytes"] for s in long_shards),
            "total_docs": sum(s["num_docs"] for s in long_shards),
            "shards": long_shards,
        },
    }
    write_manifest(out_root / domain, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build per-domain RUNA0001 shard pools.")
    parser.add_argument("--domain", required=True, help="Domain name (e.g. lv_web_hq).")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input .jsonl/.txt/.parquet.")
    parser.add_argument("--tokenizer", default="data/tokenizer/runa_49k.json")
    parser.add_argument("--output-dir", required=True, help="Root shards directory.")
    parser.add_argument("--tokens-per-shard", type=int, default=250_000_000)
    parser.add_argument("--val-ratio", type=float, default=0.005)
    parser.add_argument("--long-ctx-min-tokens", type=int, default=8_192)
    parser.add_argument("--no-bos", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="uint16")
    parser.add_argument("--text-field", default="text")
    args = parser.parse_args(argv)

    manifest = build_domain_shards(
        domain=args.domain,
        input_paths=args.inputs,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        tokens_per_shard=args.tokens_per_shard,
        val_ratio=args.val_ratio,
        long_ctx_min_tokens=args.long_ctx_min_tokens,
        add_bos=not args.no_bos,
        seed=args.seed,
        dtype=args.dtype,
        text_field=args.text_field,
    )
    print(
        f"[{args.domain}] train={manifest['train']['total_tokens']:,} tok | "
        f"val={manifest['val']['total_tokens']:,} tok | "
        f"val_long8k={manifest['val_long8k']['total_tokens']:,} tok"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
