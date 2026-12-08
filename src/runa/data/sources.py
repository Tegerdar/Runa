"""Dataset configuration, text filtering, deterministic splitting, and weighted streaming."""

from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SourceSpec:
    """Specification for a single streaming Hugging Face dataset source."""

    name: str
    hf_path: str
    hf_name: str | None = None
    split: str = "train"
    text_field: str = "text"
    weight: float = 1.0


@dataclass(frozen=True)
class FilterConfig:
    """Document-level text normalization and length filtering parameters."""

    min_chars: int = 100
    max_chars: int = 200_000
    nfc_normalize: bool = True


@dataclass(frozen=True)
class TokenizerConfig:
    """Configuration for training the custom BPE tokenizer."""

    vocab_size: int = 49_152
    min_frequency: int = 2
    max_docs: int = 100_000
    max_bytes: int | None = None
    weight_by: str = "bytes"
    special_tokens: tuple[str, ...] = (
        "<|bos|>",
        "<|eos|>",
        "<|pad|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
    )


@dataclass(frozen=True)
class ShardConfig:
    """Configuration for binary token shard creation."""

    tokens_per_shard: int = 50_000_000
    val_ratio: float = 0.01
    seed: int = 42
    dtype: str = "uint16"


@dataclass(frozen=True)
class Phase0Config:
    """Top-level Phase 0 data pipeline configuration."""

    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    filtering: FilterConfig = field(default_factory=FilterConfig)
    shards: ShardConfig = field(default_factory=ShardConfig)
    sources: tuple[SourceSpec, ...] = ()


def load_phase0_config(path: str | Path) -> Phase0Config:
    """Load and validate a Phase 0 YAML config file."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    tok_raw = raw.get("tokenizer", {})
    weight_by = str(tok_raw.get("weight_by", "bytes"))
    if weight_by not in ("bytes", "docs"):
        raise ValueError(f"Unsupported tokenizer.weight_by {weight_by!r}; expected 'bytes' or 'docs'.")
    raw_max_bytes = tok_raw.get("max_bytes")
    tok_cfg = TokenizerConfig(
        vocab_size=int(tok_raw.get("vocab_size", 49_152)),
        min_frequency=int(tok_raw.get("min_frequency", 2)),
        max_docs=int(tok_raw.get("max_docs", 100_000)),
        max_bytes=int(raw_max_bytes) if raw_max_bytes is not None else None,
        weight_by=weight_by,
        special_tokens=tuple(tok_raw.get("special_tokens", TokenizerConfig.special_tokens)),
    )

    filt_raw = raw.get("filtering", {})
    filt_cfg = FilterConfig(
        min_chars=int(filt_raw.get("min_chars", 100)),
        max_chars=int(filt_raw.get("max_chars", 200_000)),
        nfc_normalize=bool(filt_raw.get("nfc_normalize", True)),
    )

    shard_raw = raw.get("shards", {})
    shard_cfg = ShardConfig(
        tokens_per_shard=int(shard_raw.get("tokens_per_shard", 50_000_000)),
        val_ratio=float(shard_raw.get("val_ratio", 0.01)),
        seed=int(shard_raw.get("seed", 42)),
        dtype=str(shard_raw.get("dtype", "uint16")),
    )

    sources = tuple(
        SourceSpec(
            name=str(item["name"]),
            hf_path=str(item["hf_path"]),
            hf_name=item.get("hf_name"),
            split=str(item.get("split", "train")),
            text_field=str(item.get("text_field", "text")),
            weight=float(item.get("weight", 1.0)),
        )
        for item in raw.get("sources", [])
    )

    return Phase0Config(
        tokenizer=tok_cfg,
        filtering=filt_cfg,
        shards=shard_cfg,
        sources=sources,
    )


def clean_text(text: str, cfg: FilterConfig) -> str | None:
    """Normalize and filter a raw document; return None if it fails quality bounds."""
    if not isinstance(text, str):
        return None
    cleaned = text.replace("\x00", "")
    if cfg.nfc_normalize:
        cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = cleaned.strip()
    if len(cleaned) < cfg.min_chars or len(cleaned) > cfg.max_chars:
        return None
    return cleaned


def is_validation_doc(text: str, val_ratio: float, seed: int = 42) -> bool:
    """Assign a document deterministically to validation using a BLAKE2b hash."""
    if val_ratio <= 0.0:
        return False
    if val_ratio >= 1.0:
        return True
    digest = hashlib.blake2b(f"{seed}:{text}".encode("utf-8"), digest_size=8).digest()
    fraction = int.from_bytes(digest, "little") / float(1 << 64)
    return fraction < val_ratio


def iter_local_texts(paths: Sequence[str | Path], text_field: str = "text") -> Iterator[str]:
    """Yield raw document strings from local `.txt` and `.jsonl` files."""
    for raw_path in paths:
        path = Path(raw_path)
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    value = record.get(text_field)
                    if isinstance(value, str):
                        yield value
        else:
            yield path.read_text(encoding="utf-8")


def iter_hf_source(source: SourceSpec) -> Iterator[str]:
    """Stream raw text documents from an ungated Hugging Face dataset."""
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": source.split, "streaming": True}
    if source.hf_name is not None:
        kwargs["name"] = source.hf_name
    dataset = load_dataset(source.hf_path, **kwargs)
    for row in dataset:
        value = row.get(source.text_field)
        if isinstance(value, str):
            yield value


def iter_weighted_streams(
    streams: list[tuple[str, Iterator[str], float]],
    filter_cfg: FilterConfig,
    seed: int = 42,
    max_docs: int | None = None,
    max_bytes: int | None = None,
    weight_by: str = "docs",
) -> Iterator[tuple[str, str]]:
    """Interleave multiple text iterators deterministically by doc or UTF-8 byte weights."""
    if weight_by not in ("docs", "bytes"):
        raise ValueError(f"Unsupported weight_by {weight_by!r}; expected 'docs' or 'bytes'.")

    active: list[tuple[str, Iterator[str], float]] = [
        (name, iter(stream), float(weight))
        for name, stream, weight in streams
        if weight > 0.0
    ]
    if not active:
        return

    rng = random.Random(seed)
    bytes_emitted = [0] * len(active)
    yielded = 0
    yielded_bytes = 0

    while (
        active
        and (max_docs is None or yielded < max_docs)
        and (max_bytes is None or yielded_bytes < max_bytes)
    ):
        if weight_by == "bytes":
            idx = min(range(len(active)), key=lambda i: bytes_emitted[i] / active[i][2])
        else:
            weights = [item[2] for item in active]
            idx = rng.choices(range(len(active)), weights=weights, k=1)[0]
        name, stream, _ = active[idx]

        # Pull until a document passes filtering or the chosen stream is exhausted.
        while True:
            try:
                raw_text = next(stream)
            except StopIteration:
                active.pop(idx)
                bytes_emitted.pop(idx)
                break

            cleaned = clean_text(raw_text, filter_cfg)
            if cleaned is not None:
                doc_bytes = len(cleaned.encode())
                bytes_emitted[idx] += doc_bytes
                yielded_bytes += doc_bytes
                yielded += 1
                yield name, cleaned
                break
