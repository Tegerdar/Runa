"""Offline CPU tests for binary token shards, streaming sources, and distributed reading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from runa.data.shards import (
    ShardWriter,
    TokenShardReader,
    load_manifest,
    open_shard_tokens,
    read_shard_header,
    write_manifest,
    write_shard,
)
from runa.data.sources import (
    FilterConfig,
    clean_text,
    is_validation_doc,
    iter_local_texts,
    iter_weighted_streams,
    load_phase0_config,
)


def test_load_phase0_config() -> None:
    cfg = load_phase0_config("configs/phase0_data.yaml")
    assert cfg.tokenizer.vocab_size == 49_152
    assert cfg.tokenizer.weight_by == "bytes"
    assert cfg.tokenizer.max_bytes == 200_000_000
    assert cfg.shards.dtype == "uint16"
    assert len(cfg.sources) == 4
    assert sum(s.weight for s in cfg.sources) == pytest.approx(1.0)


@pytest.mark.parametrize("dtype_name", ["uint16", "uint32"])
def test_write_read_shard_roundtrip(tmp_path: Path, dtype_name: str) -> None:
    tokens = np.array([10, 20, 30, 40, 1], dtype=np.int64)
    shard_path = tmp_path / f"sample_{dtype_name}.bin"
    write_shard(
        path=shard_path,
        tokens=tokens,
        vocab_size=32_768,
        num_bytes=123,
        num_docs=2,
        eos_id=1,
        dtype=dtype_name,
    )

    header = read_shard_header(shard_path)
    assert header.dtype_name == dtype_name
    assert header.vocab_size == 32_768
    assert header.num_tokens == 5
    assert header.num_bytes == 123
    assert header.num_docs == 2
    assert header.eos_id == 1

    mm = open_shard_tokens(shard_path)
    assert list(mm) == [10, 20, 30, 40, 1]


def test_uint16_overflow_guard(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="uint16"):
        write_shard(
            path=tmp_path / "bad_vocab.bin",
            tokens=np.array([1, 2, 3]),
            vocab_size=70_000,
            num_bytes=10,
            num_docs=1,
            eos_id=1,
            dtype="uint16",
        )

    with pytest.raises(ValueError, match="uint16"):
        write_shard(
            path=tmp_path / "bad_tok.bin",
            tokens=np.array([1, 65_536]),
            vocab_size=32_768,
            num_bytes=10,
            num_docs=1,
            eos_id=1,
            dtype="uint16",
        )


def test_shard_writer_multishard_and_manifest(tmp_path: Path) -> None:
    writer = ShardWriter(
        output_dir=tmp_path,
        prefix="train",
        vocab_size=1024,
        eos_id=99,
        tokens_per_shard=6,
        dtype="uint16",
    )
    docs = [
        ([10, 11, 12, 13], 20),  # 5 tokens with EOS
        ([20, 21, 22], 15),      # 4 tokens with EOS -> spans shard boundary
        ([30, 31], 10),          # 3 tokens with EOS -> fills shard 1 cleanly
    ]
    for ids, nbytes in docs:
        writer.add_document(ids, nbytes)
    written = writer.close()

    assert [s["path"] for s in written] == ["train_00000.bin", "train_00001.bin"]
    assert sum(s["num_tokens"] for s in written) == 5 + 4 + 3
    assert sum(s["num_bytes"] for s in written) == 20 + 15 + 10
    assert sum(s["num_docs"] for s in written) == 3

    manifest_path = write_manifest(tmp_path, {"shards": written})
    loaded = load_manifest(manifest_path)
    assert loaded["shards"] == written


def test_validation_split_and_weighted_streams_determinism(tmp_path: Path) -> None:
    docs = [f"Latvijas ziņas numur {i}: šodien Daugavā ūdens līmenis ir stabils." for i in range(200)]
    val_1 = {d for d in docs if is_validation_doc(d, val_ratio=0.1, seed=42)}
    val_2 = {d for d in docs if is_validation_doc(d, val_ratio=0.1, seed=42)}
    assert val_1 == val_2
    assert 5 <= len(val_1) <= 40
    train_set = set(docs) - val_1
    assert train_set.isdisjoint(val_1)

    filt = FilterConfig(min_chars=10, max_chars=500, nfc_normalize=True)
    assert clean_text("short", filt) is None
    assert clean_text("  ma\u0304ja pie ezera\x00  ", filt) == "māja pie ezera"

    def make_streams():
        return [
            ("lv", iter([f"lv dokumenta teksts {i}" for i in range(15)]), 0.7),
            ("en", iter([f"en document text {i}" for i in range(3)]), 0.3),
        ]

    run_a = list(iter_weighted_streams(make_streams(), filt, seed=7, max_docs=12))
    run_b = list(iter_weighted_streams(make_streams(), filt, seed=7, max_docs=12))
    assert run_a == run_b
    assert len(run_a) == 12

    # Test local jsonl + txt reading
    txt_file = tmp_path / "doc.txt"
    jsonl_file = tmp_path / "docs.jsonl"
    txt_file.write_text("Teksts no teksta faila latviešu valodā.", encoding="utf-8")
    jsonl_file.write_text('{"text": "Pirmais JSONL ieraksts."}\n{"text": "Otrais ieraksts."}\n', encoding="utf-8")
    local_docs = list(iter_local_texts([txt_file, jsonl_file]))
    assert len(local_docs) == 3


def test_token_shard_reader_shift_and_rank_partition(tmp_path: Path) -> None:
    # Total 25 tokens across two shards -> seq_len=4 gives 3 windows per shard (tokens 0..12 in shard 0, 0..8 in shard 1).
    s0 = tmp_path / "train_00000.bin"
    s1 = tmp_path / "train_00001.bin"
    write_shard(s0, np.arange(0, 15, dtype=np.uint16), vocab_size=100, num_bytes=30, num_docs=1, eos_id=99)
    write_shard(s1, np.arange(100, 111, dtype=np.uint16), vocab_size=100, num_bytes=22, num_docs=1, eos_id=99)

    all_pairs = list(TokenShardReader([s0, s1], seq_len=4, rank=0, world_size=1))
    assert len(all_pairs) == 5  # 3 from s0 + 2 from s1
    for x, y in all_pairs:
        assert x.dtype == np.int64 and y.dtype == np.int64
        assert x.shape == (4,) and y.shape == (4,)
        assert np.array_equal(y, x + 1)

    # Disjoint partitioning across world_size=4 ranks.
    rank_chunks: list[tuple[int, ...]] = []
    for r in range(4):
        pairs = list(TokenShardReader([s0, s1], seq_len=4, rank=r, world_size=4))
        for x, _ in pairs:
            rank_chunks.append(tuple(x.tolist()))

    assert len(rank_chunks) == len(all_pairs)
    assert set(rank_chunks) == {tuple(x.tolist()) for x, _ in all_pairs}


def test_byte_weighted_streams_balances_unequal_doc_lengths() -> None:
    filt = FilterConfig(min_chars=10, max_chars=1_000, nfc_normalize=True)
    doc_a = "a" * 50
    doc_b = "b" * 250

    def make_streams():
        return [
            ("short", iter([doc_a] * 200), 0.7),
            ("long", iter([doc_b] * 200), 0.3),
        ]

    run_1 = list(
        iter_weighted_streams(
            make_streams(),
            filt,
            seed=42,
            max_bytes=5_000,
            weight_by="bytes",
        )
    )
    run_2 = list(
        iter_weighted_streams(
            make_streams(),
            filt,
            seed=42,
            max_bytes=5_000,
            weight_by="bytes",
        )
    )
    assert run_1 == run_2

    bytes_short = sum(len(t.encode()) for name, t in run_1 if name == "short")
    bytes_long = sum(len(t.encode()) for name, t in run_1 if name == "long")
    total_bytes = bytes_short + bytes_long
    assert total_bytes >= 5_000
    assert abs(bytes_short / total_bytes - 0.7) <= 0.05
    assert abs(bytes_long / total_bytes - 0.3) <= 0.05

