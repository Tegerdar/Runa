"""Offline CPU tests for Latvian-first BPE training, normalization, and Engram mapping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from runa.data.ablate_tokenizer import (
    compute_weighted_bpt,
    measure_vocab_utilization,
    sample_byte_mix,
    verify_engram_minimal_pairs,
)
from runa.data.tokenizer import (
    SPECIAL_TOKENS,
    benchmark_tokenizer,
    build_engram_canonical_map,
    canonicalize_token_lv,
    load_tokenizer,
    save_tokenizer,
    train_bpe_tokenizer,
)

EMBEDDED_CORPUS = [
    # Latvian with all 11 diacritics (lowercase + uppercase) and minimal pairs.
    (
        "Šodien Rīgā un visā Latvijā gaidāms mainīgs mākoņu daudzums. Ābols, čiekurs, ēdamgalds, "
        "ģimene, īlens, ķirsis, ļaudis, ņirboņa, šķūnis, ūdens, žubīte."
    ),
    "ĀČĒĢĪĶĻŅŠŪŽ un āčēģīķļņšūž ir latviešu alfabēta burti ar diakritiskajām zīmēm.",
    "māja un maja, Māja un māja, kā un ka, zāle un zale, šis un sis, lācis un lacis.",
    "māja māja māja Māja Māja maja maja kā kā ka ka zāle zāle zale zale šis šis sis sis lācis lacis.",
    "2026. gadā Latvijā strādā jauni pētnieki un inženieri pie maziem valodas modeļiem.",
    # English + Python code for mixed tokenization coverage.
    "Multi-head latent attention compresses key-value caches into a compact latent subspace.",
    "def rms_norm(x, weight, eps=1e-6):\n    return x * weight\n",
] * 12


def _train_small_tokenizer():
    return train_bpe_tokenizer(
        texts=EMBEDDED_CORPUS,
        vocab_size=512,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
    )


def test_train_save_load_and_lossless_roundtrip(tmp_path: Path) -> None:
    tok = _train_small_tokenizer()
    tok_path = tmp_path / "runa_test.json"
    save_tokenizer(tok, tok_path)
    reloaded = load_tokenizer(tok_path)

    assert reloaded.get_vocab_size() == tok.get_vocab_size()
    assert tok.get_vocab_size() <= 512

    probes = [
        "Šodien Rīgā spīd saule, un māja pie ezera ir klusa.",
        "ĀČĒĢĪĶĻŅŠŪŽ — āčēģīķļņšūž 2026!",
        "def f(x):\n    return x + 42\n",
    ]
    stats = benchmark_tokenizer(reloaded, probes)
    assert stats["total_docs"] == 3
    assert stats["total_tokens"] > 0
    assert stats["fertility"] > 0
    assert stats["bytes_per_token"] > 0
    assert stats["roundtrip_exact_rate"] == 1.0


def test_nfd_to_nfc_and_special_tokens() -> None:
    tok = _train_small_tokenizer()
    nfd_word = "ma\u0304ja"
    nfc_word = "māja"

    assert tok.encode(nfd_word, add_special_tokens=False).ids == tok.encode(
        nfc_word, add_special_tokens=False
    ).ids

    for special in SPECIAL_TOKENS:
        tid = tok.token_to_id(special)
        assert tid is not None
        assert tok.encode(special, add_special_tokens=False).ids == [tid]


def test_single_digit_splitting() -> None:
    tok = _train_small_tokenizer()
    enc = tok.encode("2026", add_special_tokens=False)
    pieces = [tok.decode([tid], skip_special_tokens=False) for tid in enc.ids]
    assert pieces == ["2", "0", "2", "6"]


def test_engram_canonicalization_preserves_latvian_diacritics() -> None:
    # Direct canonicalization checks.
    assert canonicalize_token_lv(" Māja") == canonicalize_token_lv("Māja")
    assert canonicalize_token_lv("Māja") == canonicalize_token_lv("māja")

    minimal_pairs = [
        ("māja", "maja"),
        ("kā", "ka"),
        ("zāle", "zale"),
        ("šis", "sis"),
        ("lācis", "lacis"),
    ]
    for with_diacritic, plain in minimal_pairs:
        assert canonicalize_token_lv(with_diacritic) != canonicalize_token_lv(plain)

    # Pure whitespace variants remain distinct.
    assert canonicalize_token_lv(" ") != canonicalize_token_lv("\n")

    # Vocab-level Engram canonical map checks.
    tok = _train_small_tokenizer()
    id_map, num_canonical = build_engram_canonical_map(tok)
    assert id_map.dtype == np.int32
    assert id_map.shape == (tok.get_vocab_size(),)
    assert 1 <= num_canonical <= tok.get_vocab_size()
    assert int(id_map.min()) == 0
    assert int(id_map.max()) == num_canonical - 1

    # Verify any multi-case variants present in vocab collapse while minimal pairs stay distinct.
    decoded_to_cids: dict[str, set[int]] = {}
    for tid in range(tok.get_vocab_size()):
        dec = tok.decode([tid], skip_special_tokens=False)
        decoded_to_cids.setdefault(dec, set()).add(int(id_map[tid]))

    # Special tokens each keep unique canonical IDs.
    special_cids = {int(id_map[tok.token_to_id(s)]) for s in SPECIAL_TOKENS}
    assert len(special_cids) == len(SPECIAL_TOKENS)

    # If both "māja" (or " Māja") and "Māja" exist as vocab tokens, they share one canonical ID.
    maja_variants = [v for v in ("māja", " Māja", "Māja") if v in decoded_to_cids]
    if len(maja_variants) >= 2:
        cids = {cid for v in maja_variants for cid in decoded_to_cids[v]}
        assert len(cids) == 1

    for a, b in minimal_pairs:
        if a in decoded_to_cids and b in decoded_to_cids:
            assert decoded_to_cids[a].isdisjoint(decoded_to_cids[b])


def test_ablation_helpers_byte_mix_weighted_bpt_and_utilization() -> None:
    pools = {
        "lv": ["māja un Rīga " * 4, "ķirsis un šķūnis " * 4],
        "en": ["attention is compact " * 4, "latency matters " * 4],
    }
    docs, stats = sample_byte_mix(pools, {"lv": 0.6, "en": 0.4}, total_bytes=100)
    assert len(docs) >= 2
    assert stats["lv"]["bytes"] >= 60
    assert stats["en"]["bytes"] >= 40

    with pytest.raises(ValueError, match="exhausted"):
        sample_byte_mix(pools, {"lv": 1.0}, total_bytes=10_000)

    # Harmonic mean weighted B/tok equals exact total_bytes / total_tokens on target weights.
    bpt = compute_weighted_bpt({"lv": 4.0, "en": 2.0}, {"lv": 0.5, "en": 0.5})
    assert bpt == pytest.approx(1.0 / (0.5 / 4.0 + 0.5 / 2.0))

    tok = _train_small_tokenizer()
    util = measure_vocab_utilization(tok, EMBEDDED_CORPUS[:3])
    assert 0.0 < util <= 1.0

    id_map, _ = build_engram_canonical_map(tok)
    assert verify_engram_minimal_pairs(tok, id_map) is True

