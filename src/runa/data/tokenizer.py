"""Latvian-first BPE tokenizer training, benchmarking, and Engram canonicalization."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
)

# Preserves Unicode letters (\p{L}, including Latvian diacritics) and splits digits singly (\p{N}).
LATVIAN_PRETOKENIZER_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def train_bpe_tokenizer(
    texts: Iterable[str],
    vocab_size: int = 32_768,
    min_frequency: int = 2,
    special_tokens: Sequence[str] = SPECIAL_TOKENS,
) -> Tokenizer:
    """Train a lossless ByteLevel BPE tokenizer with NFC normalization and Latvian regex."""
    tokenizer = Tokenizer(BPE())
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(LATVIAN_PRETOKENIZER_PATTERN),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(special_tokens),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def save_tokenizer(tokenizer: Tokenizer, path: str | Path) -> Path:
    """Save a trained Hugging Face `tokenizers.Tokenizer` to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return out_path


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load a saved `tokenizers.Tokenizer` from JSON."""
    return Tokenizer.from_file(str(path))


def canonicalize_token_lv(decoded_token: str) -> str:
    """Canonicalize a decoded token for Engram hashing while preserving Latvian diacritics."""
    normalized = unicodedata.normalize("NFC", decoded_token)
    stripped = normalized.strip()
    if not stripped:
        # Keep pure-whitespace tokens distinct rather than collapsing all spacing into "".
        return f"<ws:{normalized}>"
    return stripped.lower()


def _extract_special_token_ids(tokenizer: Tokenizer) -> set[int]:
    """Read special token IDs from the serialized tokenizer JSON."""
    payload = json.loads(tokenizer.to_str())
    return {
        int(entry["id"])
        for entry in payload.get("added_tokens", [])
        if entry.get("special", False)
    }


def build_engram_canonical_map(tokenizer: Tokenizer) -> tuple[np.ndarray, int]:
    """Build a vocab_id -> canonical_id lookup array for Engram N-gram hashing.

    Decodes each token ID before lowercasing/stripping so ByteLevel UTF-8 surrogate
    characters (such as `ā` represented internally as `Äģ`) are normalized in real Unicode
    with Latvian diacritics strictly preserved.
    """
    vocab_size = tokenizer.get_vocab_size()
    special_ids = _extract_special_token_ids(tokenizer)

    key_to_cid: dict[str, int] = {}
    id_map = np.empty(vocab_size, dtype=np.int32)

    for tid in range(vocab_size):
        if tid in special_ids:
            key = f"<special:{tid}>"
        else:
            decoded = tokenizer.decode([tid], skip_special_tokens=False)
            if "\ufffd" in decoded:
                # Partial multi-byte UTF-8 fragment; keep unique so unrelated bytes don't collide.
                key = f"<partial:{tokenizer.id_to_token(tid)}>"
            else:
                key = canonicalize_token_lv(decoded)

        cid = key_to_cid.get(key)
        if cid is None:
            cid = len(key_to_cid)
            key_to_cid[key] = cid
        id_map[tid] = cid

    return id_map, len(key_to_cid)


def benchmark_tokenizer(tokenizer: Tokenizer, texts: Sequence[str]) -> dict[str, float | int]:
    """Compute token fertility, bytes/token, and lossless roundtrip rate on a corpus."""
    total_docs = 0
    total_bytes = 0
    total_words = 0
    total_tokens = 0
    exact_roundtrips = 0

    for text in texts:
        nfc_text = unicodedata.normalize("NFC", text)
        encoded = tokenizer.encode(nfc_text, add_special_tokens=False)
        decoded = tokenizer.decode(encoded.ids, skip_special_tokens=False)

        total_docs += 1
        total_bytes += len(nfc_text.encode("utf-8"))
        total_words += len(nfc_text.split())
        total_tokens += len(encoded.ids)
        if decoded == nfc_text:
            exact_roundtrips += 1

    fertility = (total_tokens / total_words) if total_words > 0 else 0.0
    bytes_per_token = (total_bytes / total_tokens) if total_tokens > 0 else 0.0
    roundtrip_rate = (exact_roundtrips / total_docs) if total_docs > 0 else 0.0

    return {
        "total_docs": total_docs,
        "total_bytes": total_bytes,
        "total_words": total_words,
        "total_tokens": total_tokens,
        "fertility": fertility,
        "bytes_per_token": bytes_per_token,
        "roundtrip_exact_rate": roundtrip_rate,
    }
