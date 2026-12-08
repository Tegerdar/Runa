"""Controlled ablation of pre-tokenizer regexes, hygiene guards, Unigram, and 49k vs 65k vocab."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE, Unigram
from tokenizers.trainers import BpeTrainer, UnigramTrainer

from runa.data.ablate_tokenizer import (
    DEFAULT_MIXES,
    PRETRAIN_TARGET_BYTE_WEIGHTS,
    _read_jsonl,
    compute_weighted_bpt,
    measure_vocab_utilization,
    sample_byte_mix,
    verify_engram_minimal_pairs,
)
from runa.data.eval_tokenizer import PROBES
from runa.data.tokenizer import (
    LATVIAN_PRETOKENIZER_PATTERN,
    SPECIAL_TOKENS,
    benchmark_tokenizer,
    build_engram_canonical_map,
    canonicalize_token_lv,
)
from runa.data.train_tokenizer import LV_PROBE_SENTENCES

R0_PATTERN: str = LATVIAN_PRETOKENIZER_PATTERN

# Case-aware o200k / Tekken-style regex: splits camelCase/PascalCase, bundles combining marks (\p{M}),
# and keeps single-digit \p{N} splitting. Still permits one optional non-alnum prefix before letters.
R1_O200K_PATTERN: str = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Clean o200k-style regex: permits only an optional space (" ?") before letters so punctuation
# cannot fuse to words, and caps punctuation/whitespace runs to prevent huge divider/space tokens.
def make_r2_pattern(max_spaces: int = 4) -> str:
    """Build an o200k-style space-only-prefix regex capping pure-space chunks at `max_spaces`."""
    if max_spaces < 1:
        raise ValueError(f"max_spaces must be >= 1, got {max_spaces}")
    return (
        r" ?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"| ?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{N}]{1,4}[\r\n/]?"
        r"|[ \t]{0,4}[\r\n]{1,2}"
        rf"|[ ]{{1,{max_spaces}}}(?!\S)"
        rf"|\s{{1,{max_spaces}}}"
    )


R2_CLEAN_PATTERN: str = make_r2_pattern(4)

_EXTENDED_SPECIAL_TOKENS: tuple[str, ...] = (
    *SPECIAL_TOKENS,
    "<|unk|>",
    "<|think|>",
    "<|/think|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_response|>",
    "<|/tool_response|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|doc_start|>",
    "<|doc_end|>",
)

SPECIAL_TOKENS_64: tuple[str, ...] = (
    *_EXTENDED_SPECIAL_TOKENS,
    *(f"<|reserved_special_{i}|>" for i in range(64 - len(_EXTENDED_SPECIAL_TOKENS))),
)

CODE_AND_LV_EDGE_PROBES: dict[str, str] = {
    "py_forward": "    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:",
    "py_camelcase": "        hiddenStates = self.rotaryEmbedding(queryStates, keyStates)",
    "py_nested_indent": (
        "def f(x):\n"
        "    if x > 0:\n"
        "        for i in range(x):\n"
        "            if i % 2 == 0:\n"
        "                return i\n"
    ),
    "json_chat": '{"role": "assistant", "content": "Labdien!"}',
    "lv_mixed_punct": "Šodien Rīgā 2026.gada māja (RTU)!",
    "lv_inflections_maja": "māja mājas mājai māju mājā mājām mājās",
    "lv_inflections_long": "nepieciešamība nepieciešamības nepieciešamībai nepieciešamību",
}

_PUNCT_WORD_RE = re.compile(r"^[^ \t\r\nA-Za-z\u00C0-\u024F0-9][A-Za-z\u00C0-\u024F]{2,}")
_NON_LATIN_RE = re.compile(r"[\u0400-\u04FF\u4E00-\u9FFF\u0600-\u06FF\u0370-\u03FF\u3040-\u30FF]")


@dataclass(frozen=True)
class TokenizerVariant:
    """Configuration for a single controlled tokenizer ablation variant."""

    variant_id: str
    model_type: Literal["bpe", "unigram"]
    pattern_name: str
    pattern: str
    vocab_size: int
    min_frequency: int
    max_token_length: int | None
    special_tokens: tuple[str, ...]


DEFAULT_VARIANTS: tuple[TokenizerVariant, ...] = (
    TokenizerVariant(
        variant_id="R0_baseline_bpe",
        model_type="bpe",
        pattern_name="R0",
        pattern=R0_PATTERN,
        vocab_size=49_152,
        min_frequency=2,
        max_token_length=None,
        special_tokens=SPECIAL_TOKENS,
    ),
    TokenizerVariant(
        variant_id="R1_o200k_bpe",
        model_type="bpe",
        pattern_name="R1",
        pattern=R1_O200K_PATTERN,
        vocab_size=49_152,
        min_frequency=2,
        max_token_length=None,
        special_tokens=SPECIAL_TOKENS,
    ),
    TokenizerVariant(
        variant_id="R2_clean_bpe",
        model_type="bpe",
        pattern_name="R2",
        pattern=R2_CLEAN_PATTERN,
        vocab_size=49_152,
        min_frequency=2,
        max_token_length=None,
        special_tokens=SPECIAL_TOKENS,
    ),
    TokenizerVariant(
        variant_id="R2_hygiene_bpe",
        model_type="bpe",
        pattern_name="R2",
        pattern=R2_CLEAN_PATTERN,
        vocab_size=49_152,
        min_frequency=5,
        max_token_length=24,
        special_tokens=SPECIAL_TOKENS_64,
    ),
    TokenizerVariant(
        variant_id="R2_hygiene_unigram",
        model_type="unigram",
        pattern_name="R2",
        pattern=R2_CLEAN_PATTERN,
        vocab_size=49_152,
        min_frequency=5,
        max_token_length=24,
        special_tokens=SPECIAL_TOKENS_64,
    ),
    TokenizerVariant(
        variant_id="R2_hygiene_bpe_65k",
        model_type="bpe",
        pattern_name="R2",
        pattern=R2_CLEAN_PATTERN,
        vocab_size=65_536,
        min_frequency=5,
        max_token_length=24,
        special_tokens=SPECIAL_TOKENS_64,
    ),
)

EXP002C_VARIANTS: tuple[TokenizerVariant, ...] = (
    TokenizerVariant(
        variant_id="R2_sp4_49k",
        model_type="bpe",
        pattern_name="R2_sp4",
        pattern=make_r2_pattern(4),
        vocab_size=49_152,
        min_frequency=5,
        max_token_length=24,
        special_tokens=SPECIAL_TOKENS_64,
    ),
    TokenizerVariant(
        variant_id="R2_sp8_49k",
        model_type="bpe",
        pattern_name="R2_sp8",
        pattern=make_r2_pattern(8),
        vocab_size=49_152,
        min_frequency=5,
        max_token_length=24,
        special_tokens=SPECIAL_TOKENS_64,
    ),
    TokenizerVariant(
        variant_id="R2_sp12_49k",
        model_type="bpe",
        pattern_name="R2_sp12",
        pattern=make_r2_pattern(12),
        vocab_size=49_152,
        min_frequency=5,
        max_token_length=24,
        special_tokens=SPECIAL_TOKENS_64,
    ),
    TokenizerVariant(
        variant_id="R2_sp16_49k",
        model_type="bpe",
        pattern_name="R2_sp16",
        pattern=make_r2_pattern(16),
        vocab_size=49_152,
        min_frequency=5,
        max_token_length=24,
        special_tokens=SPECIAL_TOKENS_64,
    ),
    TokenizerVariant(
        variant_id="R2_sp12_65k",
        model_type="bpe",
        pattern_name="R2_sp12",
        pattern=make_r2_pattern(12),
        vocab_size=65_536,
        min_frequency=5,
        max_token_length=24,
        special_tokens=SPECIAL_TOKENS_64,
    ),
)


def train_variant_tokenizer(texts: Iterable[str], variant: TokenizerVariant) -> Tokenizer:
    """Train a lossless ByteLevel BPE or Unigram tokenizer for an ablation variant."""
    pre_tok = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(variant.pattern),
                behavior="isolated",
                invert=False,
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )

    if variant.model_type == "bpe":
        tokenizer = Tokenizer(BPE())
        tokenizer.normalizer = normalizers.NFC()
        tokenizer.pre_tokenizer = pre_tok
        tokenizer.decoder = decoders.ByteLevel()

        trainer_kwargs: dict[str, Any] = {
            "vocab_size": variant.vocab_size,
            "min_frequency": variant.min_frequency,
            "special_tokens": list(variant.special_tokens),
            "initial_alphabet": pre_tokenizers.ByteLevel.alphabet(),
            "show_progress": False,
        }
        if variant.max_token_length is not None:
            trainer_kwargs["max_token_length"] = variant.max_token_length
        trainer = BpeTrainer(**trainer_kwargs)
    elif variant.model_type == "unigram":
        if "<|unk|>" not in variant.special_tokens:
            raise ValueError("Unigram variant must include '<|unk|>' in special_tokens.")
        tokenizer = Tokenizer(Unigram())
        tokenizer.normalizer = normalizers.NFC()
        tokenizer.pre_tokenizer = pre_tok
        tokenizer.decoder = decoders.ByteLevel()
        trainer = UnigramTrainer(
            vocab_size=variant.vocab_size,
            special_tokens=list(variant.special_tokens),
            unk_token="<|unk|>",
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            max_piece_length=variant.max_token_length or 24,
            shrinking_factor=0.75,
            show_progress=False,
        )
    else:
        raise ValueError(f"Unsupported model_type: {variant.model_type!r}")

    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def audit_vocab_hygiene(tokenizer: Tokenizer) -> dict[str, int]:
    """Count punctuation-fused words, whitespace bloat, dividers, and script leaks in vocab."""
    payload = json.loads(tokenizer.to_str())
    special_ids = {
        int(entry["id"])
        for entry in payload.get("added_tokens", [])
        if entry.get("special", False)
    }

    punct_attached_words = 0
    multi_space_gt4 = 0
    max_space_len = 0
    divider_gt20 = 0
    repeated_punct_gt8 = 0
    long_alpha_ge16b = 0
    partial_utf8 = 0
    non_latin_script = 0

    for tid in range(tokenizer.get_vocab_size()):
        if tid in special_ids:
            continue
        decoded = tokenizer.decode([tid], skip_special_tokens=False)
        if "\ufffd" in decoded:
            partial_utf8 += 1
            continue

        stripped = decoded.strip()
        if decoded and not stripped:
            max_space_len = max(max_space_len, len(decoded))
            if len(decoded) > 4:
                multi_space_gt4 += 1
            continue

        has_alpha = any(ch.isalpha() for ch in decoded)
        if has_alpha:
            if len(decoded.encode("utf-8")) >= 16:
                long_alpha_ge16b += 1
            if _PUNCT_WORD_RE.match(decoded):
                punct_attached_words += 1
        else:
            if len(stripped) > 20:
                divider_gt20 += 1
            if len(stripped) > 8:
                repeated_punct_gt8 += 1

        if _NON_LATIN_RE.search(decoded):
            non_latin_script += 1

    return {
        "punct_attached_words": punct_attached_words,
        "multi_space_gt4": multi_space_gt4,
        "max_space_len": max_space_len,
        "divider_gt20": divider_gt20,
        "repeated_punct_gt8": repeated_punct_gt8,
        "long_alpha_ge16b": long_alpha_ge16b,
        "partial_utf8": partial_utf8,
        "non_latin_script": non_latin_script,
    }


def measure_train_unused_tokens(tokenizer: Tokenizer, train_texts: Sequence[str]) -> int:
    """Count non-special vocabulary IDs that never appear when re-encoding `train_texts`."""
    vocab_size = tokenizer.get_vocab_size()
    payload = json.loads(tokenizer.to_str())
    special_ids = {
        int(entry["id"])
        for entry in payload.get("added_tokens", [])
        if entry.get("special", False)
    }

    seen: set[int] = set()
    batch_size = 512
    for start in range(0, len(train_texts), batch_size):
        batch = list(train_texts[start : start + batch_size])
        for enc in tokenizer.encode_batch(batch, add_special_tokens=False):
            seen.update(enc.ids)

    non_special_ids = {tid for tid in range(vocab_size) if tid not in special_ids}
    return len(non_special_ids - seen)


def probe_engram_context_consistency(
    tokenizer: Tokenizer,
    id_map: np.ndarray,
) -> dict[str, Any]:
    """Check if identical words across punctuation contexts emit identical Engram canonical IDs."""

    def _inspect_group(samples: Sequence[str], target_word: str) -> tuple[bool, list[dict[str, Any]]]:
        target_cids: list[int | None] = []
        details: list[dict[str, Any]] = []
        for text in samples:
            enc = tokenizer.encode(text, add_special_tokens=False)
            pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in enc.ids]
            cids = [int(id_map[tid]) for tid in enc.ids]
            matched_cid: int | None = None
            for piece, cid in zip(pieces, cids):
                if canonicalize_token_lv(piece) == target_word:
                    matched_cid = cid
            target_cids.append(matched_cid)
            details.append(
                {
                    "text": text,
                    "pieces": pieces,
                    "canonical_ids": cids,
                    "matched_target_cid": matched_cid,
                }
            )
        valid_cids = {cid for cid in target_cids if cid is not None}
        consistent = all(cid is not None for cid in target_cids) and len(valid_cids) == 1
        return consistent, details

    self_ok, self_details = _inspect_group(("(self", " self", ".self"), "self")
    gada_ok, gada_details = _inspect_group(("2026.gada", " gada"), "gada")
    return {
        "self_context_consistent": self_ok,
        "gada_context_consistent": gada_ok,
        "self_details": self_details,
        "gada_details": gada_details,
    }


def _load_lv70_pools(pool_dir: Path, train_mb: float) -> tuple[
    list[str],
    dict[str, dict[str, int]],
    dict[str, list[str]],
]:
    sources = ("lv_fineweb2", "lv_wikipedia", "en_fineweb_edu", "code_python")
    train_pools = {name: _read_jsonl(pool_dir / f"train_{name}.jsonl") for name in sources}
    val_pools = {name: _read_jsonl(pool_dir / f"val_{name}.jsonl") for name in sources}
    weights = DEFAULT_MIXES["lv70_en20_code10"]
    train_texts, sample_stats = sample_byte_mix(
        train_pools, weights, round(train_mb * 1_000_000)
    )
    return train_texts, sample_stats, val_pools


def run_v2_ablation(
    pool_dir: Path,
    variants: Sequence[TokenizerVariant] = DEFAULT_VARIANTS,
    train_mb: float = 40.0,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Train and evaluate all v2 tokenizer variants on cached lv70_en20_code10 pools."""
    train_texts, sample_stats, val_pools = _load_lv70_pools(pool_dir, train_mb=train_mb)
    all_val_texts = [doc for docs in val_pools.values() for doc in docs]
    lv_val_texts = val_pools["lv_fineweb2"] + val_pools["lv_wikipedia"]
    probe_lv = PROBES["lv_news"] + PROBES["lv_literature"] + PROBES["lv_morphology_diacritics"]
    code_line = PROBES["code_python"][0].splitlines()[1]

    runs: list[dict[str, Any]] = []
    for variant in variants:
        t0 = time.perf_counter()
        tok = train_variant_tokenizer(train_texts, variant)
        train_s = time.perf_counter() - t0
        actual_vocab = tok.get_vocab_size()
        model_json = json.loads(tok.to_str())["model"]
        merges = len(model_json.get("merges", []))

        val_domain_stats = {
            name: benchmark_tokenizer(tok, docs) for name, docs in val_pools.items()
        }
        domain_bpt = {
            name: float(stats["bytes_per_token"]) for name, stats in val_domain_stats.items()
        }
        lv_val_stats = benchmark_tokenizer(tok, lv_val_texts)
        lv_val_bpt = compute_weighted_bpt(
            domain_bpt,
            {"lv_fineweb2": 6.0 / 7.0, "lv_wikipedia": 1.0 / 7.0},
        )
        weighted_bpt = compute_weighted_bpt(domain_bpt, PRETRAIN_TARGET_BYTE_WEIGHTS)
        tokens_per_gb = 1_000_000_000.0 / weighted_bpt
        val_rt_min = min(
            float(stats["roundtrip_exact_rate"]) for stats in val_domain_stats.values()
        )
        vocab_util = measure_vocab_utilization(tok, all_val_texts)
        train_unused = measure_train_unused_tokens(tok, train_texts)

        p_lv = benchmark_tokenizer(tok, probe_lv)
        p_en = benchmark_tokenizer(tok, PROBES["en_reasoning"])
        p_code = benchmark_tokenizer(tok, PROBES["code_python"])

        id_map, num_canon = build_engram_canonical_map(tok)
        engram_red_pct = (
            (1.0 - num_canon / float(actual_vocab)) * 100.0 if actual_vocab > 0 else 0.0
        )
        minimal_pairs_ok = verify_engram_minimal_pairs(tok, id_map)
        engram_ctx = probe_engram_context_consistency(tok, id_map)
        hygiene = audit_vocab_hygiene(tok)

        edge_probes: dict[str, Any] = {}
        for key, text in CODE_AND_LV_EDGE_PROBES.items():
            enc = tok.encode(text, add_special_tokens=False)
            pieces = [tok.decode([tid], skip_special_tokens=False) for tid in enc.ids]
            edge_probes[key] = {"tokens": len(enc.ids), "pieces": pieces}

        lv_splits = []
        for sent in LV_PROBE_SENTENCES:
            enc = tok.encode(sent, add_special_tokens=False)
            pieces = [tok.decode([tid], skip_special_tokens=False) for tid in enc.ids]
            lv_splits.append({"tokens": len(enc.ids), "pieces": pieces})
        code_enc = tok.encode(code_line, add_special_tokens=False)
        code_pieces = [tok.decode([tid], skip_special_tokens=False) for tid in code_enc.ids]

        tied_emb_m = (actual_vocab * 1024) / 1e6
        run_record: dict[str, Any] = {
            "variant_id": variant.variant_id,
            "model_type": variant.model_type,
            "pattern_name": variant.pattern_name,
            "target_vocab": variant.vocab_size,
            "actual_vocab": actual_vocab,
            "min_frequency": variant.min_frequency,
            "max_token_length": variant.max_token_length,
            "num_special_tokens": len(variant.special_tokens),
            "merges": merges,
            "train_seconds": round(train_s, 3),
            "val": {
                "lv_fw2_bpt": round(domain_bpt["lv_fineweb2"], 4),
                "lv_wiki_bpt": round(domain_bpt["lv_wikipedia"], 4),
                "lv_bpt_weighted": round(lv_val_bpt, 4),
                "lv_fertility": round(float(lv_val_stats["fertility"]), 4),
                "en_bpt": round(domain_bpt["en_fineweb_edu"], 4),
                "code_bpt": round(domain_bpt["code_python"], 4),
                "weighted_bpt": round(weighted_bpt, 4),
                "tokens_per_gb": round(tokens_per_gb, 0),
                "roundtrip_min": round(val_rt_min, 6),
                "vocab_utilization": round(vocab_util, 4),
                "train_unused_tokens": train_unused,
            },
            "probes": {
                "lv_fertility": round(float(p_lv["fertility"]), 4),
                "lv_bpt": round(float(p_lv["bytes_per_token"]), 4),
                "en_bpt": round(float(p_en["bytes_per_token"]), 4),
                "code_bpt": round(float(p_code["bytes_per_token"]), 4),
                "lv_roundtrip": round(float(p_lv["roundtrip_exact_rate"]), 6),
            },
            "hygiene": hygiene,
            "engram": {
                "canonical_ids": num_canon,
                "reduction_pct": round(engram_red_pct, 2),
                "minimal_pairs_ok": minimal_pairs_ok,
                **engram_ctx,
            },
            "systems": {
                "tied_emb_m_d1024": round(tied_emb_m, 2),
                "untied_emb_m_d1024": round(2.0 * tied_emb_m, 2),
                "shard_dtype": "uint16" if actual_vocab <= 65_536 else "uint32",
            },
            "qualitative": {
                "edge_probes": edge_probes,
                "lv_probe_sentences": lv_splits,
                "code_line": {"tokens": len(code_enc.ids), "pieces": code_pieces},
            },
        }
        runs.append(run_record)
        print(
            f"[v2] {variant.variant_id:20s} | vocab={actual_vocab:5d} | "
            f"W-B/T={weighted_bpt:.3f} | LV-Fert={lv_val_stats['fertility']:.3f} | "
            f"PunctW={hygiene['punct_attached_words']:4d} | Sp>4={hygiene['multi_space_gt4']:2d} | "
            f"Div>20={hygiene['divider_gt20']:2d} | Unused={train_unused:5d} | "
            f"EngramCtx=({engram_ctx['self_context_consistent']},{engram_ctx['gada_context_consistent']}) | "
            f"RT={val_rt_min:.4f} | MP={minimal_pairs_ok} | {train_s:.1f}s"
        )

    payload = {
        "mix": "lv70_en20_code10",
        "train_mb": train_mb,
        "sample_stats": sample_stats,
        "pretrain_target_byte_weights": PRETRAIN_TARGET_BYTE_WEIGHTS,
        "runs": runs,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    _print_v2_tables(runs)
    return payload


def _print_v2_tables(runs: Sequence[Mapping[str, Any]]) -> None:
    print("\n### 1. Held-Out Compression & Utilization (2,000 docs = 500/source)")
    print(
        "| Variant | Vocab | LV-FW2 B/T | LV-Wiki B/T | LV Fert | EN B/T | Code B/T | "
        "Weighted B/T | Val Util | Train Unused | RT | Time |"
    )
    print(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: |"
    )
    for r in runs:
        v = r["val"]
        print(
            f"| {r['variant_id']} | {r['actual_vocab']:,} | {v['lv_fw2_bpt']:.3f} | "
            f"{v['lv_wiki_bpt']:.3f} | {v['lv_fertility']:.3f} | {v['en_bpt']:.3f} | "
            f"{v['code_bpt']:.3f} | **{v['weighted_bpt']:.3f}** | "
            f"{v['vocab_utilization'] * 100:.1f}% | {v['train_unused_tokens']:,} | "
            f"{v['roundtrip_min']:.4f} | {r['train_seconds']:.1f}s |"
        )

    print("\n### 2. Vocabulary Hygiene & Engram Integrity")
    print(
        "| Variant | PunctWords | Sp>4 (Max) | Div>20 | Punct>8 | LV>=16B | "
        "PartialUTF8 | NonLatin | Engram IDs (-%) | Ctx(self,gada) | MP |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
    for r in runs:
        h = r["hygiene"]
        e = r["engram"]
        ctx = f"{e['self_context_consistent']}/{e['gada_context_consistent']}"
        print(
            f"| {r['variant_id']} | {h['punct_attached_words']:,} | "
            f"{h['multi_space_gt4']} ({h['max_space_len']}) | {h['divider_gt20']} | "
            f"{h['repeated_punct_gt8']} | {h['long_alpha_ge16b']} | {h['partial_utf8']} | "
            f"{h['non_latin_script']} | {e['canonical_ids']:,} (-{e['reduction_pct']:.1f}%) | "
            f"{ctx} | {e['minimal_pairs_ok']} |"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="EXP-002b/002c: Ablate pre-tokenizer regexes, hygiene guards, and indent caps."
    )
    parser.add_argument(
        "--experiment",
        choices=("exp002b", "exp002c"),
        default="exp002b",
        help="Ablation suite to execute.",
    )
    parser.add_argument(
        "--pool-dir",
        default="data/ablation_pool",
        help="Directory containing cached train/val JSONL pools.",
    )
    parser.add_argument(
        "--train-mb",
        type=float,
        default=40.0,
        help="Exact UTF-8 megabytes sampled from lv70_en20_code10.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Path to write full JSON results (defaults to exp002b_results.json or exp002c_results.json).",
    )
    args = parser.parse_args(argv)

    variants = EXP002C_VARIANTS if args.experiment == "exp002c" else DEFAULT_VARIANTS
    output_json = (
        Path(args.output_json)
        if args.output_json is not None
        else Path(args.pool_dir) / f"{args.experiment}_results.json"
    )

    run_v2_ablation(
        pool_dir=Path(args.pool_dir),
        variants=variants,
        train_mb=args.train_mb,
        output_json=output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
