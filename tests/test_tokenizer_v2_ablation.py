"""Offline CPU tests for EXP-002b regexes, hygiene audit, and v2 ablation helpers."""

from __future__ import annotations

from tokenizers import Regex, pre_tokenizers

from runa.data.ablate_tokenizer_v2 import (
    EXP002C_VARIANTS,
    R1_O200K_PATTERN,
    R2_CLEAN_PATTERN,
    SPECIAL_TOKENS_64,
    TokenizerVariant,
    audit_vocab_hygiene,
    make_r2_pattern,
    measure_train_unused_tokens,
    probe_engram_context_consistency,
    train_variant_tokenizer,
)
from runa.data.tokenizer import SPECIAL_TOKENS, build_engram_canonical_map

SYNTHETIC_CORPUS = [
    (
        "Šodien Rīgā un visā Latvijā 2026.gada māja (RTU) un transportlīdzekļiem. "
        "ĀČĒĢĪĶĻŅŠŪŽ un āčēģīķļņšūž."
    ),
    "    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:",
    "        hiddenStates = self.rotaryEmbedding(queryStates, keyStates)",
    "################################################################",
    "                    return self.gada_value",
    "māja mājas mājai māju mājā mājām mājās (self) .self 2026.gada gada",
] * 16


def test_pretokenizer_patterns_lossless_and_clean() -> None:
    samples = [
        "Šodien Rīgā 2026.gada māja (RTU)!",
        "    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:",
        "        hiddenStates = self.rotaryEmbedding(queryStates, keyStates)",
        "################################################################",
        "                    \n\n\n\n",
        "\t\treturn x_1 + y_2",
        '{"role": "assistant", "content": "Labdien!"}',
    ]

    for pattern in (R1_O200K_PATTERN, R2_CLEAN_PATTERN):
        pt = pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False)
        for text in samples:
            chunks = [piece for piece, _ in pt.pre_tokenize_str(text)]
            assert "".join(chunks) == text

    r2_pt = pre_tokenizers.Split(Regex(R2_CLEAN_PATTERN), behavior="isolated", invert=False)
    fwd_chunks = [p for p, _ in r2_pt.pre_tokenize_str(samples[1])]
    assert "(self" not in fwd_chunks
    assert "self" in fwd_chunks
    assert ".Tensor" not in fwd_chunks
    assert "Tensor" in fwd_chunks

    camel_chunks = [p for p, _ in r2_pt.pre_tokenize_str(samples[2])]
    assert "States" in camel_chunks
    assert "Embedding" in camel_chunks

    div_chunks = [p for p, _ in r2_pt.pre_tokenize_str(samples[3])]
    assert all(len(c) <= 4 for c in div_chunks)


def test_special_tokens_64_layout() -> None:
    assert len(SPECIAL_TOKENS_64) == 64
    assert len(set(SPECIAL_TOKENS_64)) == 64
    assert SPECIAL_TOKENS_64[: len(SPECIAL_TOKENS)] == SPECIAL_TOKENS
    assert SPECIAL_TOKENS_64[0] == "<|bos|>"
    assert SPECIAL_TOKENS_64[1] == "<|eos|>"
    assert "<|unk|>" in SPECIAL_TOKENS_64
    assert "<|think|>" in SPECIAL_TOKENS_64
    assert "<|tool_call|>" in SPECIAL_TOKENS_64


def test_hygiene_audit_unused_and_engram_context_on_bpe_and_unigram() -> None:
    for model_type in ("bpe", "unigram"):
        variant = TokenizerVariant(
            variant_id=f"test_{model_type}",
            model_type=model_type,
            pattern_name="R2",
            pattern=R2_CLEAN_PATTERN,
            vocab_size=600,
            min_frequency=2,
            max_token_length=24,
            special_tokens=SPECIAL_TOKENS_64,
        )
        tok = train_variant_tokenizer(SYNTHETIC_CORPUS, variant)
        assert tok.get_vocab_size() <= 600

        hygiene = audit_vocab_hygiene(tok)
        assert hygiene["punct_attached_words"] == 0
        assert hygiene["multi_space_gt4"] == 0
        assert hygiene["divider_gt20"] == 0
        assert hygiene["max_space_len"] <= 4

        unused = measure_train_unused_tokens(tok, SYNTHETIC_CORPUS)
        assert unused >= 0

        id_map, _ = build_engram_canonical_map(tok)
        ctx = probe_engram_context_consistency(tok, id_map)
        assert isinstance(ctx["self_context_consistent"], bool)
        assert isinstance(ctx["gada_context_consistent"], bool)


def test_make_r2_pattern_indent_caps_and_exp002c_variants() -> None:
    assert make_r2_pattern(4) == R2_CLEAN_PATTERN

    nested = (
        "Šodien Rīgā\n"
        "    if x > 0:\n"
        "        for i in range(x):\n"
        "            if i % 2 == 0:\n"
        "                return i\n"
        "                                end\n"
    )
    for cap in (4, 8, 12, 16):
        pt = pre_tokenizers.Split(Regex(make_r2_pattern(cap)), behavior="isolated", invert=False)
        chunks = [piece for piece, _ in pt.pre_tokenize_str(nested)]
        assert "".join(chunks) == nested
        pure_space_chunks = [c for c in chunks if c and set(c) == {" "}]
        assert pure_space_chunks
        assert all(len(c) <= cap for c in pure_space_chunks)

    ids = [v.variant_id for v in EXP002C_VARIANTS]
    assert ids == [
        "R2_sp4_49k",
        "R2_sp8_49k",
        "R2_sp12_49k",
        "R2_sp16_49k",
        "R2_sp12_65k",
    ]
    assert all(v.special_tokens == SPECIAL_TOKENS_64 for v in EXP002C_VARIANTS)
