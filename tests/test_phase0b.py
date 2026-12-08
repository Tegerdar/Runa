"""Offline CPU unit tests for Phase 0B data pipeline, hygiene, decontamination, and mixing."""

from __future__ import annotations

import json
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from runa.data.build_domain_shards import build_domain_shards
from runa.data.decontaminate import Decontaminator
from runa.data.hygiene import LatvianHygieneConfig, passes_latvian_hygiene
from runa.data.quality_scorer import parse_rubric_score
from runa.data.shards import (
    DomainPoolSpec,
    MultiDomainShardLoader,
    ShardWriter,
    load_mix_schedule,
    open_shard_tokens,
    read_shard_header,
    write_shard,
)
from runa.data.synthetic_lv import format_recipe_prompt, verify_synthetic_lv_output
from runa.data.tokenizer import SPECIAL_TOKENS, save_tokenizer, train_bpe_tokenizer


def test_shard_writer_bos_framing(tmp_path: Path) -> None:
    bos_dir = tmp_path / "with_bos"
    nobos_dir = tmp_path / "no_bos"

    w_bos = ShardWriter(bos_dir, "train", vocab_size=100, eos_id=1, bos_id=0, tokens_per_shard=64)
    w_bos.add_document([10, 11, 12], doc_bytes=12)
    w_bos.add_document([20, 21], doc_bytes=8)
    w_bos.close()

    w_nobos = ShardWriter(nobos_dir, "train", vocab_size=100, eos_id=1, tokens_per_shard=64)
    w_nobos.add_document([10, 11, 12], doc_bytes=12)
    w_nobos.close()

    assert list(open_shard_tokens(bos_dir / "train_00000.bin")) == [0, 10, 11, 12, 1, 0, 20, 21, 1]
    assert list(open_shard_tokens(nobos_dir / "train_00000.bin")) == [10, 11, 12, 1]


def test_multi_domain_loader_weights_epoch_cap_resume_and_ranks(tmp_path: Path) -> None:
    # Domain A: values in [0, 100), weight 0.75, uncapped
    # Domain B: values in [1000, 1100), weight 0.25, capped at max_epochs=1.0
    dom_a = tmp_path / "lv_web_hq"
    dom_b = tmp_path / "lv_wiki"
    dom_a.mkdir()
    dom_b.mkdir()

    # 33 tokens -> seq_len=4 gives 8 windows global
    write_shard(dom_a / "train_00000.bin", np.arange(0, 33), 2000, 66, 1, eos_id=1)
    write_shard(dom_b / "train_00000.bin", np.arange(1000, 1033), 2000, 66, 1, eos_id=1)

    specs = [
        DomainPoolSpec(name="lv_web_hq", shard_paths=(dom_a / "train_00000.bin",), weight=0.75),
        DomainPoolSpec(
            name="lv_wiki",
            shard_paths=(dom_b / "train_00000.bin",),
            weight=0.25,
            max_epochs=1.0,
        ),
    ]

    # Single rank: verify exact 75/25 split over first 16 steps, then lv_wiki stops at 8 windows.
    loader = MultiDomainShardLoader(specs, seq_len=4, seed=42, rank=0, world_size=1)
    first_32 = list(islice(loader, 32))
    a_first16 = sum(1 for x, _ in first_32[:16] if int(x[0]) < 100)
    b_first16 = sum(1 for x, _ in first_32[:16] if int(x[0]) >= 1000)
    assert a_first16 == 12
    assert b_first16 == 4

    b_after = sum(1 for x, _ in first_32[16:] if int(x[0]) >= 1000)
    # 8 total windows in lv_wiki: 4 emitted in first 16, only 4 remaining in steps 16..31.
    assert b_after == 4

    # Checkpoint resume mid-stream must match uninterrupted continuation bit-for-bit.
    ref_loader = MultiDomainShardLoader(specs, seq_len=4, seed=42, rank=0, world_size=1)
    ref_seq = list(islice(ref_loader, 24))

    loader_a = MultiDomainShardLoader(specs, seq_len=4, seed=42, rank=0, world_size=1)
    part1 = list(islice(loader_a, 10))
    ckpt = loader_a.state_dict()

    loader_b = MultiDomainShardLoader(specs, seq_len=4, seed=42, rank=0, world_size=1)
    loader_b.load_state_dict(ckpt)
    part2 = list(islice(loader_b, 14))

    assert len(part1) + len(part2) == 24
    for (x1, y1), (x2, y2) in zip(ref_seq, part1 + part2, strict=True):
        assert np.array_equal(x1, x2) and np.array_equal(y1, y2)

    # Disjoint multi-rank partitioning across world_size=4 for 1 epoch of each domain.
    capped_specs = [
        DomainPoolSpec("lv_web_hq", (dom_a / "train_00000.bin",), 0.75, max_epochs=1.0),
        DomainPoolSpec("lv_wiki", (dom_b / "train_00000.bin",), 0.25, max_epochs=1.0),
    ]
    seen_windows: list[tuple[int, ...]] = []
    for r in range(4):
        rl = MultiDomainShardLoader(capped_specs, seq_len=4, seed=42, rank=r, world_size=4)
        for x, _ in rl:
            seen_windows.append(tuple(x.tolist()))
    assert len(seen_windows) == 16  # 8 + 8 global windows
    assert len(set(seen_windows)) == 16


def test_load_mix_schedules(tmp_path: Path) -> None:
    needed_dirs = [
        "lv_web_mid",
        "lv_web_hq",
        "lv_wiki",
        "lv_opus",
        "lv_synth_textbook",
        "lv_synth_stem_code",
        "lv_synth_qa",
        "en_edu",
        "en_dclm",
        "code",
    ]
    for name in needed_dirs:
        sub = tmp_path / name
        sub.mkdir()
        write_shard(sub / "train_00000.bin", np.arange(0, 17), 100, 34, 1, eos_id=1)

    stable = load_mix_schedule("configs/schedules/stable_70_20_10.yaml", tmp_path)
    cooldown = load_mix_schedule("configs/schedules/cooldown_hq.yaml", tmp_path)
    assert sum(d.weight for d in stable) == pytest.approx(1.0)
    assert sum(d.weight for d in cooldown) == pytest.approx(1.0)
    wiki_spec = next(d for d in cooldown if d.name == "lv_wiki")
    assert wiki_spec.max_epochs == pytest.approx(3.0)


def test_latvian_hygiene_filters_diacritics_and_repetition() -> None:
    cfg = LatvianHygieneConfig()
    good = (
        "Šodien Rīgā un visā Latvijā pētnieki pārbauda jaunus valodas modeļus ar bagātīgu "
        "latviešu vārdu krājumu, locījumiem un precīzām diakritiskajām zīmēm ikdienas tekstos."
    )
    assert passes_latvian_hygiene(good, cfg=cfg, lid_score=0.95) == (True, "ok")
    assert passes_latvian_hygiene("Pārāk īss.", cfg=cfg) == (False, "too_short")
    assert passes_latvian_hygiene(good, cfg=cfg, lid_score=0.30) == (False, "low_lid")

    ascii_broken = (
        "Sodien Riga un visa Latvija petnieki parbauda jaunus valodas modelus ar bagatigu "
        "latviesu vardu krajumu, locijumiem un precizam diakritiskajam zimem ikdienas tekstos."
    )
    assert passes_latvian_hygiene(ascii_broken, cfg=cfg) == (False, "low_lv_diacritics")

    dup_lines = "\n".join([good] * 4)
    assert passes_latvian_hygiene(dup_lines, cfg=cfg) == (False, "dup_lines")

    ngram_spam = (
        "Šodien Rīgā un Latvijā strādā pētnieki pie jauniem modeļiem un datiem. "
        + " ".join(["ābols bumbieris ķirsis plūme zemeņu"] * 8)
    )
    assert passes_latvian_hygiene(ngram_spam, cfg=cfg) == (False, "ngram_repetition")


def test_decontamination_13gram_preserves_diacritics() -> None:
    decontam = Decontaminator(n=13)
    bench_sent = (
        "Šodien Rīgā pie Daugavas krasta zaļā māja stāv jau vairāk nekā simts gadus."
    )
    decontam.add_reference_texts([bench_sent])

    # Matches across case, punctuation, and NFD decomposition.
    nfd_match = (
        "Ievads! ŠODIEN RĪGĀ PIE DAUGAVAS KRASTA ZAĻĀ ma\u0304ja "
        "STĀV JAU VAIRĀK NEKĀ SIMTS GADUS. Beigas."
    )
    assert decontam.is_contaminated(nfd_match) is True

    # Diacritic minimal pair ('māja' -> 'maja') must NOT falsely collide.
    plain_pair = (
        "Šodien Rīgā pie Daugavas krasta zaļā maja stāv jau vairāk nekā simts gadus."
    )
    assert decontam.is_contaminated(plain_pair) is False

    clean_docs, dropped = decontam.filter_documents([nfd_match, plain_pair])
    assert dropped == 1
    assert clean_docs == [plain_pair]


def test_quality_rubric_parser_and_synthetic_helpers() -> None:
    assert parse_rubric_score("4") == 4
    assert parse_rubric_score("Score: 5/5\nGreat prose.") == 5
    assert parse_rubric_score("Rating: 0") == 0
    assert parse_rubric_score("Score: 9") is None
    assert parse_rubric_score("") is None

    for recipe in ("lv_synth_textbook", "lv_synth_stem_code", "lv_synth_qa"):
        prompt = format_recipe_prompt(recipe, "Paraugs par āboliem un Rīgu.")
        assert "Paraugs par āboliem un Rīgu." in prompt

    valid_lv = (
        "Šajā nodaļā apskatīsim, kā mūsdienu valodas modeļi apstrādā latviešu valodas "
        "locījumus un kāpēc precīzas garumzīmes un mīkstinājuma zīmes ir būtiskas nozīmei."
    )
    assert verify_synthetic_lv_output(valid_lv) == (True, "ok")
    assert verify_synthetic_lv_output("Es nevaru izpildīt šo pieprasījumu.") == (False, "refusal")
    assert verify_synthetic_lv_output(
        "Saja nodala apskatisim ka valodas modeli apstrada latviesu valodu un gramatiku bez zimem "
        "un pareizrakstibas noteikumiem ikdiena."
    ) == (False, "low_lv_diacritics")


def test_build_domain_shards_end_to_end(tmp_path: Path) -> None:
    corpus = [
        "Šodien Rīgā spīd saule un zaļā māja pie ezera ir klusa un skaista.",
        "Latviešu alfabētā ir vienpadsmit diakritiskās zīmes: ā č ē ģ ī ķ ļ ņ š ū ž.",
    ] * 20
    tok = train_bpe_tokenizer(corpus, vocab_size=512, min_frequency=2, special_tokens=SPECIAL_TOKENS)
    tok_path = save_tokenizer(tok, tmp_path / "tok.json")

    jsonl_path = tmp_path / "lv_web_hq.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        # 30 normal docs + 2 long docs so both val and val_long8k get populated.
        for i in range(40):
            text = f"Dokuments {i}: " + "Šodien Rīgā zaļā māja un zāle aug pie ezera. " * (
                30 if i < 10 else 2
            )
            handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    shards_root = tmp_path / "shards"
    manifest = build_domain_shards(
        domain="lv_web_hq",
        input_paths=[jsonl_path],
        tokenizer_path=tok_path,
        output_dir=shards_root,
        tokens_per_shard=10_000,
        val_ratio=0.25,
        long_ctx_min_tokens=150,
        add_bos=True,
        seed=42,
    )

    assert manifest["bos_id"] == tok.token_to_id("<|bos|>")
    assert manifest["eos_id"] == tok.token_to_id("<|eos|>")
    assert manifest["train"]["total_tokens"] > 0
    assert manifest["val"]["total_tokens"] > 0
    assert manifest["val_long8k"]["total_tokens"] > 0
    assert (shards_root / "lv_web_hq" / "manifest.json").exists()

    train_shard = shards_root / "lv_web_hq" / "train_00000.bin"
    hdr = read_shard_header(train_shard)
    arr = open_shard_tokens(train_shard)
    assert hdr.num_tokens == arr.size
    assert int(arr[0]) == manifest["bos_id"]
    assert int(arr[-1]) == manifest["eos_id"]
