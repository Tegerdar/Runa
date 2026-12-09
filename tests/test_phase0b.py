"""Offline CPU unit tests for Phase 0B data pipeline, hygiene, decontamination, and mixing."""

from __future__ import annotations

import json
import sys
import types
import urllib.request
from itertools import islice
from pathlib import Path
from typing import Any, Self

import numpy as np
import pytest
import yaml

from runa.data.build_domain_shards import build_domain_shards
from runa.data.decontaminate import Decontaminator
from runa.data.decontaminate import main as decontaminate_main
from runa.data.dedup_datatrove import (
    LV_STOP_WORDS,
    _resolve_pooled_input_dir,
    build_dedup_stages,
    stage_task_counts,
)
from runa.data.hygiene import LatvianHygieneConfig, passes_latvian_hygiene
from runa.data.hygiene import main as hygiene_main
from runa.data.quality_scorer import compute_scorer_metrics, parse_rubric_score
from runa.data.shards import (
    DomainPoolSpec,
    MultiDomainShardLoader,
    ShardWriter,
    load_mix_schedule,
    open_shard_tokens,
    read_shard_header,
    write_shard,
)
from runa.data.stage_sources import (
    extract_source_record,
    iter_records,
    write_parquet_shards,
)
from runa.data.synthetic_lv import (
    _call_vllm_generate_meta,
    english_prose_ratio,
    format_recipe_prompt,
    strip_assistant_preamble,
    verify_synthetic_lv_output,
)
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


def test_extract_source_record_variants() -> None:
    plain = extract_source_record(
        {"text": "  Šodien Rīgā līst lietus.  ", "url": "https://example.lv", "lid_score": 0.92},
        text_field="text",
        source_name="lv_fineweb2",
        doc_idx=7,
    )
    assert plain == {
        "id": "lv_fineweb2:7",
        "text": "Šodien Rīgā līst lietus.",
        "source": "lv_fineweb2",
        "url": "https://example.lv",
        "lid_score": 0.92,
    }

    hplt = extract_source_record(
        {"text": "Latvijas daba ir skaista.", "language_score": 0.88},
        text_field="text",
        source_name="lv_hplt2",
        doc_idx=1,
    )
    assert hplt is not None and hplt["lid_score"] == pytest.approx(0.88)

    opus = extract_source_record(
        {"translation": {"en": "Good morning", "lv": "Labrīt"}},
        text_field="translation",
        source_name="lv_opus",
        doc_idx=3,
    )
    assert opus is not None and opus["text"] == "EN: Good morning\nLV: Labrīt"
    assert opus["lid_score"] is None

    assert (
        extract_source_record({"text": "   "}, text_field="text", source_name="x", doc_idx=0)
        is None
    )
    assert (
        extract_source_record(
            {"translation": {"en": "Hello", "lv": ""}},
            text_field="translation",
            source_name="lv_opus",
            doc_idx=0,
        )
        is None
    )


def test_write_parquet_shards_and_iter_records_sharding(tmp_path: Path) -> None:
    records = [
        {"id": f"src:{i}", "text": f"Teksts {i} Rīgā", "source": "src", "url": "", "lid_score": 0.9}
        for i in range(7)
    ]
    pq_dir = tmp_path / "staged"
    meta = write_parquet_shards(records, pq_dir, rows_per_file=2)
    assert meta["docs"] == 7
    assert len(meta["files"]) == 4
    assert (pq_dir / "stage_meta.json").exists()

    # Single parquet file + single JSONL file reads.
    first_pq = list(iter_records(pq_dir / "part_00000.parquet"))
    assert [r["id"] for r in first_pq] == ["src:0", "src:1"]

    jsonl_path = tmp_path / "single.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    jsonl_w0 = list(iter_records(jsonl_path, worker_id=0, num_workers=2))
    jsonl_w1 = list(iter_records(jsonl_path, worker_id=1, num_workers=2))
    assert [r["id"] for r in jsonl_w0] == ["src:0", "src:2", "src:4", "src:6"]
    assert [r["id"] for r in jsonl_w1] == ["src:1", "src:3", "src:5"]

    # Directory reads sharded across 3 workers form a disjoint complete union.
    dir_workers = [list(iter_records(pq_dir, worker_id=w, num_workers=3)) for w in range(3)]
    seen_ids = [r["id"] for batch in dir_workers for r in batch]
    assert len(seen_ids) == 7
    assert set(seen_ids) == {f"src:{i}" for i in range(7)}


def test_hygiene_and_decontam_cli_over_parquet_dir(tmp_path: Path) -> None:
    good_a = (
        "Šodien Rīgā un visā Latvijā pētnieki pārbauda jaunus valodas modeļus ar bagātīgu "
        "latviešu vārdu krājumu, locījumiem un precīzām diakritiskajām zīmēm ikdienas tekstos."
    )
    good_b = (
        "Latvijas Universitātes un Rīgas Tehniskās universitātes zinātnieki izstrādā atvērtus "
        "datorlingvistikas rīkus, kas palīdz apstrādāt plašus latviešu valodas korpusus."
    )
    bench_doc = (
        "Šis kontroljautājums pārbauda valodas izpratni par Daugavas tiltiem un Rīgas "
        "arhitektūru deviņpadsmitajā gadsimtā dažādos vēsturiskos avotos un hronikās."
    )
    bad_ascii = (
        "Sodien Riga un visa Latvija petnieki parbauda jaunus valodas modelus ar bagatigu "
        "latviesu vardu krajumu un pareizrakstibas noteikumiem ikdienas darba."
    )

    dedup_dir = tmp_path / "lv_dedup"
    write_parquet_shards(
        [
            {"id": "0", "text": good_a, "source": "s", "url": "", "lid_score": 0.95},
            {"id": "1", "text": bad_ascii, "source": "s", "url": "", "lid_score": 0.95},
            {"id": "2", "text": good_b, "source": "s", "url": "", "lid_score": 0.95},
            {"id": "3", "text": bench_doc, "source": "s", "url": "", "lid_score": 0.95},
        ],
        dedup_dir,
        rows_per_file=2,
    )

    ref_jsonl = tmp_path / "ref_holdout.jsonl"
    ref_jsonl.write_text(json.dumps({"text": bench_doc}, ensure_ascii=False) + "\n", encoding="utf-8")

    kept_texts: list[str] = []
    for worker_id in range(2):
        hyg_out = tmp_path / f"hyg_{worker_id}.jsonl"
        clean_out = tmp_path / f"clean_{worker_id}.jsonl"
        assert (
            hygiene_main(
                [
                    "--input",
                    str(dedup_dir),
                    "--output",
                    str(hyg_out),
                    "--worker-id",
                    str(worker_id),
                    "--num-workers",
                    "2",
                ]
            )
            == 0
        )
        assert (
            decontaminate_main(
                [
                    "--input",
                    str(hyg_out),
                    "--output",
                    str(clean_out),
                    "--ref-jsonl",
                    str(ref_jsonl),
                ]
            )
            == 0
        )
        for line in clean_out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                kept_texts.append(json.loads(line)["text"])

    assert set(kept_texts) == {good_a, good_b}


def test_dedup_pooled_input_dir_and_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dir_a = tmp_path / "fineweb2"
    dir_b = tmp_path / "hplt2"
    dir_a.mkdir()
    dir_b.mkdir()
    work_dir = tmp_path / "work"

    assert _resolve_pooled_input_dir([str(dir_a)], str(work_dir)) == str(dir_a)

    pooled = Path(_resolve_pooled_input_dir([str(dir_a), str(dir_b)], str(work_dir)))
    assert pooled == work_dir / "pooled_inputs"
    links = sorted(pooled.iterdir())
    assert [p.name for p in links] == ["00_fineweb2", "01_hplt2"]
    assert links[0].resolve() == dir_a.resolve()
    assert links[1].resolve() == dir_b.resolve()

    class _StubStep:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    fake_dedup = types.ModuleType("datatrove.pipeline.dedup")
    fake_dedup.MinhashDedupBuckets = _StubStep  # type: ignore[attr-defined]
    fake_dedup.MinhashDedupCluster = _StubStep  # type: ignore[attr-defined]
    fake_dedup.MinhashDedupFilter = _StubStep  # type: ignore[attr-defined]
    fake_dedup.MinhashDedupSignature = _StubStep  # type: ignore[attr-defined]

    fake_minhash = types.ModuleType("datatrove.pipeline.dedup.minhash")
    fake_minhash.MinhashConfig = _StubStep  # type: ignore[attr-defined]

    fake_filters = types.ModuleType("datatrove.pipeline.filters")
    fake_filters.GopherQualityFilter = _StubStep  # type: ignore[attr-defined]
    fake_filters.GopherRepetitionFilter = _StubStep  # type: ignore[attr-defined]

    fake_readers = types.ModuleType("datatrove.pipeline.readers")
    fake_readers.ParquetReader = _StubStep  # type: ignore[attr-defined]

    fake_writers = types.ModuleType("datatrove.pipeline.writers")
    fake_writers.ParquetWriter = _StubStep  # type: ignore[attr-defined]

    for mod_name, mod in (
        ("datatrove", types.ModuleType("datatrove")),
        ("datatrove.pipeline", types.ModuleType("datatrove.pipeline")),
        ("datatrove.pipeline.dedup", fake_dedup),
        ("datatrove.pipeline.dedup.minhash", fake_minhash),
        ("datatrove.pipeline.filters", fake_filters),
        ("datatrove.pipeline.readers", fake_readers),
        ("datatrove.pipeline.writers", fake_writers),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    stages = build_dedup_stages(
        input_parquet_dirs=[str(dir_a), str(dir_b)],
        work_dir=str(work_dir),
        output_dir=str(tmp_path / "out"),
    )
    assert len(stages) == 4
    assert stages[0][0].kwargs == {
        "data_folder": str(pooled),
        "glob_pattern": "**/*.parquet",
    }
    assert stages[3][0].kwargs == {
        "data_folder": str(pooled),
        "glob_pattern": "**/*.parquet",
    }
    assert stages[3][3].kwargs["stop_words"] == LV_STOP_WORDS
    assert stages[3][3].kwargs["min_stop_words"] == 2


def test_phase0b_pipeline_yaml_hplt2_config() -> None:
    cfg = yaml.safe_load(Path("configs/phase0b_pipeline.yaml").read_text(encoding="utf-8"))
    hplt2 = next(s for s in cfg["sources"]["latvian_web"] if s["name"] == "lv_hplt2")
    assert hplt2["hf_name"] == "lvs_Latn"


def test_stage_task_counts_invariants() -> None:
    assert [stage_task_counts(i, 8, 8, 14) for i in (1, 2, 3, 4)] == [
        (8, 8),
        (14, 8),
        (1, 1),
        (8, 8),
    ]
    assert [stage_task_counts(i, 32, 32, 14) for i in (1, 2, 3, 4)] == [
        (32, 32),
        (28, 28),
        (1, 1),
        (32, 32),
    ]


def test_hygiene_reads_nested_metadata_lid_score(tmp_path: Path) -> None:
    good = (
        "Šodien Rīgā un visā Latvijā pētnieki pārbauda jaunus valodas modeļus ar bagātīgu "
        "latviešu vārdu krājumu, locījumiem un precīzām diakritiskajām zīmēm ikdienas tekstos."
    )
    in_path = tmp_path / "datatrove_out.jsonl"
    out_path = tmp_path / "hyg.jsonl"
    in_path.write_text(
        "\n".join(
            [
                json.dumps({"text": good, "metadata": {"lid_score": 0.91}}, ensure_ascii=False),
                json.dumps({"text": good, "metadata": {"lid_score": 0.25}}, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert hygiene_main(["--input", str(in_path), "--output", str(out_path)]) == 0
    lines = [line for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["metadata"]["lid_score"] == pytest.approx(0.91)


def test_english_prose_ratio_ignores_code_blocks() -> None:
    lv_with_code = (
        "Šī funkcija aprēķina faktoriālu rekursīvi.\n"
        "```python\n"
        "def factorial(n):\n"
        "    if n <= 1:\n"
        "        return 1\n"
        "    return n * factorial(n - 1)\n"
        "```\n"
        "Izsaucot `for item in items and the result`, mainīgais `n` tiek samazināts."
    )
    assert english_prose_ratio(lv_with_code) < 0.02

    en_with_code = (
        "This function computes the factorial recursively and returns the result "
        "which can be used for testing.\n"
        "```python\n"
        "def factorial(n): return 1\n"
        "```\n"
        "When the argument is zero it will return one."
    )
    assert english_prose_ratio(en_with_code) > 0.15


def test_vllm_null_content_returns_empty_and_length_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "choices": [{"message": {"content": None}, "finish_reason": "length"}],
        "usage": {"completion_tokens": 1536},
    }

    class _FakeResp:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(payload).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=240: _FakeResp())
    content, comp_tokens, finish_reason = _call_vllm_generate_meta(
        endpoint="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen4-35B-A3B-FP8",
        prompt="test",
    )
    assert content == ""
    assert comp_tokens == 1536
    assert finish_reason == "length"
    assert verify_synthetic_lv_output(content) == (False, "empty")


def test_strip_assistant_preamble() -> None:
    chatter = (
        "Šeit ir detalizēts skaidrojums par tornādo veidošanos.\n\n---\n\n"
        "# Tornādo veidošanās\nSaturs turpinās latviešu valodā."
    )
    assert strip_assistant_preamble(chatter) == (
        "# Tornādo veidošanās\nSaturs turpinās latviešu valodā."
    )
    clean = "# Tornādo veidošanās\n\nŠodien apskatīsim atmosfēras procesus."
    assert strip_assistant_preamble(clean) == clean


def test_compute_scorer_metrics() -> None:
    perfect = compute_scorer_metrics([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0])
    assert perfect["mse"] == 0.0
    assert perfect["mae"] == 0.0
    assert perfect["pearson_r"] == 1.0
    assert perfect["spearman_rho"] == 1.0
    assert perfect["f1_mid"] == 1.0
    assert perfect["f1_hq"] == 1.0

    imperfect = compute_scorer_metrics([1.0, 2.0, 3.0, 4.0, 5.0], [1.5, 2.6, 2.9, 3.8, 4.9])
    assert 0.0 < imperfect["mse"] < 0.2
    assert 0.85 < imperfect["spearman_rho"] <= 1.0
    assert 0.5 <= imperfect["f1_mid"] <= 1.0
    assert 0.5 <= imperfect["f1_hq"] <= 1.0
