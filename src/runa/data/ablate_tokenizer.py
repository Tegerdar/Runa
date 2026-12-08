"""Controlled joint ablation over vocabulary size and byte-weighted data mixes."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from runa.data.eval_tokenizer import PROBES
from runa.data.sources import (
    Phase0Config,
    clean_text,
    iter_hf_source,
    load_phase0_config,
)
from runa.data.tokenizer import (
    benchmark_tokenizer,
    build_engram_canonical_map,
    canonicalize_token_lv,
    train_bpe_tokenizer,
)
from runa.data.train_tokenizer import LV_PROBE_SENTENCES

DEFAULT_VOCAB_SIZES: tuple[int, ...] = (32_768, 49_152, 65_536)

DEFAULT_MIXES: dict[str, dict[str, float]] = {
    "lv85_en10_code05": {
        "lv_fineweb2": 0.75,
        "lv_wikipedia": 0.10,
        "en_fineweb_edu": 0.10,
        "code_python": 0.05,
    },
    "lv70_en20_code10": {
        "lv_fineweb2": 0.60,
        "lv_wikipedia": 0.10,
        "en_fineweb_edu": 0.20,
        "code_python": 0.10,
    },
    "lv55_en23_code22": {
        "lv_fineweb2": 0.415,
        "lv_wikipedia": 0.135,
        "en_fineweb_edu": 0.23,
        "code_python": 0.22,
    },
    "lv50_en30_code20": {
        "lv_fineweb2": 0.40,
        "lv_wikipedia": 0.10,
        "en_fineweb_edu": 0.30,
        "code_python": 0.20,
    },
}

PRETRAIN_TARGET_BYTE_WEIGHTS: dict[str, float] = {
    "lv_fineweb2": 0.60,
    "lv_wikipedia": 0.10,
    "en_fineweb_edu": 0.20,
    "code_python": 0.10,
}

MINIMAL_PAIRS: tuple[tuple[str, str], ...] = (
    ("māja", "maja"),
    ("kā", "ka"),
    ("zāle", "zale"),
    ("šis", "sis"),
    ("lācis", "lacis"),
)


def sample_byte_mix(
    source_docs: Mapping[str, Sequence[str]],
    byte_weights: Mapping[str, float],
    total_bytes: int,
) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Sample documents from each source up to its exact UTF-8 byte budget."""
    if total_bytes <= 0:
        raise ValueError(f"total_bytes must be positive, got {total_bytes}.")

    combined: list[str] = []
    stats: dict[str, dict[str, int]] = {}

    for name, weight in byte_weights.items():
        if weight <= 0.0:
            stats[name] = {"docs": 0, "bytes": 0}
            continue
        if name not in source_docs:
            raise ValueError(f"Missing source pool {name!r}.")

        target_bytes = round(total_bytes * float(weight))
        acc_bytes = 0
        acc_docs = 0
        for doc in source_docs[name]:
            doc_bytes = len(doc.encode("utf-8"))
            combined.append(doc)
            acc_bytes += doc_bytes
            acc_docs += 1
            if acc_bytes >= target_bytes:
                break

        if acc_bytes < target_bytes:
            raise ValueError(
                f"Pool {name!r} exhausted at {acc_bytes:,} B < target {target_bytes:,} B."
            )
        stats[name] = {"docs": acc_docs, "bytes": acc_bytes}

    return combined, stats


def compute_weighted_bpt(
    domain_bpt: Mapping[str, float],
    target_weights: Mapping[str, float],
) -> float:
    """Compute exact aggregate bytes/token (harmonic mean) under target byte weights."""
    total_weight = 0.0
    weighted_inv_bpt = 0.0
    for name, weight in target_weights.items():
        if weight <= 0.0:
            continue
        bpt = float(domain_bpt[name])
        if bpt <= 0.0:
            raise ValueError(f"Domain bytes/token for {name!r} must be positive, got {bpt}.")
        total_weight += float(weight)
        weighted_inv_bpt += float(weight) / bpt
    if total_weight <= 0.0 or weighted_inv_bpt <= 0.0:
        raise ValueError("target_weights must sum to a positive value.")
    return total_weight / weighted_inv_bpt


def measure_vocab_utilization(tokenizer: Tokenizer, texts: Sequence[str]) -> float:
    """Return the fraction of vocab IDs observed at least once across `texts`."""
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size <= 0:
        return 0.0
    seen: set[int] = set()
    for text in texts:
        seen.update(tokenizer.encode(text, add_special_tokens=False).ids)
    return len(seen) / float(vocab_size)


def verify_engram_minimal_pairs(tokenizer: Tokenizer, id_map: np.ndarray) -> bool:
    """Verify diacritic minimal pairs stay disjoint in both string and vocab Engram IDs."""
    decoded_to_cids: dict[str, set[int]] = {}
    for tid in range(tokenizer.get_vocab_size()):
        dec = tokenizer.decode([tid], skip_special_tokens=False)
        decoded_to_cids.setdefault(dec, set()).add(int(id_map[tid]))

    for with_diacritic, plain in MINIMAL_PAIRS:
        if canonicalize_token_lv(with_diacritic) == canonicalize_token_lv(plain):
            return False
        a_cids = decoded_to_cids.get(with_diacritic, set()) | decoded_to_cids.get(
            " " + with_diacritic, set()
        )
        b_cids = decoded_to_cids.get(plain, set()) | decoded_to_cids.get(" " + plain, set())
        if a_cids and b_cids and not a_cids.isdisjoint(b_cids):
            return False
    return True


def _write_jsonl(path: Path, docs: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for text in docs:
            handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[str]:
    docs: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            docs.append(str(json.loads(line)["text"]))
    return docs


def fetch_source_pools(
    cfg: Phase0Config,
    pool_dir: Path,
    mixes: Mapping[str, Mapping[str, float]],
    train_mb: float,
    val_docs_per_source: int,
) -> dict[str, Any]:
    """Stream disjoint validation and training pools per source and cache as JSONL."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    total_train_bytes = round(train_mb * 1_000_000)
    meta: dict[str, Any] = {
        "train_mb": train_mb,
        "val_docs_per_source": val_docs_per_source,
        "sources": {},
    }

    for source in cfg.sources:
        max_weight = max(float(m.get(source.name, 0.0)) for m in mixes.values())
        required_bytes = round(total_train_bytes * max_weight * 1.05)

        val_docs: list[str] = []
        train_docs: list[str] = []
        val_bytes = 0
        train_bytes = 0

        for raw in iter_hf_source(source):
            cleaned = clean_text(raw, cfg.filtering)
            if cleaned is None:
                continue
            doc_bytes = len(cleaned.encode("utf-8"))
            if len(val_docs) < val_docs_per_source:
                val_docs.append(cleaned)
                val_bytes += doc_bytes
            else:
                train_docs.append(cleaned)
                train_bytes += doc_bytes
                if train_bytes >= required_bytes:
                    break

        if len(val_docs) < val_docs_per_source:
            raise RuntimeError(
                f"Source {source.name!r} yielded only {len(val_docs)} val docs "
                f"(needed {val_docs_per_source})."
            )
        if train_bytes < required_bytes:
            raise RuntimeError(
                f"Source {source.name!r} yielded only {train_bytes:,} train bytes "
                f"(needed {required_bytes:,})."
            )

        _write_jsonl(pool_dir / f"val_{source.name}.jsonl", val_docs)
        _write_jsonl(pool_dir / f"train_{source.name}.jsonl", train_docs)

        total_docs = len(val_docs) + len(train_docs)
        total_bytes = val_bytes + train_bytes
        meta["sources"][source.name] = {
            "val_docs": len(val_docs),
            "val_bytes": val_bytes,
            "train_docs": len(train_docs),
            "train_bytes": train_bytes,
            "required_train_bytes": required_bytes,
            "avg_bytes_per_doc": round(total_bytes / float(total_docs), 1),
        }
        print(
            f"[fetch] {source.name:15s} | val={len(val_docs)} ({val_bytes / 1e6:.2f} MB) | "
            f"train={len(train_docs)} ({train_bytes / 1e6:.2f} MB) | "
            f"avg={total_bytes / total_docs:,.0f} B/doc"
        )

    (pool_dir / "pool_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return meta


def run_ablation(
    cfg: Phase0Config,
    pool_dir: Path,
    vocab_sizes: Sequence[int],
    mixes: Mapping[str, Mapping[str, float]],
    train_mb: float,
    output_json: Path,
) -> dict[str, Any]:
    """Train and evaluate all (mix, vocab_size) combinations on cached pools."""
    pool_meta_path = pool_dir / "pool_meta.json"
    pool_meta = (
        json.loads(pool_meta_path.read_text(encoding="utf-8"))
        if pool_meta_path.exists()
        else {}
    )

    train_pools: dict[str, list[str]] = {}
    val_pools: dict[str, list[str]] = {}
    for source in cfg.sources:
        train_pools[source.name] = _read_jsonl(pool_dir / f"train_{source.name}.jsonl")
        val_pools[source.name] = _read_jsonl(pool_dir / f"val_{source.name}.jsonl")

    all_val_texts = [doc for docs in val_pools.values() for doc in docs]
    lv_val_texts = val_pools["lv_fineweb2"] + val_pools["lv_wikipedia"]
    probe_lv = PROBES["lv_news"] + PROBES["lv_literature"] + PROBES["lv_morphology_diacritics"]
    code_line = PROBES["code_python"][0].splitlines()[1]

    total_train_bytes = round(train_mb * 1_000_000)
    mix_samples: dict[str, tuple[list[str], dict[str, dict[str, int]]]] = {}
    for mix_name, weights in mixes.items():
        mix_samples[mix_name] = sample_byte_mix(train_pools, weights, total_train_bytes)

    runs: list[dict[str, Any]] = []
    for mix_name, weights in mixes.items():
        train_texts, sample_stats = mix_samples[mix_name]
        actual_total_bytes = sum(s["bytes"] for s in sample_stats.values())
        actual_shares = {
            k: round(v["bytes"] / float(actual_total_bytes), 4)
            for k, v in sample_stats.items()
        }

        for vocab_size in vocab_sizes:
            t0 = time.perf_counter()
            tok = train_bpe_tokenizer(
                texts=train_texts,
                vocab_size=vocab_size,
                min_frequency=cfg.tokenizer.min_frequency,
                special_tokens=cfg.tokenizer.special_tokens,
            )
            train_s = time.perf_counter() - t0
            actual_vocab = tok.get_vocab_size()
            merges = len(json.loads(tok.to_str())["model"]["merges"])

            val_domain_stats = {
                name: benchmark_tokenizer(tok, docs) for name, docs in val_pools.items()
            }
            domain_bpt = {
                name: float(stats["bytes_per_token"])
                for name, stats in val_domain_stats.items()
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

            p_lv = benchmark_tokenizer(tok, probe_lv)
            p_en = benchmark_tokenizer(tok, PROBES["en_reasoning"])
            p_code = benchmark_tokenizer(tok, PROBES["code_python"])

            id_map, num_canon = build_engram_canonical_map(tok)
            engram_red_pct = (
                (1.0 - num_canon / float(actual_vocab)) * 100.0 if actual_vocab > 0 else 0.0
            )
            minimal_pairs_ok = verify_engram_minimal_pairs(tok, id_map)

            tied_emb_m = (actual_vocab * 1024) / 1e6
            lv_splits = []
            for sent in LV_PROBE_SENTENCES:
                enc = tok.encode(sent, add_special_tokens=False)
                pieces = [tok.decode([tid], skip_special_tokens=False) for tid in enc.ids]
                lv_splits.append({"tokens": len(enc.ids), "pieces": pieces})
            code_enc = tok.encode(code_line, add_special_tokens=False)
            code_pieces = [tok.decode([tid], skip_special_tokens=False) for tid in code_enc.ids]

            run_record: dict[str, Any] = {
                "mix": mix_name,
                "target_weights": dict(weights),
                "actual_train_bytes": actual_total_bytes,
                "actual_train_docs": len(train_texts),
                "actual_byte_shares": actual_shares,
                "sample_stats": sample_stats,
                "target_vocab": vocab_size,
                "actual_vocab": actual_vocab,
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
                },
                "probes": {
                    "lv_fertility": round(float(p_lv["fertility"]), 4),
                    "lv_bpt": round(float(p_lv["bytes_per_token"]), 4),
                    "en_bpt": round(float(p_en["bytes_per_token"]), 4),
                    "code_bpt": round(float(p_code["bytes_per_token"]), 4),
                    "lv_roundtrip": round(float(p_lv["roundtrip_exact_rate"]), 6),
                },
                "engram": {
                    "canonical_ids": num_canon,
                    "reduction_pct": round(engram_red_pct, 2),
                    "minimal_pairs_ok": minimal_pairs_ok,
                },
                "systems": {
                    "tied_emb_m_d1024": round(tied_emb_m, 2),
                    "untied_emb_m_d1024": round(2.0 * tied_emb_m, 2),
                    "shard_dtype": "uint16" if actual_vocab <= 65_536 else "uint32",
                },
                "qualitative": {
                    "lv_probe_sentences": lv_splits,
                    "code_line": {"tokens": len(code_enc.ids), "pieces": code_pieces},
                },
            }
            runs.append(run_record)
            print(
                f"[run] mix={mix_name:16s} vocab={actual_vocab:5d} | "
                f"W-B/tok={weighted_bpt:.3f} | LV-B/tok={lv_val_bpt:.3f} | "
                f"EN={domain_bpt['en_fineweb_edu']:.3f} | Code={domain_bpt['code_python']:.3f} | "
                f"Util={vocab_util * 100:.1f}% | Engram=-{engram_red_pct:.1f}% | "
                f"RT={val_rt_min:.4f} | MP={minimal_pairs_ok} | {train_s:.1f}s"
            )

    payload = {
        "pool_meta": pool_meta,
        "pretrain_target_byte_weights": PRETRAIN_TARGET_BYTE_WEIGHTS,
        "runs": runs,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _print_summary_tables(runs)
    return payload


def _print_summary_tables(runs: Sequence[Mapping[str, Any]]) -> None:
    print("\n### Held-Out Validation (2,000 docs = 500/source)")
    print(
        "| Mix | Vocab | LV-FW2 B/T | LV-Wiki B/T | LV Fert | EN B/T | Code B/T | "
        "Weighted B/T | Tok/GB (M) | Util % | Engram (-%) | RT |"
    )
    print(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: |"
    )
    for r in runs:
        v = r["val"]
        e = r["engram"]
        tok_gb_m = v["tokens_per_gb"] / 1e6
        print(
            f"| {r['mix']} | {r['actual_vocab']:,} | {v['lv_fw2_bpt']:.3f} | "
            f"{v['lv_wiki_bpt']:.3f} | {v['lv_fertility']:.3f} | {v['en_bpt']:.3f} | "
            f"{v['code_bpt']:.3f} | **{v['weighted_bpt']:.3f}** | {tok_gb_m:.2f}M | "
            f"{v['vocab_utilization'] * 100:.1f}% | {e['canonical_ids']:,} (-{e['reduction_pct']:.1f}%) | "
            f"{v['roundtrip_min']:.4f} |"
        )

    print("\n### Built-in PROBES")
    print("| Mix | Vocab | LV Fert | LV B/Tok | EN B/Tok | Code B/Tok | LV RT |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in runs:
        p = r["probes"]
        print(
            f"| {r['mix']} | {r['actual_vocab']:,} | {p['lv_fertility']:.3f} | "
            f"{p['lv_bpt']:.3f} | {p['en_bpt']:.3f} | {p['code_bpt']:.3f} | {p['lv_roundtrip']:.2f} |"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Joint ablation over vocabulary sizes and byte-weighted data mixes."
    )
    parser.add_argument("--config", default="configs/phase0_data.yaml", help="Phase 0 YAML config.")
    parser.add_argument(
        "--pool-dir",
        default="data/ablation_pool",
        help="Directory to cache per-source train/val JSONL pools.",
    )
    parser.add_argument(
        "--vocab-sizes",
        nargs="+",
        type=int,
        default=list(DEFAULT_VOCAB_SIZES),
        help="Vocabulary sizes to sweep.",
    )
    parser.add_argument(
        "--train-mb",
        type=float,
        default=40.0,
        help="Exact UTF-8 megabytes (1e6 bytes) sampled per mix.",
    )
    parser.add_argument(
        "--val-docs-per-source",
        type=int,
        default=500,
        help="Number of held-out validation docs cached per source.",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Only stream and cache source pools, then exit.",
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Reuse existing cached pools in --pool-dir without streaming.",
    )
    parser.add_argument(
        "--output-json",
        default="data/ablation_pool/exp001_results.json",
        help="Path to write full JSON results.",
    )
    args = parser.parse_args(argv)

    cfg = load_phase0_config(args.config)
    pool_dir = Path(args.pool_dir)

    if not args.no_fetch:
        fetch_source_pools(
            cfg=cfg,
            pool_dir=pool_dir,
            mixes=DEFAULT_MIXES,
            train_mb=args.train_mb,
            val_docs_per_source=args.val_docs_per_source,
        )
        if args.fetch_only:
            return 0

    run_ablation(
        cfg=cfg,
        pool_dir=pool_dir,
        vocab_sizes=args.vocab_sizes,
        mixes=DEFAULT_MIXES,
        train_mb=args.train_mb,
        output_json=Path(args.output_json),
    )
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    if "--fetch-only" in sys.argv:
        os._exit(exit_code)
    raise SystemExit(exit_code)
