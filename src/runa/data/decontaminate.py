"""Diacritic-preserving 13-gram benchmark decontamination for pretraining corpora."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path

from runa.data.stage_sources import iter_records

_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def normalize_for_ngrams(text: str) -> list[str]:
    """NFC-normalize and lowercase text into words while preserving Latvian diacritics."""
    nfc = unicodedata.normalize("NFC", text).lower()
    return _WORD_RE.findall(nfc)


def extract_word_ngram_hashes(text: str, n: int = 13) -> set[bytes]:
    """Return 8-byte BLAKE2b digests for all `n`-word shingles in `text`."""
    if n <= 0:
        raise ValueError("n must be positive.")
    words = normalize_for_ngrams(text)
    if len(words) < n:
        return set()
    return {
        hashlib.blake2b(" ".join(words[i : i + n]).encode(), digest_size=8).digest()
        for i in range(len(words) - n + 1)
    }


class Decontaminator:
    """Fast hash-set 13-gram decontamination filter against eval and holdout benchmarks."""

    def __init__(self, n: int = 13) -> None:
        if n <= 0:
            raise ValueError("n must be positive.")
        self.n = n
        self.ref_hashes: set[bytes] = set()

    def add_reference_texts(self, texts: Iterable[str]) -> int:
        """Index all `n`-gram shingles from reference texts; return newly added hash count."""
        before = len(self.ref_hashes)
        for text in texts:
            self.ref_hashes.update(extract_word_ngram_hashes(text, n=self.n))
        return len(self.ref_hashes) - before

    def is_contaminated(self, text: str) -> bool:
        """Return True if `text` shares any `n`-gram hash with the reference index."""
        if not self.ref_hashes:
            return False
        doc_hashes = extract_word_ngram_hashes(text, n=self.n)
        return not self.ref_hashes.isdisjoint(doc_hashes)

    def filter_documents(self, docs: Sequence[str]) -> tuple[list[str], int]:
        """Filter out contaminated documents; return `(clean_docs, dropped_count)`."""
        clean: list[str] = []
        dropped = 0
        for doc in docs:
            if self.is_contaminated(doc):
                dropped += 1
            else:
                clean.append(doc)
        return clean, dropped


def _iter_jsonl_texts(path: Path, text_field: str) -> Iterable[str]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if text_field in record and isinstance(record[text_field], str):
                yield record[text_field]
            else:
                parts = [str(v) for v in record.values() if isinstance(v, str)]
                if parts:
                    yield " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Decontaminate JSONL/Parquet corpus via 13-gram hashing."
    )
    parser.add_argument("--input", required=True, help="Input JSONL, Parquet, or directory.")
    parser.add_argument("--output", required=True, help="Decontaminated output JSONL path.")
    parser.add_argument("--text-field", default="text", help="Record field containing text.")
    parser.add_argument("--ngram-size", type=int, default=13, help="Word shingle size.")
    parser.add_argument("--worker-id", type=int, default=0, help="Worker index for sharded reads.")
    parser.add_argument("--num-workers", type=int, default=1, help="Total workers for sharded reads.")
    parser.add_argument(
        "--ref-jsonl",
        nargs="*",
        default=[],
        help="Local JSONL reference/benchmark files to index.",
    )
    parser.add_argument(
        "--hf-benchmarks",
        nargs="*",
        default=[],
        help="Optional HF benchmark specs formatted as repo_id:config:split.",
    )
    args = parser.parse_args(argv)

    decontam = Decontaminator(n=args.ngram_size)
    for ref_path in args.ref_jsonl:
        added = decontam.add_reference_texts(_iter_jsonl_texts(Path(ref_path), args.text_field))
        print(f"Indexed {added:,} {args.ngram_size}-gram hashes from {ref_path}")

    if args.hf_benchmarks:
        from datasets import load_dataset

        for spec in args.hf_benchmarks:
            repo_id, hf_name, split = spec.split(":")
            try:
                ds = load_dataset(repo_id, hf_name or None, split=split)
            except ValueError:
                ds = load_dataset(
                    repo_id,
                    data_files={split: f"{split}/{hf_name}.jsonl"},
                    split=split,
                )
            texts = [
                " ".join(str(v) for v in row.values() if isinstance(v, str))
                for row in ds
            ]
            added = decontam.add_reference_texts(texts)
            print(f"Indexed {added:,} {args.ngram_size}-gram hashes from {spec}")

    kept = 0
    dropped = 0
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for record in iter_records(
            args.input,
            worker_id=args.worker_id,
            num_workers=args.num_workers,
        ):
            text = record.get(args.text_field)
            if not isinstance(text, str):
                continue
            if decontam.is_contaminated(text):
                dropped += 1
            else:
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                kept += 1

    print(f"Decontamination kept {kept:,}, dropped {dropped:,} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
