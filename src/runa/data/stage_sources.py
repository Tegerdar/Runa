"""Stage raw Hugging Face Phase 0B datasets into Zstd Parquet shards and stream records."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_RECORD_SUFFIXES: tuple[str, ...] = (".parquet", ".jsonl")


def _discover_record_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    files = sorted(
        p
        for p in path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_RECORD_SUFFIXES
    )
    if not files:
        raise FileNotFoundError(f"No .parquet or .jsonl files found under {path}")
    return files


def _iter_single_file_records(path: Path) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=8192):
            yield from batch.to_pylist()
        return

    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    yield json.loads(stripped)
        return

    raise ValueError(f"Unsupported record file extension {path.suffix!r} for {path}")


def iter_records(
    path: str | Path,
    worker_id: int = 0,
    num_workers: int = 1,
) -> Iterator[dict[str, Any]]:
    """Stream dict records from a .jsonl/.parquet file or directory with worker sharding."""
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}.")
    if not (0 <= worker_id < num_workers):
        raise ValueError(f"worker_id must be in [0, {num_workers}), got {worker_id}.")

    target = Path(path)
    if target.is_dir():
        files = _discover_record_files(target)
        for file_path in files[worker_id::num_workers]:
            yield from _iter_single_file_records(file_path)
        return

    files = _discover_record_files(target)
    if num_workers == 1:
        yield from _iter_single_file_records(files[0])
        return

    for idx, record in enumerate(_iter_single_file_records(files[0])):
        if idx % num_workers == worker_id:
            yield record


def extract_source_record(
    row: dict[str, Any],
    text_field: str,
    source_name: str,
    doc_idx: int,
) -> dict[str, Any] | None:
    """Normalize a raw dataset row into a staged Phase 0B Parquet record."""
    raw_val = row.get(text_field)
    if text_field == "translation" and isinstance(raw_val, dict):
        en = str(raw_val.get("en") or "").strip()
        lv = str(raw_val.get("lv") or "").strip()
        if not en or not lv:
            return None
        text = f"EN: {en}\nLV: {lv}"
    elif isinstance(raw_val, str):
        text = raw_val.strip()
        if not text:
            return None
    else:
        return None

    raw_lid = row.get("lid_score", row.get("language_score"))
    lid_score = float(raw_lid) if raw_lid is not None else None
    return {
        "id": f"{source_name}:{doc_idx}",
        "text": text,
        "source": source_name,
        "url": str(row.get("url") or ""),
        "lid_score": lid_score,
    }


def write_parquet_shards(
    records: Iterable[dict[str, Any]],
    output_dir: Path,
    rows_per_file: int = 100_000,
) -> dict[str, Any]:
    """Write normalized records into Zstd-compressed Parquet shards plus stage_meta.json."""
    if rows_per_file <= 0:
        raise ValueError(f"rows_per_file must be > 0, got {rows_per_file}.")

    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("id", pa.string()),
            ("text", pa.string()),
            ("source", pa.string()),
            ("url", pa.string()),
            ("lid_score", pa.float64()),
        ]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    buffer: list[dict[str, Any]] = []
    file_idx = 0
    total_docs = 0
    total_bytes = 0
    shard_names: list[str] = []

    def _flush(rows: list[dict[str, Any]]) -> None:
        nonlocal file_idx, total_bytes
        if not rows:
            return
        shard_name = f"part_{file_idx:05d}.parquet"
        shard_path = output_dir / shard_name
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, shard_path, compression="zstd")
        total_bytes += shard_path.stat().st_size
        shard_names.append(shard_name)
        file_idx += 1

    for record in records:
        buffer.append(record)
        total_docs += 1
        if len(buffer) >= rows_per_file:
            _flush(buffer)
            buffer.clear()

    if buffer:
        _flush(buffer)
        buffer.clear()

    meta: dict[str, Any] = {
        "docs": total_docs,
        "bytes": total_bytes,
        "files": shard_names,
    }
    (output_dir / "stage_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return meta


def _select_sources(
    cfg: dict[str, Any],
    buckets: list[str],
    source_filter: set[str],
) -> list[tuple[str, dict[str, Any]]]:
    sources_cfg = cfg.get("sources", {})
    if not isinstance(sources_cfg, dict) or not sources_cfg:
        raise ValueError("Config is missing non-empty 'sources' mapping.")

    selected_buckets = list(sources_cfg.keys()) if "all" in buckets else buckets
    selected: list[tuple[str, dict[str, Any]]] = []
    for bucket in selected_buckets:
        if bucket not in sources_cfg:
            raise ValueError(f"Unknown bucket {bucket!r}; available: {list(sources_cfg.keys())}")
        for spec in sources_cfg[bucket]:
            name = str(spec["name"])
            if source_filter and name not in source_filter:
                continue
            selected.append((bucket, spec))
    return selected


def _iter_hf_staged_records(spec: dict[str, Any], max_docs: int | None) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    source_name = str(spec["name"])
    text_field = str(spec.get("text_field", "text"))
    kwargs: dict[str, Any] = {
        "split": spec.get("split", "train"),
        "streaming": True,
    }
    if spec.get("data_files"):
        kwargs["data_files"] = spec["data_files"]
    ds = load_dataset(
        spec["hf_path"],
        spec.get("hf_name") or None,
        **kwargs,
    )
    emitted = 0
    for idx, row in enumerate(ds):
        record = extract_source_record(row, text_field=text_field, source_name=source_name, doc_idx=idx)
        if record is None:
            continue
        yield record
        emitted += 1
        if max_docs is not None and emitted >= max_docs:
            break


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and stage raw Hugging Face Phase 0B sources as Zstd Parquet shards."
    )
    parser.add_argument("--config", default="configs/phase0b_pipeline.yaml", help="Pipeline YAML.")
    parser.add_argument("--output-dir", required=True, help="Root directory for staged Parquet.")
    parser.add_argument(
        "--buckets",
        nargs="*",
        default=["latvian_web"],
        help="Buckets under 'sources' to stage, or 'all'.",
    )
    parser.add_argument(
        "--sources",
        nargs="*",
        default=[],
        help="Optional subset of source names to stage.",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Optional max documents per source (useful for smoke tests).",
    )
    parser.add_argument("--rows-per-file", type=int, default=100_000, help="Rows per Parquet shard.")
    parser.add_argument("--overwrite", action="store_true", help="Re-stage existing sources.")
    parser.add_argument(
        "--skip-unavailable",
        action="store_true",
        help="Warn and continue if a source fails to load (e.g. gated or unavailable).",
    )
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    selected = _select_sources(cfg, buckets=args.buckets, source_filter=set(args.sources))
    if not selected:
        raise ValueError("No sources matched the requested --buckets / --sources filters.")

    out_root = Path(args.output_dir)
    ok_count = 0
    failed_sources: list[str] = []
    for bucket, spec in selected:
        source_name = str(spec["name"])
        target_dir = out_root / bucket / source_name
        meta_path = target_dir / "stage_meta.json"
        if meta_path.exists() and not args.overwrite:
            print(f"[stage] Skipping {bucket}/{source_name} (stage_meta.json exists).")
            ok_count += 1
            continue

        print(
            f"[stage] Streaming {bucket}/{source_name} "
            f"({spec['hf_path']} / {spec.get('hf_name')} / {spec.get('split', 'train')}) -> {target_dir}"
        )
        try:
            meta = write_parquet_shards(
                _iter_hf_staged_records(spec, max_docs=args.max_docs),
                output_dir=target_dir,
                rows_per_file=args.rows_per_file,
            )
        except Exception as exc:
            if not args.skip_unavailable:
                raise
            print(f"[stage] WARNING: skipping {bucket}/{source_name}: {exc}")
            failed_sources.append(f"{bucket}/{source_name}")
            continue
        ok_count += 1
        print(
            f"[stage] Finished {bucket}/{source_name}: "
            f"{meta['docs']:,} docs, {len(meta['files'])} files, {meta['bytes'] / 1e6:.2f} MB"
        )
    if ok_count == 0 and failed_sources:
        raise RuntimeError(f"All selected sources failed to stage: {failed_sources}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
