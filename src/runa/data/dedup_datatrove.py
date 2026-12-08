"""SLURM/local datatrove driver for global exact + MinHash-LSH Latvian deduplication."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def build_dedup_stages(
    input_parquet_dirs: list[str],
    work_dir: str,
    output_dir: str,
    ngram_size: int = 5,
    num_buckets: int = 14,
    hashes_per_bucket: int = 8,
) -> list[list[Any]]:
    """Construct datatrove 4-stage MinHash-LSH + FineWeb boilerplate dedup pipeline stages."""
    from datatrove.pipeline.dedup import (
        MinhashDedupBuckets,
        MinhashDedupCluster,
        MinhashDedupFilter,
        MinhashDedupSignature,
    )
    from datatrove.pipeline.dedup.minhash import MinhashConfig
    from datatrove.pipeline.filters import GopherQualityFilter, GopherRepetitionFilter
    from datatrove.pipeline.readers import ParquetReader
    from datatrove.pipeline.writers import ParquetWriter

    minhash_cfg = MinhashConfig(
        n_grams=ngram_size,
        num_buckets=num_buckets,
        hashes_per_bucket=hashes_per_bucket,
    )
    sigs_dir = f"{work_dir}/signatures"
    buckets_dir = f"{work_dir}/buckets"
    remove_ids_dir = f"{work_dir}/remove_ids"

    readers = [ParquetReader(data_folder=p) for p in input_parquet_dirs]
    if len(readers) == 1:
        reader_step: Any = readers[0]
    else:
        reader_step = readers

    # Stage 1: compute MinHash signatures over pooled Latvian sources.
    stage1 = [
        *(readers if isinstance(reader_step, list) else [reader_step]),
        MinhashDedupSignature(output_folder=sigs_dir, config=minhash_cfg, language="lav_Latn"),
    ]
    # Stage 2: bucket signatures for candidate duplicate pairs.
    stage2 = [
        MinhashDedupBuckets(
            input_folder=sigs_dir,
            output_folder=buckets_dir,
            config=minhash_cfg,
        )
    ]
    # Stage 3: global connected-components clustering across all buckets.
    stage3 = [
        MinhashDedupCluster(
            input_folder=buckets_dir,
            output_folder=remove_ids_dir,
            config=minhash_cfg,
        )
    ]
    # Stage 4: filter duplicates + apply standard Gopher quality/repetition heuristics.
    stage4 = [
        *(readers if isinstance(reader_step, list) else [reader_step]),
        MinhashDedupFilter(input_folder=remove_ids_dir),
        GopherRepetitionFilter(language="lav_Latn"),
        GopherQualityFilter(language="lav_Latn"),
        ParquetWriter(output_folder=output_dir, compression="zstd"),
    ]
    return [stage1, stage2, stage3, stage4]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run datatrove MinHash-LSH dedup on Latvian pools.")
    parser.add_argument("--config", default="configs/phase0b_pipeline.yaml", help="Pipeline YAML.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input Parquet folders (e.g. FineWeb-2, HPLT2, CulturaX, MADLAD).",
    )
    parser.add_argument("--work-dir", required=True, help="Scratch/work directory for signatures.")
    parser.add_argument("--output-dir", required=True, help="Deduplicated Parquet output dir.")
    parser.add_argument("--executor", choices=("local", "slurm"), default="local")
    parser.add_argument("--tasks", type=int, default=64, help="Parallel datatrove tasks.")
    parser.add_argument("--workers", type=int, default=32, help="Local workers or SLURM max jobs.")
    parser.add_argument("--partition", default="cpu", help="SLURM partition if --executor slurm.")
    parser.add_argument("--time", default="12:00:00", help="SLURM walltime per stage.")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    dedup_cfg = cfg.get("dedup_datatrove", {})

    stages = build_dedup_stages(
        input_parquet_dirs=args.inputs,
        work_dir=args.work_dir,
        output_dir=args.output_dir,
        ngram_size=int(dedup_cfg.get("ngram_size", 5)),
        num_buckets=int(dedup_cfg.get("num_buckets", 14)),
        hashes_per_bucket=int(dedup_cfg.get("hashes_per_bucket", 8)),
    )

    if args.executor == "local":
        from datatrove.executor import LocalPipelineExecutor

        for idx, pipeline in enumerate(stages, 1):
            LocalPipelineExecutor(
                pipeline=pipeline,
                tasks=args.tasks,
                workers=args.workers,
                logging_dir=f"{args.work_dir}/logs/stage_{idx}",
            ).run()
    else:
        from datatrove.executor import SlurmPipelineExecutor

        prev = None
        for idx, pipeline in enumerate(stages, 1):
            executor = SlurmPipelineExecutor(
                pipeline=pipeline,
                tasks=1 if idx == 3 else args.tasks,
                workers=1 if idx == 3 else args.workers,
                time=args.time,
                partition=args.partition,
                job_name=f"runa_dedup_s{idx}",
                logging_dir=f"{args.work_dir}/logs/stage_{idx}",
                depends=prev,
            )
            executor.run()
            prev = executor
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
