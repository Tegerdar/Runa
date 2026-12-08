"""SLURM/local datatrove driver for global exact + MinHash-LSH Latvian deduplication."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

LV_STOP_WORDS: frozenset[str] = frozenset(
    {
        "un",
        "ir",
        "ar",
        "no",
        "par",
        "kas",
        "lai",
        "bet",
        "kā",
        "arī",
        "vai",
        "pie",
        "uz",
        "ja",
        "tas",
        "tā",
        "nav",
        "bija",
        "būs",
        "var",
        "ka",
        "es",
        "mēs",
        "viņš",
        "viņa",
    }
)


def _resolve_datatrove_lv_lang() -> str:
    try:
        from datatrove.utils.typeshelper import Languages

        return str(getattr(Languages, "latvian", "lv"))
    except ImportError:
        return "lv"


def _resolve_pooled_input_dir(input_parquet_dirs: list[str], work_dir: str) -> str:
    if len(input_parquet_dirs) == 1:
        return input_parquet_dirs[0]

    pooled_dir = Path(work_dir) / "pooled_inputs"
    pooled_dir.mkdir(parents=True, exist_ok=True)
    for child in pooled_dir.iterdir():
        if child.is_symlink() or child.is_file():
            child.unlink()
    for idx, src in enumerate(input_parquet_dirs):
        src_path = Path(src).resolve()
        link_path = pooled_dir / f"{idx:02d}_{src_path.name}"
        link_path.symlink_to(src_path, target_is_directory=True)
    return str(pooled_dir)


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

    data_folder = _resolve_pooled_input_dir(input_parquet_dirs, work_dir)
    reader = ParquetReader(data_folder=data_folder, glob_pattern="**/*.parquet")
    lv_lang = _resolve_datatrove_lv_lang()

    # Stage 1: compute MinHash signatures over pooled Latvian sources.
    stage1 = [
        reader,
        MinhashDedupSignature(output_folder=sigs_dir, config=minhash_cfg, language=lv_lang),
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
        ParquetReader(data_folder=data_folder, glob_pattern="**/*.parquet"),
        MinhashDedupFilter(input_folder=remove_ids_dir),
        GopherRepetitionFilter(language=lv_lang),
        GopherQualityFilter(
            language=lv_lang,
            stop_words=LV_STOP_WORDS,
            min_stop_words=2,
        ),
        ParquetWriter(output_folder=output_dir, compression="zstd"),
    ]
    return [stage1, stage2, stage3, stage4]


def stage_task_counts(
    stage_idx: int,
    total_tasks: int,
    max_workers: int,
    num_buckets: int,
) -> tuple[int, int]:
    """Return `(tasks, workers)` obeying datatrove's MinHash bucket/cluster invariants."""
    if stage_idx == 2:
        stage_tasks = num_buckets * max(1, total_tasks // num_buckets)
        return stage_tasks, min(max_workers, stage_tasks)
    if stage_idx == 3:
        return 1, 1
    stage_tasks = max(1, total_tasks)
    return stage_tasks, min(max_workers, stage_tasks)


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
    parser.add_argument("--account", default=None, help="SLURM account if --executor slurm.")
    parser.add_argument("--time", default="12:00:00", help="SLURM walltime per stage.")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    dedup_cfg = cfg.get("dedup_datatrove", {})
    num_buckets = int(dedup_cfg.get("num_buckets", 14))

    stages = build_dedup_stages(
        input_parquet_dirs=args.inputs,
        work_dir=args.work_dir,
        output_dir=args.output_dir,
        ngram_size=int(dedup_cfg.get("ngram_size", 5)),
        num_buckets=num_buckets,
        hashes_per_bucket=int(dedup_cfg.get("hashes_per_bucket", 8)),
    )

    if args.executor == "local":
        from datatrove.executor import LocalPipelineExecutor

        for idx, pipeline in enumerate(stages, 1):
            stage_tasks, stage_workers = stage_task_counts(
                idx, args.tasks, args.workers, num_buckets
            )
            LocalPipelineExecutor(
                pipeline=pipeline,
                tasks=stage_tasks,
                workers=stage_workers,
                logging_dir=f"{args.work_dir}/logs/stage_{idx}",
            ).run()
    else:
        from datatrove.executor import SlurmPipelineExecutor

        sbatch_args = {"account": args.account} if args.account else None
        prev = None
        for idx, pipeline in enumerate(stages, 1):
            stage_tasks, stage_workers = stage_task_counts(
                idx, args.tasks, args.workers, num_buckets
            )
            executor = SlurmPipelineExecutor(
                pipeline=pipeline,
                tasks=stage_tasks,
                workers=stage_workers,
                time=args.time,
                partition=args.partition,
                job_name=f"runa_dedup_s{idx}",
                logging_dir=f"{args.work_dir}/logs/stage_{idx}",
                sbatch_args=sbatch_args,
                depends=prev,
            )
            executor.run()
            prev = executor
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
