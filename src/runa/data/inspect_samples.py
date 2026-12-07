"""CLI to stream and inspect cleaned document samples from configured Phase 0 sources."""

from __future__ import annotations

import argparse

from runa.data.sources import clean_text, iter_hf_source, load_phase0_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect cleaned samples from Phase 0 sources.")
    parser.add_argument("--config", default="configs/phase0_data.yaml", help="Path to YAML config.")
    parser.add_argument("--samples", type=int, default=3, help="Cleaned samples per source.")
    parser.add_argument(
        "--max-chars-preview",
        type=int,
        default=400,
        help="Maximum characters to display per sample preview.",
    )
    args = parser.parse_args(argv)

    cfg = load_phase0_config(args.config)
    for source in cfg.sources:
        print(f"\n=== Source: {source.name} ({source.hf_path}, name={source.hf_name}, weight={source.weight}) ===")
        shown = 0
        inspected = 0
        for raw_doc in iter_hf_source(source):
            inspected += 1
            cleaned = clean_text(raw_doc, cfg.filtering)
            if cleaned is None:
                continue
            shown += 1
            preview = cleaned[: args.max_chars_preview].replace("\n", "\\n")
            if len(cleaned) > args.max_chars_preview:
                preview += "..."
            print(
                f"[{shown}/{args.samples}] (seen={inspected}, chars={len(cleaned)}, "
                f"bytes={len(cleaned.encode('utf-8'))}) {preview}"
            )
            if shown >= args.samples:
                break
        if shown == 0:
            print("(no samples matched filtering criteria)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
