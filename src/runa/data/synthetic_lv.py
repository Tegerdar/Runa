"""Grounded synthetic Latvian data bake-off (EXP-003) and vLLM generation."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from runa.data.hygiene import (
    LatvianHygieneConfig,
    latvian_diacritic_ratio,
    passes_latvian_hygiene,
)

RECIPE_PROMPTS: dict[str, str] = {
    "lv_synth_textbook": (
        "Pārraksti zemāk doto materiālu kā skaidru, labi strukturētu latviešu valodas mācību "
        "līdzekļa nodaļu. Saglabā precīzus faktus, lieto dabisku un pareizu latviešu valodu ar "
        "visām diakritiskajām zīmēm, izvairies no klišejām un nepievieno piezīmes par uzdevumu.\n\n"
        "Avota teksts:\n{source}"
    ),
    "lv_synth_stem_code": (
        "Izmantojot zemāk doto angļu valodas STEM vai koda avotu, uzraksti detalizētu skaidrojumu "
        "un soli-pa-solim spriešanas gaitu latviešu valodā. Saglabā koda fragmentus un formulas "
        "oriģinālajā sintaksē, bet visus skaidrojumus, mainīgo lomu aprakstus un secinājumus "
        "raksti dabiskā, gramatiski precīzā latviešu valodā.\n\n"
        "Avota materiāls:\n{source}"
    ),
    "lv_synth_qa": (
        "Balstoties tikai uz zemāk doto latviešu tekstu, izveido 3 līdz 5 dziļus jautājumus un "
        "izsmeļošas, loģiski pamatotas atbildes latviešu valodā. Iekļauj gan faktu pārbaudi, gan "
        "cēloņsakarību un pielietojuma analīzi.\n\n"
        "Avota teksts:\n{source}"
    ),
}

_REFUSAL_PREFIXES: tuple[str, ...] = (
    "as an ai",
    "i cannot",
    "i'm sorry",
    "es nevaru",
    "kā mākslīgais intelekts",
    "atvainojiet, es nevaru",
)


def format_recipe_prompt(recipe: str, source_text: str) -> str:
    """Format a grounded synthetic generation prompt for one of the 3 Runa recipes."""
    if recipe not in RECIPE_PROMPTS:
        raise ValueError(f"Unknown recipe {recipe!r}; expected one of {tuple(RECIPE_PROMPTS)}.")
    return RECIPE_PROMPTS[recipe].format(source=source_text.strip())


def verify_synthetic_lv_output(
    text: str,
    cfg: LatvianHygieneConfig | None = None,
) -> tuple[bool, str]:
    """Validate synthetic Latvian output against refusals, diacritics, and repetition."""
    cleaned = text.strip()
    if not cleaned:
        return False, "empty"
    lowered = cleaned.lower()
    if any(lowered.startswith(prefix) for prefix in _REFUSAL_PREFIXES):
        return False, "refusal"
    hygiene_cfg = cfg or LatvianHygieneConfig(min_chars=120)
    return passes_latvian_hygiene(cleaned, cfg=hygiene_cfg)


def call_vllm_generate(
    endpoint: str,
    model: str,
    prompt: str,
    reasoning_effort: str | None = None,
    max_tokens: int = 1536,
    temperature: float = 0.7,
    api_key: str = "EMPTY",
) -> tuple[str, int]:
    """Send a chat-completion request to a vLLM server; return `(text, completion_tokens)`."""
    url = endpoint.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = str(data["choices"][0]["message"]["content"])
    comp_tokens = int(data.get("usage", {}).get("completion_tokens", len(content.split())))
    return content, comp_tokens


def _load_source_docs(path: Path, text_field: str, limit: int | None) -> list[str]:
    docs: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            val = record.get(text_field)
            if isinstance(val, str):
                docs.append(val)
            if limit is not None and len(docs) >= limit:
                break
    return docs


def _cmd_bakeoff(args: argparse.Namespace) -> int:
    docs = _load_source_docs(Path(args.input), args.text_field, args.samples)
    prompts = [format_recipe_prompt(args.recipe, doc[: args.max_source_chars]) for doc in docs]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for spec in args.models:
            # Format: model_name@endpoint[@reasoning_effort]
            parts = spec.split("@")
            model_name, endpoint = parts[0], parts[1]
            effort = parts[2] if len(parts) > 2 and parts[2] else None

            t0 = time.perf_counter()

            def _run_one(
                p: str,
                ep: str = endpoint,
                mn: str = model_name,
                ef: str | None = effort,
            ) -> tuple[str, int]:
                return call_vllm_generate(
                    endpoint=ep,
                    model=mn,
                    prompt=p,
                    reasoning_effort=ef,
                )

            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                outputs = list(pool.map(_run_one, prompts))
            elapsed = time.perf_counter() - t0

            passed = 0
            total_comp_tokens = 0
            diac_ratios: list[float] = []
            for idx, (text, comp_tok) in enumerate(outputs):
                ok, reason = verify_synthetic_lv_output(text)
                if ok:
                    passed += 1
                    diac_ratios.append(latvian_diacritic_ratio(text))
                total_comp_tokens += comp_tok
                out_f.write(
                    json.dumps(
                        {
                            "model": model_name,
                            "reasoning_effort": effort,
                            "sample_idx": idx,
                            "ok": ok,
                            "reason": reason,
                            "text": text,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            tps = total_comp_tokens / elapsed if elapsed > 0 else 0.0
            pass_rate = (passed / float(len(outputs))) * 100.0 if outputs else 0.0
            mean_diac = sum(diac_ratios) / float(len(diac_ratios)) if diac_ratios else 0.0
            print(
                f"[bakeoff] model={model_name} effort={effort} | pass={pass_rate:.1f}% "
                f"| diac={mean_diac:.4f} | {tps:.1f} tok/s ({elapsed:.1f}s)"
            )
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    docs = _load_source_docs(Path(args.input), args.text_field, args.limit)
    sharded = [
        (idx, doc)
        for idx, doc in enumerate(docs)
        if idx % args.num_workers == args.worker_id
    ]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_indices: set[int] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    seen_indices.add(int(json.loads(line)["source_idx"]))

    pending = [(idx, doc) for idx, doc in sharded if idx not in seen_indices]

    def _gen_one(item: tuple[int, str]) -> tuple[int, str, bool, str]:
        idx, doc = item
        prompt = format_recipe_prompt(args.recipe, doc[: args.max_source_chars])
        text, _ = call_vllm_generate(
            endpoint=args.endpoint,
            model=args.model,
            prompt=prompt,
            reasoning_effort=args.reasoning_effort,
        )
        ok, reason = verify_synthetic_lv_output(text)
        return idx, text, ok, reason

    kept = 0
    rejected = 0
    with (
        out_path.open("a", encoding="utf-8") as out_f,
        ThreadPoolExecutor(max_workers=args.concurrency) as pool,
    ):
        for idx, text, ok, _reason in pool.map(_gen_one, pending):
            if ok:
                out_f.write(
                    json.dumps(
                        {"source_idx": idx, "recipe": args.recipe, "text": text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                kept += 1
            else:
                rejected += 1

    print(
        f"[generate worker={args.worker_id}/{args.num_workers}] "
        f"kept={kept}, rejected={rejected} -> {out_path}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic Latvian bake-off and generator.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bake = sub.add_parser("bakeoff", help="Run EXP-003 generator comparison.")
    p_bake.add_argument("--input", required=True)
    p_bake.add_argument("--output", required=True)
    p_bake.add_argument("--recipe", choices=tuple(RECIPE_PROMPTS), default="lv_synth_textbook")
    p_bake.add_argument("--models", nargs="+", required=True, help="model@endpoint[@effort]")
    p_bake.add_argument("--samples", type=int, default=200)
    p_bake.add_argument("--text-field", default="text")
    p_bake.add_argument("--max-source-chars", type=int, default=4000)
    p_bake.add_argument("--concurrency", type=int, default=16)

    p_gen = sub.add_parser("generate", help="Generate verified synthetic Latvian docs.")
    p_gen.add_argument("--input", required=True)
    p_gen.add_argument("--output", required=True)
    p_gen.add_argument("--recipe", choices=tuple(RECIPE_PROMPTS), required=True)
    p_gen.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    p_gen.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p_gen.add_argument("--reasoning-effort", default=None)
    p_gen.add_argument("--worker-id", type=int, default=0)
    p_gen.add_argument("--num-workers", type=int, default=1)
    p_gen.add_argument("--limit", type=int, default=None)
    p_gen.add_argument("--text-field", default="text")
    p_gen.add_argument("--max-source-chars", type=int, default=4000)
    p_gen.add_argument("--concurrency", type=int, default=32)

    args = parser.parse_args(argv)
    if args.command == "bakeoff":
        return _cmd_bakeoff(args)
    return _cmd_generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
