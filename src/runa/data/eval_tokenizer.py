"""CLI to benchmark a Runa tokenizer (and optional HF tokenizers) on Latvian, English, and code."""

from __future__ import annotations

import argparse

from tokenizers import Tokenizer

from runa.data.tokenizer import (
    benchmark_tokenizer,
    build_engram_canonical_map,
    load_tokenizer,
)

PROBES: dict[str, list[str]] = {
    "lv_news": [
        (
            "Latvijas Banka šodien publicēja jaunākās makroekonomiskās prognozes, "
            "uzsverot eksporta un investīciju nozīmi tautsaimniecības izaugsmē."
        ),
        (
            "Rīgas domes Satiksmes departaments ziņo, ka tiltu remontdarbi turpināsies "
            "līdz oktobra beigām, tāpēc autovadītājiem jārēķinās ar satiksmes ierobežojumiem."
        ),
    ],
    "lv_literature": [
        (
            "Aiz miglainiem mežiem un klusiem purviem Daugavas krastā ausa dzidrs rīts, "
            "kad pirmie saules stari skāra rasā mirdzošās pļavas."
        ),
        (
            "Vecais ozols gadsimtiem ilgi bija stāvējis pakalna galā, vērodams gan vētras, "
            "gan rāmos vasaras vakarus."
        ),
    ],
    "lv_morphology_diacritics": [
        "māja un maja, kā un ka, zāle un zale, šis un sis, lācis un lacis.",
        "ģimene, čiekurs, ēdamgalds, īlens, ķirsis, ļaudis, ņirboņa, šķūnis, ūdens, žubīte.",
        "Dzīvoju Rīgā, braucu uz Liepāju, lasīju grāmatu par Cēsīm un Ventspili.",
    ],
    "en_reasoning": [
        (
            "If a sequence of length 2048 is compressed into a 512-dimensional latent KV cache, "
            "how much HBM bandwidth is saved during autoregressive decoding?"
        ),
        (
            "Recursive depth models share weights across iterations, trading extra FLOPs for "
            "fewer unique parameters while preserving reasoning capacity."
        ),
    ],
    "code_python": [
        (
            "def rms_norm(x, weight, eps=1e-6):\n"
            "    inv_rms = (x.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()\n"
            "    return x * inv_rms * weight\n"
        ),
        (
            "for step, (x, y) in enumerate(loader):\n"
            "    loss = compute_loss(model(x), y)\n"
            "    loss.backward()\n"
        ),
    ],
}


def _eval_single(name: str, tok: Tokenizer) -> dict[str, str]:
    lv_texts = PROBES["lv_news"] + PROBES["lv_literature"] + PROBES["lv_morphology_diacritics"]
    lv_stats = benchmark_tokenizer(tok, lv_texts)
    en_stats = benchmark_tokenizer(tok, PROBES["en_reasoning"])
    code_stats = benchmark_tokenizer(tok, PROBES["code_python"])
    return {
        "name": name,
        "vocab": str(tok.get_vocab_size()),
        "lv_fert": f"{lv_stats['fertility']:.2f}",
        "lv_bpt": f"{lv_stats['bytes_per_token']:.2f}",
        "en_bpt": f"{en_stats['bytes_per_token']:.2f}",
        "code_bpt": f"{code_stats['bytes_per_token']:.2f}",
        "roundtrip": f"{lv_stats['roundtrip_exact_rate']:.2f}",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Runa tokenizer efficiency.")
    parser.add_argument(
        "--tokenizer",
        default="data/tokenizer/runa_49k.json",
        help="Path to Runa tokenizer JSON.",
    )
    parser.add_argument(
        "--hf-compare",
        nargs="*",
        default=[],
        help="Optional Hugging Face repo IDs (with tokenizer.json) to compare against.",
    )
    args = parser.parse_args(argv)

    runa_tok = load_tokenizer(args.tokenizer)
    rows = [_eval_single("runa", runa_tok)]

    for repo_id in args.hf_compare:
        try:
            hf_tok = Tokenizer.from_pretrained(repo_id)
            rows.append(_eval_single(repo_id, hf_tok))
        except Exception as exc:
            print(f"Warning: could not load {repo_id!r}: {exc}")

    print("\n| Tokenizer | Vocab | LV Fertility | LV Bytes/Tok | EN Bytes/Tok | Code Bytes/Tok | LV Roundtrip |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row['name']} | {row['vocab']} | {row['lv_fert']} | "
            f"{row['lv_bpt']} | {row['en_bpt']} | {row['code_bpt']} | {row['roundtrip']} |"
        )

    _, num_canonical = build_engram_canonical_map(runa_tok)
    vocab_size = runa_tok.get_vocab_size()
    reduction = (1.0 - num_canonical / vocab_size) * 100.0 if vocab_size > 0 else 0.0
    print(
        f"\nEngram canonical map (Runa): {vocab_size} -> {num_canonical} IDs "
        f"({reduction:.1f}% reduction, Latvian diacritics preserved)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
