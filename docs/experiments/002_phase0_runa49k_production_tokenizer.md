# EXP-002: Phase 0 — 49k (`49,152`) Production Tokenizer on 200 MB Byte-Weighted `70/20/10` Mix

* **Date:** 2026-12-08
* **Git Commit:** `94d131c` (plus Phase 0 byte-weighted `49k` defaults in [configs/phase0_data.yaml](../../configs/phase0_data.yaml) and [src/runa/data/sources.py](../../src/runa/data/sources.py))
* **Hardware:** 12-core CPU, 15 GiB RAM (no GPU)
* **Runtime:** Python `3.15.2` (`.venv`)
* **Config:** [configs/phase0_data.yaml](../../configs/phase0_data.yaml)
* **Artifact:** `data/tokenizer/runa_49k.json` (gitignored under `/data/`)

## 1. Exact Commands Executed

```bash
# 1. Train 49,152-vocab BPE tokenizer on 200 MB byte-weighted 70/20/10 corpus (excluding BLAKE2b val holdout)
.venv/bin/python -m runa.data.train_tokenizer \
  --config configs/phase0_data.yaml \
  --output data/tokenizer/runa_49k.json \
  --save-val-holdout data/tokenizer/runa_49k_val_holdout.jsonl

# 2. Benchmark against Qwen/Qwen2.5-0.5B on built-in LV / EN / Code PROBES
.venv/bin/python -m runa.data.eval_tokenizer \
  --tokenizer data/tokenizer/runa_49k.json \
  --hf-compare Qwen/Qwen2.5-0.5B
```

## 2. Byte-Weighted Training Corpus & Build Metrics

Implementing the decision from [EXP-001](001_phase0_tokenizer_mix_vocab_ablation.md), `iter_weighted_streams(..., weight_by="bytes")` uses deterministic deficit-by-bytes queuing so source shares match exact UTF-8 byte targets rather than skewed document counts. Any document matched by `is_validation_doc(..., val_ratio=0.01, seed=42)` (`435` docs) was excluded from BPE training and saved to `data/tokenizer/runa_49k_val_holdout.jsonl` for zero-leakage evaluation.

* **Total Wall Time:** `~83s` (including streaming `200 MB` from Hugging Face + BPE training)
* **Vocabulary Breakdown:** `49,152` tokens (`256` base bytes + `8` special tokens + `48,888` BPE merges)
* **Training Corpus Total:** `48,183` docs, `200.00 MB` (`200,001,968` UTF-8 bytes)

| Source | Docs Trained | UTF-8 MB | Actual Byte Share | Target Byte Weight |
| :--- | ---: | ---: | ---: | ---: |
| `lv_fineweb2` (`HuggingFaceFW/fineweb-2`, `lvs_Latn`) | 32,005 | 119.97 | **`59.98%`** | `60.00%` |
| `lv_wikipedia` (`wikimedia/wikipedia`, `20231101.lv`) | 5,637 | 20.02 | **`10.01%`** | `10.00%` |
| **Latvian Subtotal** | **37,642** | **139.99** | **`69.99%`** | **`70.00%`** |
| `en_fineweb_edu` (`HuggingFaceFW/fineweb-edu`, `sample-10BT`) | 8,484 | 40.02 | **`20.01%`** | `20.00%` |
| `code_python` (`codeparrot/codeparrot-clean`) | 2,057 | 20.00 | **`10.00%`** | `10.00%` |
| **Total** | **48,183** | **200.00** | **`100.00%`** | **`100.00%`** |

## 3. Head-to-Head `PROBES` Benchmark (`runa_49k` vs `runa_32k` vs `Qwen4` vs `Qwen2.5`)

Measured via `runa.data.eval_tokenizer` (`Qwen/Qwen4-35B-A3B` loaded via `tokenizer-compat/tokenizer.json`):

| Tokenizer | Vocab | LV Fertility (`tok/word`) | LV Bytes/Tok | EN Bytes/Tok | Code Bytes/Tok | LV Roundtrip |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `runa_32k` (`EXP-000`, `10k` doc-weighted) | `32,768` | `1.90` | `4.13` | `4.14` | `2.73` | `1.00` |
| **`runa_49k` (`EXP-002`, `200 MB` byte-weighted)** | **`49,152`** | **`1.70`** | **`4.64`** | **`4.33`** | **`2.69`** | **`1.00`** |
| `Qwen/Qwen4-35B-A3B` | `248,077` | `2.94` | `2.67` | **`5.02`** | `2.83` | `1.00` |
| `Qwen/Qwen2.5-0.5B` | `151,665` | `3.40` | `2.31` | `4.93` | **`3.01`** | `1.00` |

* **vs `Qwen/Qwen4-35B-A3B`:** **`-42.2%`** fewer Latvian tokens (`1.70` vs `2.94`, **`1.73×` fewer**), **`+73.8%`** higher Latvian byte density (`4.64` vs `2.67`), and **`5.05×` smaller** vocabulary.
* **vs `Qwen/Qwen2.5-0.5B`:** Exact **`2.00×`** fewer Latvian tokens (`1.70` vs `3.40`, `-50.0%`) and **`2.01×`** higher Latvian byte density (`4.64` vs `2.31`, `+100.9%`) with a `3.09×` smaller vocabulary.
* **vs `runa_32k` (`EXP-000`):** **`-10.5%`** fewer Latvian tokens (`1.70` vs `1.90`), **`+12.3%`** Latvian byte density (`4.64` vs `4.13`), and `+4.6%` English byte density (`4.33` vs `4.14`).

## 4. Zero-Leakage Held-Out Validation Benchmark (`435` Docs)

Evaluated on the `435` documents excluded via `is_validation_doc` (`285` `lv_fineweb2`, `59` `lv_wikipedia`, `75` `en_fineweb_edu`, `16` `code_python` — `344` Latvian docs total):

| Metric | `runa_49k` (`EXP-002`) | `runa_32k` (`EXP-000`) | `Qwen/Qwen4-35B-A3B` | `Qwen/Qwen2.5-0.5B` | Delta (`runa_49k` vs `Qwen4` / vs `Qwen2.5`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Vocab Size** | `49,152` | `32,768` | `248,077` | `151,665` | **`-80.2%` (`5.05×` smaller)** / `-67.6%` |
| **LV Holdout Fertility** (`tok/word`) | **`1.616`** | `1.778` | `2.833` | `3.365` | **`-43.0%` (`1.75×` fewer)** / **`-52.0%` (`2.08×` fewer)** |
| **LV Holdout Bytes/Token** | **`4.929`** | `4.479` | `2.810` | `2.367` | **`+75.4%`** / **`+108.2%`** |
| `lv_fineweb2` Bytes/Token (`285` docs) | **`5.015`** | `4.538` | `2.829` | `2.372` | `+77.3%` / `+111.4%` |
| `lv_wikipedia` Bytes/Token (`59` docs) | **`4.402`** | `4.108` | `2.690` | `2.328` | `+63.6%` / `+89.1%` |
| `en_fineweb_edu` Bytes/Token (`75` docs) | `4.176` | `4.061` | `4.513` | **`4.563`** | `-7.5%` / `-8.5%` |
| `code_python` Bytes/Token (`16` docs) | `4.077` | `4.090` | `4.264` | **`4.622`** | `-4.4%` / `-11.8%` |
| **Pretraining-Weighted B/tok** (`60/10/20/10`) | **`4.6562`** | `4.3428` | `3.1541` | `2.7675` | **`+47.6%`** / **`+68.2%`** |
| **Pretraining Tokens / GB** | **`214.77M`** | `230.26M` | `317.05M` | `361.33M` | **`-32.3%`** / **`-40.56%`** |
| **Holdout Vocab Utilization** (`435` docs) | `69.1%` | `76.0%` | — | `12.8%` | — |
| **Min Domain Roundtrip Rate** | **`1.0000`** | `1.0000` | `1.0000` | `1.0000` | Parity (`100%` lossless) |

*(Note: Scaling training from `40 MB` in `EXP-001` to `200 MB` in `EXP-002` at `49,152` vocab lifted LV `lv_fineweb2` density cleanly past `5.0 B/tok` and raised overall pretraining-weighted density from `4.455` to `4.6562` B/tok.)*

## 5. Derived Systems & Effective-Context Math

| Dimension | `runa_49k` (`49,152`) | `runa_32k` (`32,768`) | `Qwen4` (`248,077`) | `Qwen2.5` (`151,665`) |
| :--- | ---: | ---: | ---: | ---: |
| **Shard Storage Format** | `uint16` (`2 B/tok`, `16,384` headroom) | `uint16` (`2 B/tok`) | `uint32` (`4 B/tok`) | `uint32` (`4 B/tok`) |
| **Tied Embedding (`d_model = 1024`)** | `50.33M` | `33.55M` | `254.03M` | `155.30M` |
| **Tied Embedding (`d_model = 1536`)** | `75.50M` | `50.33M` | `381.05M` | `232.96M` |
| **Effective LV Context (Holdout)** | **`1.75×` Qwen4** (`2.08×` Qwen2.5) | `1.59×` Qwen4 (`1.89×` Qwen2.5) | `1.00×` | `0.84×` Qwen4 |
| **Effective LV Context (`PROBES`)** | **`1.73×` Qwen4** (`2.01×` Qwen2.5) | `1.55×` Qwen4 (`1.79×` Qwen2.5) | `1.00×` | `0.87×` Qwen4 |
| **Full Attention $O(N^2)$ Cost on Identical LV Text** | **`~0.325×` Qwen4** (`~0.23×` Qwen2.5) | `~0.40×` Qwen4 | `1.00×` | `~1.41×` Qwen4 |

At `seq_len = 4096` (or `8192`), `runa_49k` packs the same Latvian semantic content as **`~7,180` `Qwen4` tokens** (or `~8,500` `Qwen2.5` tokens), cutting quadratic attention FLOPs on identical Latvian text by **`~3.1×` vs `Qwen4`** (`(1 / 1.75)^2 ≈ 0.325×`) and **`~4.3×` vs `Qwen2.5`**, while `uint16` + `1.75×` fewer LV tokens yields **`~3.5×` smaller** Latvian binary shards on disk than `Qwen4`.

## 6. Engram Canonicalization & Qualitative Splits

* **Engram Canonical Map:** `49,152 -> 38,535` canonical IDs (**`-21.6%` reduction**).
* **Minimal-Pair Verification:** `verify_engram_minimal_pairs == True` (`māja`/`maja`, `kā`/`ka`, `zāle`/`zale`, `šis`/`sis`, `lācis`/`lacis` remain strictly disjoint).
* **Qualitative Splits (`LV_PROBE_SENTENCES` + Python `CODE_LINE`):**
  1. `LV_PROBE_1`: `runa_49k` **`17 tok`** vs `runa_32k` `19 tok` vs `Qwen4` `31 tok` vs `Qwen2.5` `39 tok` (`['Šodien', ' Rīgā', ' un', ' visā', ' Latvijā', ' gaidāms', ' main', 'īgs', ' mākoņu', ' daudzums', ',', ' bet', ' vējš', ' pie', 'rim', 's', '.']` — `'gaidāms'` and `'mākoņu'` now single tokens).
  2. `LV_PROBE_2`: `runa_49k` **`16 tok`** vs `runa_32k` `16 tok` vs `Qwen2.5` `36 tok`.
  3. `LV_PROBE_3`: `runa_49k` **`19 tok`** vs `runa_32k` `23 tok` vs `Qwen4` `37 tok` vs `Qwen2.5` `42 tok` (`runa_49k` encodes `' četrdesmit'`, `' āboli'`, `' ģimene'`, and `' ūdens'` as single whole-word tokens, whereas `Qwen4` still splits `' ģ'` and `' ū'` into raw multi-byte UTF-8 fragments).
  4. `CODE_LINE` (`"    inv_rms = (x.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()"`): `runa_49k` `29 tok` vs `runa_32k` `28 tok` vs `Qwen2.5` `26 tok`.

## 7. Status & Next Step

`data/tokenizer/runa_49k.json` (`49,152` vocab, `200 MB` byte-weighted `70/20/10`) is now the **frozen Phase 0 tokenizer** configured in [configs/phase0_data.yaml](../../configs/phase0_data.yaml) and defaulted across [train_tokenizer.py](../../src/runa/data/train_tokenizer.py), [eval_tokenizer.py](../../src/runa/data/eval_tokenizer.py), and [build_shards.py](../../src/runa/data/build_shards.py), ready for Phase 0 shard creation and Phase 1/2 `v0 → v1 (+Engram)` runs per [ADR-001](../architecture/001_training_plan_and_ablation_redesign.md).
