# EXP-000: Phase 0 — 32k Latvian-First BPE Tokenizer Benchmark

* **Date:** 2026-12-07
* **Git Commit:** `f7024c8`
* **Hardware:** 12-core CPU, 15 GiB RAM (no GPU)
* **Runtime:** Python `3.15.2` (`.venv`)
* **Config:** [configs/phase0_data.yaml](../../configs/phase0_data.yaml)

## 1. Exact Commands Executed

```bash
# 1. Train 32k Latvian-first BPE tokenizer on 10,000 streamed documents
.venv/bin/python -m runa.data.train_tokenizer \
  --config configs/phase0_data.yaml \
  --max-docs 10000 \
  --output data/tokenizer/runa_32k.json

# 2. Evaluate against Qwen/Qwen2.5-0.5B on built-in LV / EN / Code probes
.venv/bin/python -m runa.data.eval_tokenizer \
  --tokenizer data/tokenizer/runa_32k.json \
  --hf-compare Qwen/Qwen2.5-0.5B
```

## 2. Training Corpus & Build Metrics

* **Total Wall Time:** `23s` (including streaming from Hugging Face)
* **Pre-tokenized Word Chunks:** `438,807`
* **BPE Merges:** `32,504` (`256` base bytes + `8` special tokens + `32,504` merges = `32,768` vocab)

| Source | Docs Trained | Share | Target Weight |
| :--- | ---: | ---: | ---: |
| `lv_fineweb2` (`HuggingFaceFW/fineweb-2`, `lvs_Latn`) | 5,957 | 59.57% | 0.60 |
| `lv_wikipedia` (`wikimedia/wikipedia`, `20231101.lv`) | 1,066 | 10.66% | 0.10 |
| **Latvian Subtotal** | **7,023** | **70.23%** | **0.70** |
| `en_fineweb_edu` (`HuggingFaceFW/fineweb-edu`, `sample-10BT`) | 1,997 | 19.97% | 0.20 |
| `code_python` (`codeparrot/codeparrot-clean`) | 980 | 9.80% | 0.10 |
| **Total** | **10,000** | **100.00%** | **1.00** |

## 3. Held-Out Latvian Stream Evaluation (`200` docs)

Measured at the end of `train_tokenizer` on `200` cleaned Latvian documents:

* **Fertility:** `1.739` tokens/word
* **Bytes/Token:** `4.490` UTF-8 bytes/token
* **Lossless Roundtrip Rate:** `1.0000` (`100%`)

## 4. Head-to-Head Probe Benchmark (`runa` 32k vs `Qwen/Qwen2.5-0.5B` 151k)

Measured via `eval_tokenizer` (`29s` total including downloading `Qwen/Qwen2.5-0.5B` `tokenizer.json` at `7.03 MB`):

| Metric | `runa` (32k, 10k docs) | `Qwen/Qwen2.5-0.5B` (151k) | Relative Delta (Runa vs Qwen) |
| :--- | ---: | ---: | :--- |
| **Vocab Size** | `32,768` | `151,665` | **4.63× smaller** (`-78.4%`) |
| **LV Fertility** (`tok/word`, lower = better) | `1.90` | `3.40` | **`-44.1%` tokens** (`1.79×` fewer tokens) |
| **LV Bytes/Token** (higher = better) | `4.13` | `2.31` | **`+78.8%` density** (`1.79×` more bytes/token) |
| **EN Bytes/Token** (higher = better) | `4.14` | `4.93` | `-16.0%` |
| **Code Bytes/Token** (higher = better) | `2.73` | `3.01` | `-9.3%` |
| **LV Roundtrip Exact Rate** | `1.00` | `1.00` | Parity (`100%` lossless) |

## 5. Derived Systems & Parameter Math (`d_model = 1024` Reference)

| Dimension | `runa` (`32,768`) | `Qwen2.5` (`151,665`) | Impact for 300M–1B SLM |
| :--- | ---: | ---: | :--- |
| **Tied Embedding Params** (`vocab × 1024`) | `33.55M` | `155.30M` | Saves **`121.75M` params** for core layers |
| **Untied Embedding + LM Head** (`2 × vocab × 1024`) | `67.11M` | `310.61M` | Saves **`243.50M` params** |
| **Shard Storage Format** | `uint16` (`2 B/tok`) | `uint32` (`4 B/tok`) | **50% smaller** disk shards & I/O bandwidth |
| **Effective Latvian Context** | `1.79×` baseline | `1.00×` | Same `seq_len` fits ~79% more Latvian words |
| **Full Attention $O(N^2)$ Cost on Same LV Text** | `~0.31×` | `1.00×` | Up to **`~3.2×` less** quadratic attention FLOPs |

*(Note: `runa` also achieves near-exact 1:1 compression parity between Latvian `4.13 B/tok` and English `4.14 B/tok` with only a `32k` vocabulary trained on `10k` docs.)*

## 6. Engram Canonicalization Stats

* **Vocabulary Size:** `32,768`
* **Engram Canonical IDs:** `25,581` (**`-21.9%` reduction**)
* **Diacritic Rule:** Case and surrounding whitespace normalized; all 11 Latvian diacritics (`ā, č, ē, ģ, ī, ķ, ļ, ņ, š, ū, ž`) strictly preserved so minimal pairs (`māja`/`maja`, `kā`/`ka`, `zāle`/`zale`, `šis`/`sis`, `lācis`/`lacis`) remain distinct.

## 7. Qualitative Latvian Probe Splits

1. **`[19 tok]`** `['Šodien', ' Rīgā', ' un', ' visā', ' Latvijā', ' gaid', 'āms', ' main', 'īgs', ' māko', 'ņu', ' daudzums', ',', ' bet', ' vējš', ' pie', 'rim', 's', '.']`
2. **`[16 tok]`** `['Kā', ' zāle', ' aug', ' pie', ' mājas', ',', ' tā', ' arī', ' jaunie', ' vārdi', ' un', ' loc', 'ījumi', ' glabājas', ' atmiņā', '.']`
3. **`[23 tok]`** `['L', 'ūdz', 'am', ' pārbaudīt', ':', ' četr', 'desmit', ' septiņi', ' ā', 'bol', 'i', ',', ' ģimene', ',', ' šķ', 'ūn', 'is', ',', ' ž', 'ogs', ' un', ' ūdens', '.']`

**Observations:**
* High-frequency Latvian diacritic words (`Šodien`, `Rīgā`, `Latvijā`, `vējš`, `mājas`, `vārdi`, `glabājas`, `atmiņā`, `pārbaudīt`, `septiņi`, `ģimene`, `ūdens`) already merge into single tokens.
* Inflected forms split cleanly at stem + grammatical suffix boundaries (`gaid` + `āms`, `main` + `īgs`, `māko` + `ņu`, `loc` + `ījumi`).
* Lower-frequency words (`L`+`ūdz`+`am`, `ā`+`bol`+`i`, `ž`+`ogs`) over-split due to the `10,000`-doc smoke-test sample size.

## 8. Next Experiment (`EXP-001` Hypothesis)

Scale tokenizer training from `10,000` → `100,000` docs and compare **`32,768`** vs **`49,152`** vocab (both `uint16`-compatible) on the identical `eval_tokenizer` probes to tighten rare Latvian stems, English bytes/token, and Python code bytes/token.
