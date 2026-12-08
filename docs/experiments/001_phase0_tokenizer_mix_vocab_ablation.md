# EXP-001: Phase 0 — Joint Vocabulary Size × Data Mix Tokenizer Ablation

* **Date:** 2026-12-08
* **Git Commit:** `a9ec840` (base; executed via [src/runa/data/ablate_tokenizer.py](../../src/runa/data/ablate_tokenizer.py))
* **Hardware:** 12-core CPU, 15 GiB RAM (no GPU)
* **Runtime:** Python `3.15.2` (`.venv`)
* **Config:** [configs/phase0_data.yaml](../../configs/phase0_data.yaml)

## 1. Hypothesis & Discovery of the Doc-vs-Byte Sampling Confound

In `EXP-000`, [configs/phase0_data.yaml](../../configs/phase0_data.yaml) specified a `60 / 10 / 20 / 10` (`70% LV / 20% EN / 10% Code`) **document-sampling** weight via `iter_weighted_streams`. Inspecting the actual stream sizes in the cached source pools proves that document weighting creates a severe byte-proportion confound because average document lengths differ by more than `3×`:

| Source | Val Docs | Val MB | Train Docs | Train MB | Avg Bytes / Doc | Effective Share under `60/10/20/10` Doc Sampling (`10k` docs) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lv_fineweb2` | 500 | 1.70 | 10,333 | 31.50 | `3,064.9 B` | **`41.5%`** (vs 60% nominal) |
| `lv_wikipedia` | 500 | 3.55 | 1,358 | 5.67 | `4,962.9 B` | **`13.5%`** (vs 10% nominal) |
| **Latvian Subtotal** | **1,000** | **5.25** | **11,691** | **37.17** | — | **`55.0%`** (vs 70% nominal) |
| `en_fineweb_edu` | 500 | 2.19 | 2,550 | 12.63 | `4,858.6 B` | **`23.0%`** (vs 20% nominal) |
| `code_python` | 500 | 4.67 | 952 | 9.25 | `9,586.3 B` | **`22.0%`** (vs 10% nominal) |
| **Total** | **2,000** | **12.11** | **15,193** | **59.05** | — | **`100.0%`** |

Because BPE merge statistics are governed by token/byte counts rather than document counts, doc-weighted `70/20/10` actually trained `EXP-000` on **`55.0% LV / 23.0% EN / 22.0% Code` by UTF-8 bytes**.

**Goal of `EXP-001`:** Control every training run to an exact **`40.0 MB` (`40,000,000` UTF-8 bytes)** corpus budget and jointly test **3 `uint16`-compatible vocabulary sizes** (`32,768`, `49,152`, `65,536`) × **4 byte-controlled data mixes** (`12` tokenizers total) on a strictly disjoint `2,000`-document held-out validation set (`500` docs/source), recording quantitative proof for both the mix and vocabulary size decisions.

## 2. Exact Commands Executed

```bash
# 1. Stream and cache strictly disjoint validation (500/source) and training pools
.venv/bin/python -m runa.data.ablate_tokenizer \
  --config configs/phase0_data.yaml \
  --pool-dir data/ablation_pool \
  --train-mb 40 \
  --val-docs-per-source 500 \
  --fetch-only

# 2. Run the 4 mixes × 3 vocab sizes (12 tokenizers) offline on the exact same pools
.venv/bin/python -m runa.data.ablate_tokenizer \
  --config configs/phase0_data.yaml \
  --pool-dir data/ablation_pool \
  --train-mb 40 \
  --val-docs-per-source 500 \
  --no-fetch \
  --output-json data/ablation_pool/exp001_results.json
```

## 3. Experimental Design & Decision Objective

### 3.1 Byte-Controlled Data Mixes (`40.0 MB` UTF-8 per mix)

| Mix ID | `lv_fineweb2` | `lv_wikipedia` | `en_fineweb_edu` | `code_python` | Total Docs | Actual Bytes | Rationale |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `lv85_en10_code05` | `74.85%` | `9.99%` | `10.06%` | `5.10%` | `11,745` | `40.081 MB` | Latvian-heavy (`85/10/5`) |
| `lv70_en20_code10` | `59.98%` | `10.01%` | `19.99%` | `10.02%` | `10,928` | `40.014 MB` | True byte-weighted `70/20/10` target |
| `lv55_en23_code22` | `41.50%` | `13.49%` | `22.99%` | `22.02%` | `9,586` | `40.020 MB` | Exact byte equivalent of `EXP-000` doc weights |
| `lv50_en30_code20` | `39.98%` | `10.01%` | `30.01%` | `19.99%` | `9,561` | `40.022 MB` | English/Code-heavy (`50/30/20`) |

### 3.2 Primary Objective: Pretraining-Weighted Bytes/Token
For pretraining on a true `60% lv_fineweb2 / 10% lv_wikipedia / 20% en_fineweb_edu / 10% code_python` byte mixture, exact aggregate compression is the weighted harmonic mean of per-domain bytes/token:

$$\text{Weighted B/tok} = \left(\sum_{d} \frac{w_d}{\text{B/tok}_d}\right)^{-1}, \qquad \text{Tokens/GB} = \frac{10^9}{\text{Weighted B/tok}}$$

Maximizing `Weighted B/tok` directly minimizes tokens per gigabyte of pretraining data, maximizing effective context length and minimizing Transformer attention/compute FLOPs per byte.

## 4. Full 12-Run Held-Out Validation Results (`2,000` Disjoint Docs)

Every single run hit its exact target vocabulary (`32,768`, `49,152`, `65,536`), passed `1.0000` lossless UTF-8 roundtrip across all 4 domains, and passed all Engram diacritic minimal-pair checks (`māja`/`maja`, `kā`/`ka`, `zāle`/`zale`, `šis`/`sis`, `lācis`/`lacis` = `True`).

| Mix | Vocab | LV-FW2 B/T | LV-Wiki B/T | LV Fert | EN B/T | Code B/T | **Weighted B/T** | **Tok/GB** | Val Util | Engram IDs (-%) | RT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lv85_en10_code05` | `32,768` | `4.554` | `4.446` | `1.790` | `3.743` | `3.273` | **`4.197`** | `238.24M` | `96.0%` | `26,138` (`-20.2%`) | `1.0000` |
| `lv85_en10_code05` | `49,152` | `4.792` | `4.676` | `1.702` | `3.960` | `3.446` | **`4.422`** | `226.14M` | `91.3%` | `38,814` (`-21.0%`) | `1.0000` |
| `lv85_en10_code05` | `65,536` | `4.939` | `4.824` | `1.650` | `4.097` | `3.545` | **`4.561`** | `219.25M` | `85.7%` | `51,425` (`-21.5%`) | `1.0000` |
| `lv70_en20_code10` | `32,768` | `4.484` | `4.380` | `1.817` | `3.949` | `3.466` | **`4.235`** | `236.13M` | `96.6%` | `25,983` (`-20.7%`) | `1.0000` |
| **`lv70_en20_code10`** | **`49,152`** | `4.731` | `4.624` | `1.722` | `4.139` | `3.610` | **`4.455`** | **`224.47M`** | `92.7%` | `38,590` (`-21.5%`) | `1.0000` |
| `lv70_en20_code10` | `65,536` | `4.889` | `4.777` | `1.667` | `4.259` | `3.703` | **`4.595`** | `217.63M` | `87.9%` | `51,034` (`-22.1%`) | `1.0000` |
| `lv55_en23_code22` | `32,768` | `4.396` | `4.334` | `1.842` | `4.011` | `3.650` | **`4.223`** | `236.80M` | `96.8%` | `25,619` (`-21.8%`) | `1.0000` |
| `lv55_en23_code22` | `49,152` | `4.651` | `4.577` | `1.743` | `4.195` | `3.784` | **`4.445`** | `224.96M` | `93.3%` | `38,028` (`-22.6%`) | `1.0000` |
| `lv55_en23_code22` | `65,536` | `4.820` | `4.739` | `1.683` | `4.305` | `3.870` | **`4.590`** | `217.88M` | `88.9%` | `50,416` (`-23.1%`) | `1.0000` |
| `lv50_en30_code20` | `32,768` | `4.367` | `4.286` | `1.860` | `4.086` | `3.639` | **`4.217`** | `237.14M` | `96.9%` | `25,495` (`-22.2%`) | `1.0000` |
| `lv50_en30_code20` | `49,152` | `4.621` | `4.536` | `1.758` | `4.258` | `3.777` | **`4.438`** | `225.32M` | `93.4%` | `37,834` (`-23.0%`) | `1.0000` |
| `lv50_en30_code20` | `65,536` | `4.796` | `4.703` | `1.695` | `4.358` | `3.861` | **`4.584`** | `218.16M` | `88.9%` | `50,299` (`-23.2%`) | `1.0000` |

## 5. Built-in `PROBES` Benchmark (Direct Comparison to `EXP-000`)

| Mix | Vocab | LV Fert | LV B/Tok | EN B/Tok | Code B/Tok | LV RT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lv85_en10_code05` | `32,768` | `1.755` | `4.480` | `3.763` | `2.489` | `1.00` |
| `lv85_en10_code05` | `49,152` | `1.618` | `4.861` | `3.918` | `2.544` | `1.00` |
| `lv85_en10_code05` | `65,536` | `1.578` | `4.981` | `4.145` | `2.726` | `1.00` |
| `lv70_en20_code10` | `32,768` | `1.804` | `4.359` | `4.028` | `2.573` | `1.00` |
| **`lv70_en20_code10`** | **`49,152`** | **`1.686`** | **`4.663`** | **`4.333`** | **`2.632`** | `1.00` |
| `lv70_en20_code10` | `65,536` | `1.618` | `4.861` | `4.469` | `2.759` | `1.00` |
| `lv55_en23_code22` | `32,768` | `1.873` | `4.199` | `4.269` | `2.694` | `1.00` |
| `lv55_en23_code22` | `49,152` | `1.716` | `4.583` | `4.469` | `2.827` | `1.00` |
| `lv55_en23_code22` | `65,536` | `1.677` | `4.690` | `4.613` | `2.862` | `1.00` |
| `lv50_en30_code20` | `32,768` | `1.922` | `4.092` | `4.206` | `2.694` | `1.00` |
| `lv50_en30_code20` | `49,152` | `1.735` | `4.531` | `4.540` | `2.793` | `1.00` |
| `lv50_en30_code20` | `65,536` | `1.677` | `4.690` | `4.689` | `2.862` | `1.00` |

## 6. Quantitative Proofs & Systems Tradeoff Analysis

### Proof 1 — Data Mix Ordering Is Invariant Across All Vocabulary Sizes
At **every** tested vocabulary size (`32,768`, `49,152`, `65,536`), the ranking by pretraining-weighted bytes/token is identical:

$$\texttt{lv70\_en20\_code10} > \texttt{lv55\_en23\_code22} > \texttt{lv50\_en30\_code20} > \texttt{lv85\_en10\_code05}$$

* `lv70_en20_code10` (`4.235` / `4.455` / `4.595`) beats the accidental doc-weighted mix `lv55_en23_code22` (`4.223` / `4.445` / `4.590`) at every vocab size, and also improves LV `PROBES` fertility over `EXP-000` (`1.804` vs `1.90` at `32k`; `1.686` at `49k`).
* `lv85_en10_code05` pushes Latvian density highest (`4.538`–`4.922` LV B/tok), but starves English (`-0.206 B/tok` vs `lv70` at `32k`) and Code (`-0.193 B/tok`), making it the worst overall mix on a `70/20/10` pretraining budget (`4.197` at `32k`, `4.422` at `49k`, `4.561` at `65k`).
* `lv50_en30_code20` over-allocates merges to English/Code (`+0.137` EN / `+0.173` Code vs `lv70` at `32k`), hurting Latvian density (`-0.113` LV B/tok) and lowering aggregate `Weighted B/tok`.

### Proof 2 — Marginal Efficiency Knee (`49,152` vs `32,768` vs `65,536`, `d_model = 1024`)

| Transition | Tied Emb Delta (`d=1024`) | Untied Emb Delta (`d=1024`) | Tokens/GB Saved (`lv70`) | Efficiency (`%` Saved / `+10M` Tied Emb) | Val Util Drop (`2k` docs) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `32,768 → 49,152` | `+16.78M` (`33.55M → 50.33M`) | `+33.55M` (`67.11M → 100.66M`) | **`-4.94%`** (`236.13M → 224.47M`) | **`2.94% / 10M`** | `96.6% → 92.7%` |
| `49,152 → 65,536` | `+16.78M` (`50.33M → 67.11M`) | `+33.55M` (`100.66M → 134.22M`) | **`-3.04%`** (`224.47M → 217.63M`) | **`1.81% / 10M`** (`-38%` marginal slope) | `92.7% → 87.9%` |

* Across all 4 mixes, `32k → 49k` saves `4.94%–5.08%` tokens (`2.94%–3.03%` per `10M` tied embedding params), whereas `49k → 65k` drops sharply to `3.04%–3.18%` (`1.81%–1.89%` per `10M` tied embedding params).
* At `65,536`, `12.1%` (`~7,930` tokens on `lv70`) of the vocabulary does not appear even once across `2,000` held-out validation documents (`87.9%` utilization), and at `d_model = 1024` untied embeddings would consume `134.22M` parameters (`44.7%` of a `300M` model).

## 7. Qualitative Split Comparison (`lv70_en20_code10`)

* **Latvian Probe 3** (*"Lūdzam pārbaudīt: četrdesmit septiņi āboli, ģimene, šķūnis, žogs un ūdens."*):
  * `32,768` (`21 tok`): `['L', 'ūdzam', ' pārbaudīt', ':', ' četr', 'desmit', ' septiņi', ' āb', 'oli', ',', ' ģimene', ',', ' šķ', 'ū', 'nis', ',', ' ž', 'ogs', ' un', ' ūdens', '.']`
  * `49,152` (`20 tok`): merges `' četrdesmit'` cleanly as one token.
  * `65,536` (`17 tok`): additionally merges `'Lūdzam'`, `' žogs'`, and `' šķū'+'nis'`.
* **Python Code Line** (`"    inv_rms = (x.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()"`):
  * `32,768` (`30 tok`) → `49,152` (`29 tok`, merges `'qrt'`) → `65,536` (`27 tok`, merges `'.pow'`, `' eps'`).

## 8. Recorded Architectural Decisions & Next Action

1. **Primary Tokenizer Configuration (Default / 1B Flagship & Shared Pretraining Corpus):**
   * **Decision:** **`vocab_size = 49,152`** trained on **byte-weighted `lv70_en20_code10`** (`60% lv_fineweb2 / 10% lv_wikipedia / 20% en_fineweb_edu / 10% code_python` measured in UTF-8 bytes, not document counts).
   * **Proof:** Highest `Weighted B/tok` at the marginal-efficiency knee (`4.455 B/tok`, `4.716` LV val B/tok, `1.722` LV val fertility, `92.7%` val utilization, `38,590` Engram canonical IDs `-21.5%`, `uint16`-compatible with `16,384` headroom, `50.33M` tied embeddings at `d=1024`).
2. **Compact Option for Parameter-Tight Ablations (`<= 300M` Untied Models):**
   * **Decision:** **`vocab_size = 32,768`** on the same **byte-weighted `lv70_en20_code10`** mix (`4.235` weighted B/tok, `96.6%` val utilization, `33.55M` tied embeddings — preserves `16.78M` tied / `33.55M` untied parameters for Transformer layers).
3. **Rejected Configurations:**
   * **`65,536` vocab:** `38%` lower marginal token savings per embedding parameter (`1.81%` vs `2.94%` per `10M`), `12.1%` unused validation tail, and `67.11M` tied / `134.22M` untied embedding bloat.
   * **Unnormalized doc-weighted sampling (`lv55_en23_code22`) and extreme mixes (`lv85`, `lv50`):** All strictly dominated by byte-weighted `lv70_en20_code10` across all 3 vocabulary sizes.
4. **Next Action (`EXP-002`):** Add optional byte-weighted sampling (`weight_by: bytes`) to [src/runa/data/sources.py](../../src/runa/data/sources.py) so production tokenizer training enforces exact `60/10/20/10` UTF-8 byte ratios at `200+ MB` (`100k+` docs) scale, and train the production `runa_48k` (`49,152`) tokenizer before building Phase 0 binary shards.
