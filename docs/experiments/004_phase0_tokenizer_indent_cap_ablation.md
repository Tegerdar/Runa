# EXP-002c: Phase 0 — `R2` Indentation Space-Cap Sweep (`4` / `8` / `12` / `16`)

* **Date:** 2026-12-08
* **Git Commit:** `4addc9f` (executed offline via [src/runa/data/ablate_tokenizer_v2.py](../../src/runa/data/ablate_tokenizer_v2.py) `--experiment exp002c`)
* **Hardware:** 12-core CPU, 15 GiB RAM (no GPU)
* **Runtime:** Python `3.15.2` (`.venv`), `tokenizers==0.23.3`
* **Related:** [EXP-002b](003_phase0_tokenizer_regex_hygiene_ablation.md) | [ADR-003](../architecture/003_tokenizer_frontier_research_and_upgrade_plan.md)
* **Results Artifact:** `data/ablation_pool/exp002c_results.json` (gitignored under `/data/`)

---

## 1. Motivation & Exact Command Executed

In [EXP-002b](003_phase0_tokenizer_regex_hygiene_ablation.md), `R2_hygiene_bpe` eliminated `99.8%` of punctuation-attached words (`1,694 → 3`), wiped out divider bloat (`12 → 0`), and fixed Engram cross-context collisions (`(self`/`.gada`), while reducing `Code B/T` from `3.610` (`R0_baseline_bpe`) to `3.062` (`-0.548 B/T`).

`EXP-002c` isolates **only** the pure-space indentation cap (`[ ]{1,N}(?!\S)` and `\s{1,N}` via `make_r2_pattern(N)`) across `N ∈ {4, 8, 12, 16}` at `49,152` vocab (plus `N=12` at `65,536` vocab), keeping `min_frequency=5`, `max_token_length=24`, and `64` special tokens constant. This decomposes how much of the `Code B/T` drop came from splitting nested Python indentation vs. intentional punctuation detachment.

```bash
.venv/bin/python -m runa.data.ablate_tokenizer_v2 \
  --experiment exp002c \
  --pool-dir data/ablation_pool \
  --output-json data/ablation_pool/exp002c_results.json
```

All `5` variants trained on the exact same `40.01 MB` (`40,014,079` UTF-8 bytes, `10,928` docs) byte-weighted `lv70_en20_code10` pool and evaluated on the `2,000` disjoint held-out validation documents (`500` docs/source).

---

## 2. Held-Out Compression & Utilization (`2,000` Disjoint Docs = `500`/Source)

*(Reference baseline `R0_baseline_bpe` from [EXP-002b](003_phase0_tokenizer_regex_hygiene_ablation.md) included in the top row for direct comparison.)*

| Variant | Space Cap | Vocab | LV-FW2 B/T | LV-Wiki B/T | LV Fert | EN B/T | Code B/T | **Weighted B/T** | **Tok/GB** | Val Util | Train Unused | RT | Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R0_baseline_bpe` *(EXP-002b ref)* | unbounded (`43`) | `49,152` | `4.731` | `4.624` | `1.722` | `4.139` | `3.610` | **`4.455`** | `224.47M` | `92.7%` | `232` | `1.0000` | `6.8s` |
| `R2_sp4_49k` | `4` | `49,152` | `4.724` | `4.588` | `1.732` | `4.129` | `3.062` | **`4.350`** | `229.90M` | `92.6%` | `236` | `1.0000` | `6.2s` |
| `R2_sp8_49k` | `8` | `49,152` | `4.724` | `4.588` | `1.732` | `4.129` | `3.230` | **`4.382`** | `228.21M` | `92.6%` | `236` | `1.0000` | `7.3s` |
| **`R2_sp12_49k`** | **`12`** | **`49,152`** | `4.724` | `4.588` | `1.732` | `4.129` | **`3.277`** | **`4.391`** | `227.76M` | `92.6%` | `235` | `1.0000` | `7.8s` |
| `R2_sp16_49k` | `16` | `49,152` | `4.724` | `4.588` | `1.732` | `4.129` | `3.296` | **`4.394`** | `227.59M` | `92.6%` | `235` | `1.0000` | `8.3s` |
| `R2_sp12_65k` | `12` | `65,536` | `4.876` | `4.739` | `1.677` | `4.244` | `3.337` | **`4.520`** | `221.23M` | `87.5%` | `408` | `1.0000` | `8.8s` |

---

## 3. Vocabulary Hygiene & Engram Integrity

| Variant | PunctWords | Sp>4 (Max) | Div>20 | Punct>8 | LV>=16B | PartialUTF8 | NonLatin | Engram IDs (-%) | Ctx(`self`,`gada`) | MP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `R0_baseline_bpe` *(ref)* | `1,694` | `47 (43)` | `12` | `23` | `380` | `164` | `392` | `38,590` (`-21.5%`) | `False`/`False` | `True` |
| `R2_sp4_49k` | `3` | `2 (6)` | `0` | `0` | `375` | `166` | `403` | `37,593` (`-23.5%`) | `True`/`True` | `True` |
| `R2_sp8_49k` | `3` | `9 (8)` | `0` | `0` | `375` | `166` | `403` | `37,596` (`-23.5%`) | `True`/`True` | `True` |
| **`R2_sp12_49k`** | **`3`** | **`13 (12)`** | **`0`** | **`0`** | **`375`** | `166` | `403` | **`37,597` (`-23.5%`)** | **`True`/`True`** | **`True`** |
| `R2_sp16_49k` | `3` | `17 (16)` | `0` | `0` | `375` | `166` | `403` | `37,598` (`-23.5%`) | `True`/`True` | `True` |
| `R2_sp12_65k` | `3` | `15 (12)` | `0` | `0` | `616` | `183` | `579` | `49,584` (`-24.3%`) | `True`/`True` | `True` |

---

## 4. `Code B/T` Decomposition & Qualitative Indentation Splits

### 4.1 Exact Decomposition of the `R0 → R2` `Code B/T` Delta (`3.610 → 3.062`, `-0.548 B/T`)
1. **Indentation Space-Cap Effect (`+0.215 B/T` recovered at `sp12`, `39.2%` of the gap):**
   * `sp4 → sp8`: **`+0.168 B/T`** (`3.062 → 3.230`) for just `+7` vocab slots (`Sp>4: 2 → 9`).
   * `sp8 → sp12`: **`+0.047 B/T`** (`3.230 → 3.277`) for `+4` vocab slots (`Sp>4: 9 → 13`).
   * `sp12 → sp16`: only **`+0.019 B/T`** (`3.277 → 3.296`, marginal gain drops `2.5×`).
2. **Intentional Punctuation-Detachment Effect (`0.333 B/T`, `60.8%` of the gap at `sp12`):**
   * Comes strictly from separating `(`, `.`, `_`, `=` cleanly off code identifiers (`(self`, `.Tensor`, `.pow`, `=True`, `input_ids`)—matching the `Claude 5` syntax-granularity principle and guaranteeing `EngramCtx = (True, True)`.

### 4.2 Qualitative Nested Python Indentation (`py_nested_indent`) & `py_camelcase`
* **`py_nested_indent` (`4 / 8 / 12 / 16` spaces across 4 nested levels):**
  * `R2_sp4_49k` (`40 tok`): 16-space indent splits into **4 tokens** (`['    ', '    ', '    ', '   ']`); 12-space indent splits into **3 tokens** (`['    ', '    ', '   ']`).
  * `R2_sp8_49k` (`36 tok`): 8-space indent collapses to **1 token** (`['       ']`); 16-space indent drops to **2 tokens** (`['        ', '       ']`).
  * **`R2_sp12_49k` (`35 tok`)**: 12-space indent collapses to **1 token** (`['           ']`); 16-space indent stays **2 tokens** (`['            ', '   ']`).
  * `R2_sp16_49k` (`34 tok`): 16-space indent collapses to **1 token** (`['               ']`).
* **`py_camelcase` (`"        hiddenStates = self.rotaryEmbedding(queryStates, keyStates)"`):**
  * `R2_sp4_49k` (`23 tok`): `['    ', '   ', ' hidden', ...]`
  * `R2_sp8_49k` / **`R2_sp12_49k`** / `R2_sp16_49k` (`22 tok`): `['       ', ' hidden', 'St', 'ates', ' =', ' self', '.', 'rot', 'ary', 'E', 'mb', 'ed', 'ding', '(', 'query', 'St', 'ates', ',', ' key', 'St', 'ates', ')']`

---

## 5. Recorded Decision for Step 2 (Phase 0B Production Tokenizer)

1. **Lock in `R2_sp12` (`make_r2_pattern(max_spaces=12)`)** as the production pre-tokenizer regex for Step 2:
   * Captures **`92%`** of the achievable indentation recovery (`+0.215` out of `+0.234 B/T` at `sp16`) with only `13` `Sp>4` tokens (`max_space_len = 12`, vs `43` in `R0`), handling up to **3-level nested 4-space Python blocks** in a single indent token.
   * Preserves **zero-cost Latvian prose & English parity** (`4.724` LV-FW2 B/T, `1.732` LV fert, `4.129` EN B/T), `PunctWords = 3`, `Div>20 = 0`, `EngramCtx = (True, True)`, and `-23.5%` Engram canonical compression.
2. **Next Step (`Step 2`, after Phase 0B Stages 1–4 produce clean text):**
   * Promote `R2_sp12` + `min_frequency >= 5` + `max_token_length = 24` + `64` (or `128`) reserved special tokens into [tokenizer.py](../../src/runa/data/tokenizer.py) and [phase0_data.yaml](../../configs/phase0_data.yaml).
   * Train on `1–2 GB` of deduplicated, hygiene-filtered Phase 0B text and run one final `49,152` vs `65,536` (`R2_sp12_65k` hit `4.520` weighted B/T and `1.677` LV fert even on `40 MB`) utilization check before locking Stage 6 `RUNA0001` shards.
