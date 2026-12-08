# EXP-002b: Phase 0 — Pre-Tokenizer Regex, Hygiene Guards, Unigram, and `49k` vs `65k` Ablation

* **Date:** 2026-12-08
* **Git Commit:** `4addc9f` (executed offline via [src/runa/data/ablate_tokenizer_v2.py](../../src/runa/data/ablate_tokenizer_v2.py))
* **Hardware:** 12-core CPU, 15 GiB RAM (no GPU)
* **Runtime:** Python `3.15.2` (`.venv`), `tokenizers==0.23.3`
* **Architecture Context:** [ADR-003 — Frontier Tokenization Research, `runa_49k` Audit, and Upgrade Plan](../architecture/003_tokenizer_frontier_research_and_upgrade_plan.md)
* **Results Artifact:** `data/ablation_pool/exp002b_results.json` (gitignored under `/data/`)

---

## 1. Exact Command Executed

```bash
.venv/bin/python -m runa.data.ablate_tokenizer_v2 \
  --pool-dir data/ablation_pool \
  --output-json data/ablation_pool/exp002b_results.json
```

All `6` variants trained on the **exact same `40.01 MB` (`40,014,079` UTF-8 bytes, `10,928` docs) byte-weighted `lv70_en20_code10` pool** cached in `data/ablation_pool/` (`24.00 MB` `lv_fineweb2`, `4.01 MB` `lv_wikipedia`, `8.00 MB` `en_fineweb_edu`, `4.01 MB` `code_python`) and evaluated on the **exact same `2,000` disjoint held-out validation documents** (`500` docs/source).

---

## 2. Controlled Variant Matrix

| Variant ID | Model | Regex | Vocab | `min_freq` | `max_token_length` | Special Tokens | Merges |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `R0_baseline_bpe` | `BPE` | `R0` (`LATVIAN_PRETOKENIZER_PATTERN`) | `49,152` | `2` | `None` | `8` | `48,888` |
| `R1_o200k_bpe` | `BPE` | `R1` (`o200k` `\p{Lu}`/`\p{Ll}`/`\p{M}` + `[^\r\n\p{L}\p{N}]?`) | `49,152` | `2` | `None` | `8` | `48,888` |
| `R2_clean_bpe` | `BPE` | `R2` (`o200k` + space-only prefix ` ?` + capped spaces `{1,4}` / punct `{1,4}`) | `49,152` | `2` | `None` | `8` | `48,888` |
| `R2_hygiene_bpe` | `BPE` | `R2` | `49,152` | `5` | `24` | `64` | `48,832` |
| `R2_hygiene_unigram` | `Unigram` | `R2` | `49,152` | — | `24` (`max_piece_length`) | `64` | — |
| `R2_hygiene_bpe_65k` | `BPE` | `R2` | `65,536` | `5` | `24` | `64` | `65,216` |

---

## 3. Held-Out Compression & Utilization (`2,000` Disjoint Docs = `500`/Source)

| Variant | Vocab | LV-FW2 B/T | LV-Wiki B/T | LV Fert | EN B/T | Code B/T | **Weighted B/T** | **Tok/GB** | Val Util | Train Unused | RT | Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R0_baseline_bpe` | `49,152` | `4.731` | `4.624` | `1.722` | `4.139` | `3.610` | **`4.455`** | `224.47M` | `92.7%` | `232` | `1.0000` | `6.8s` |
| `R1_o200k_bpe` | `49,152` | `4.733` | `4.626` | `1.721` | `4.144` | `3.600` | **`4.456`** | `224.43M` | `92.9%` | `215` | `1.0000` | `8.8s` |
| `R2_clean_bpe` | `49,152` | `4.724` | `4.589` | `1.731` | `4.130` | `3.062` | **`4.350`** | `229.87M` | `92.7%` | `236` | `1.0000` | `8.3s` |
| **`R2_hygiene_bpe`** | **`49,152`** | `4.724` | `4.588` | `1.732` | `4.129` | `3.062` | **`4.350`** | `229.90M` | `92.6%` | `236` | `1.0000` | `9.1s` |
| `R2_hygiene_unigram` | `49,152` | `3.941` | `3.832` | `2.074` | `3.566` | `2.422` | **`3.627`** | `275.71M` | `83.5%` | `60` | `1.0000` | `32.0s` |
| `R2_hygiene_bpe_65k` | `65,536` | `4.876` | `4.739` | `1.677` | `4.245` | `3.115` | **`4.477`** | `223.37M` | `87.5%` | `408` | `1.0000` | `11.6s` |

### Built-in `PROBES` Summary

| Variant | Vocab | LV Fert | LV B/Tok | EN B/Tok | Code B/Tok | LV RT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `R0_baseline_bpe` | `49,152` | `1.6863` | `4.6628` | `4.3333` | `2.6322` | `1.00` |
| `R1_o200k_bpe` | `49,152` | `1.6863` | `4.6628` | `4.3333` | `2.6322` | `1.00` |
| `R2_clean_bpe` | `49,152` | `1.6863` | `4.6628` | `4.2687` | `2.4891` | `1.00` |
| `R2_hygiene_bpe` | `49,152` | `1.6863` | `4.6628` | `4.2687` | `2.4891` | `1.00` |
| `R2_hygiene_unigram` | `49,152` | `2.1569` | `3.6455` | `3.4458` | `1.8770` | `1.00` |
| `R2_hygiene_bpe_65k` | `65,536` | `1.6078` | `4.8902` | `4.4000` | `2.5444` | `1.00` |

---

## 4. Vocabulary Hygiene & Engram Integrity

| Variant | PunctWords | Sp>4 (Max) | Div>20 | Punct>8 | LV>=16B | PartialUTF8 | NonLatin | Engram IDs (-%) | Ctx(`self`,`gada`) | MP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `R0_baseline_bpe` | `1,694` | `47 (43)` | `12` | `23` | `380` | `164` | `392` | `38,590` (`-21.5%`) | `False`/`False` | `True` |
| `R1_o200k_bpe` | `1,633` | `47 (43)` | `12` | `23` | `362` | `165` | `393` | `38,562` (`-21.6%`) | `False`/`False` | `True` |
| `R2_clean_bpe` | `3` | `2 (6)` | `0` | `0` | `375` | `166` | `404` | `37,580` (`-23.5%`) | `True`/`True` | `True` |
| **`R2_hygiene_bpe`** | **`3`** | **`2 (6)`** | **`0`** | **`0`** | **`375`** | `166` | `403` | **`37,593` (`-23.5%`)** | **`True`/`True`** | **`True`** |
| `R2_hygiene_unigram` | `1` | `0 (4)` | `0` | `0` | `775` | `371` | `651` | `38,249` (`-22.2%`) | `True`/`True` | `True` |
| `R2_hygiene_bpe_65k` | `3` | `2 (6)` | `0` | `0` | `616` | `183` | `579` | `49,583` (`-24.3%`) | `True`/`True` | `True` |

---

## 5. Qualitative Split & Engram Cross-Context Comparisons

### 5.1 Code & Latvian Punctuation Boundary Probes
* **`py_forward`** (`"    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:"`):
  * `R0_baseline_bpe` / `R1_o200k_bpe` (`19 tok`): `['   ', ' def', ' forward', '(self', ',', ' input', '_ids', ':', ' tor', 'ch', '.T', 'ensor', ')', ' ->', ' tor', 'ch', '.T', 'ensor', ':']`
  * **`R2_hygiene_bpe`** (`21 tok`): `['   ', ' def', ' forward', '(', 'self', ',', ' input', '_', 'ids', ':', ' tor', 'ch', '.', 'Tensor', ')', ' ->', ' tor', 'ch', '.', 'Tensor', ':']`
* **`code_line`** (`"    inv_rms = (x.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()"`):
  * `R0_baseline_bpe` / `R1_o200k_bpe` (`29 tok`): `['   ', ' inv', '_r', 'ms', ' =', ' (', 'x', '.p', 'ow', '(', '2', ').', 'mean', '(d', 'im', '=-', '1', ',', ' keep', 'dim', '=True', ')', ' +', ' e', 'ps', ').', 'rs', 'qrt', '()']`
  * **`R2_hygiene_bpe`** (`31 tok`): `['   ', ' inv', '_', 'r', 'ms', ' =', ' (', 'x', '.', 'pow', '(', '2', ').', 'mean', '(', 'dim', '=-', '1', ',', ' keep', 'dim', '=', 'True', ')', ' +', ' e', 'ps', ').', 'rs', 'qrt', '()']`
* **`lv_mixed_punct`** (`"Šodien Rīgā 2026.gada māja (RTU)!"`):
  * `R0_baseline_bpe` / `R1_o200k_bpe` (`14 tok`): `['Šodien', ' Rīgā', ' ', '2', '0', '2', '6', '.gada', ' māja', ' (', 'R', 'TU', ')', '!']`
  * **`R2_hygiene_bpe`** (`14 tok`): `['Šodien', ' Rīgā', ' ', '2', '0', '2', '6', '.', 'gada', ' māja', ' (', 'RTU', ')', '!']`

### 5.2 Engram Cross-Context Canonical Consistency
* **`R0_baseline_bpe` / `R1_o200k_bpe` (Broken on Punctuation Contexts):**
  * `"(self"` → `['(self']` (canonical ID: **`None`** — misses `'self'`) vs. `" self"` → `[' self']` (`463`) vs. `".self"` → `['.', 'self']` (`463`).
  * `"2026.gada"` → `['2', '0', '2', '6', '.gada']` (canonical ID: **`None`** — misses `'gada'`) vs. `" gada"` → `[' gada']` (`573`).
* **`R2_hygiene_bpe` (100% Consistent):**
  * `"(self"` → `['(', 'self']` (`515`), `" self"` → `[' self']` (`515`), `".self"` → `['.', 'self']` (`515`).
  * `"2026.gada"` → `['2', '0', '2', '6', '.', 'gada']` (`625`), `" gada"` → `[' gada']` (`625`).

---

## 6. Key Findings & Decisions

1. **`R2_hygiene_bpe` fixes syntax, vocabulary hygiene, and Engram cross-context collisions at virtually zero Latvian prose cost:**
   * Punctuation-attached word tokens drop by **`99.8%`** (`1,694 → 3`), `Sp>4` drops `47 (max 43) → 2 (max 6)`, `Div>20` drops `12 → 0`, and `Punct>8` drops `23 → 0`—while keeping all `375` long Latvian compound tokens (`>=16` UTF-8 bytes) intact.
   * Latvian web compression (`LV-FW2 B/T`) moves by only **`-0.15%`** (`4.731 → 4.724`), and built-in Latvian `PROBES` remain identical (`1.6863` fertility, `4.6628 B/tok`).
   * Engram canonical compression improves from `-21.5%` to **`-23.5%`** (`38,590 → 37,593` canonical IDs) because punctuation-separated words collapse cleanly onto shared stem/word entries.
2. **Changing `R0` → `R1` alone was insufficient:** Keeping `[^\r\n\p{L}\p{N}]?` in `R1_o200k_bpe` left `1,633` punctuation-attached word tokens and still broke `(self` / `.gada` Engram canonicalization. Removing that non-space punctuation prefix (` ?` in `R2`) was the decisive fix.
3. **Reserving 64 special tokens + `max_token_length=24` + `min_frequency=5` is free:** `R2_clean_bpe` and `R2_hygiene_bpe` score identically (`4.350` weighted B/T, `4.724` LV-FW2 B/T, `92.7%` vs `92.6%` val util) while giving Phase 4 SFT/RL `<|think|>`, `<|tool_call|>`, `<|tool_response|>`, `<|unk|>`, and 44 reserved slots upfront.
4. **Why `Code B/T` changed (`3.610 → 3.062`) and one easy refinement for Step 2:**
   * Part of the drop is intentional and beneficial (per the `Claude 5` granularity lesson): separating `(`, `.`, `_`, `=` stops fusing `(self`, `.Tensor`, `.pow`, `(dim`, `=True`.
   * The rest comes from capping `R2` indentation spaces at `[ ]{1,4}`, which splits 8- and 12-space Python indents into multiple tokens. In Step 2, relaxing space-run caps to `[ ]{1,8}` (or `{1,12}`) preserves multi-level code indentation while keeping punctuation strictly detached.
5. **ByteLevel Unigram (`R2_hygiene_unigram`) is decisively rejected:** It loses `-16.6%` weighted density (`3.627` vs `4.350`), worsens LV fertility (`2.074` vs `1.732`), drops val utilization to `83.5%`, creates `371` partial UTF-8 tokens (`2.2×` BPE), and takes `3.5×` longer to train (`32.0s` vs `9.1s`).
6. **BPE "scaffold/unused" tokens are negligible (`0.48%`):** Re-encoding the 40 MB training corpus showed only `215–236` unused non-special tokens out of `49,152` (`~0.48%`), so custom PickyBPE/Scaffold-BPE tooling is unnecessary over native Rust `BpeTrainer`.
7. **`65,536` (`R2_hygiene_bpe_65k`) remains a live candidate for Phase 0B (`1–2 GB` clean pool):** Even on `40 MB`, `65,536` lifted `Weighted B/T` to `4.477` (`1.677` LV fert, `-24.3%` Engram). Once Stages 1–4 of Phase 0B produce a clean `1–2 GB` corpus, run a final `49,152` vs `65,536` check with `R2` (`{1,8}` indent spaces) + `min_frequency >= 5` + `max_token_length = 24` before locking Stage 6 shards.
