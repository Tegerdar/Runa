# Runa Experiment Log

> **Lab convention:** Every experiment records the exact CLI command, Git commit, hardware environment, raw metrics, derived systems math, and concrete takeaways before moving to the next rung.

| ID | Date | Experiment | Hardware | Key Result | Report |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `EXP-000` | 2026-12-07 | Phase 0: 32k Latvian BPE Tokenizer (`10k` docs) vs `Qwen/Qwen2.5-0.5B` | 12-core CPU, 15 GiB RAM | `1.90` vs `3.40` LV fertility (`-44.1%` tokens); `4.13` vs `2.31` LV bytes/tok (`+78.8%`); Engram `-21.9%` | [000_phase0_tokenizer_benchmark.md](000_phase0_tokenizer_benchmark.md) |
| `EXP-001` | 2026-12-08 | Phase 0: Joint Vocab Size (`32k/48k/64k`) × Byte-Weighted Data Mix (`4` mixes, `40 MB`/run) | 12-core CPU, 15 GiB RAM | Proven `lv70_en20_code10` byte-mix wins at every vocab; `49,152` selected (`4.455` weighted B/tok, `1.722` LV fert, `92.7%` util, Engram `-21.5%`) | [001_phase0_tokenizer_mix_vocab_ablation.md](001_phase0_tokenizer_mix_vocab_ablation.md) |
| `EXP-002` | 2026-12-08 | Phase 0: Production `49k` (`49,152`) Tokenizer on `200 MB` Byte-Weighted `70/20/10` Mix | 12-core CPU, 15 GiB RAM | `1.70` vs `3.40` LV `PROBES` fert (`2.00×` fewer tokens vs `Qwen2.5`); `4.929` LV holdout B/tok (`4.6562` weighted B/tok); Engram `-21.6%` (`38,535` IDs) | [002_phase0_runa49k_production_tokenizer.md](002_phase0_runa49k_production_tokenizer.md) |
