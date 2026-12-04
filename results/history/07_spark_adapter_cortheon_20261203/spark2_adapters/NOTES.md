# DGX Spark (`GB10`) ModelOpt NVFP4 Adapter & LoopCD Ablation Receipts

Archived receipts from the DGX Spark (`NVIDIA GB10`, `sm_121`) evaluation suite on `Inkling-2-Mini` ModelOpt NVFP4 checkpoints with `DFlash2 FP8`, FP8 KV cache, `context=32768`, and `parallel=8`.

These 24 JSONL files (`3` single-pass arms × `8` suites = `362` unique rows per arm, `0` request errors) complement the parent folder's Phase 2D Gated Cortheon receipts (`../mo_pi_prime_cortheon__*.jsonl` and `../mo_prime_cortheon__*.jsonl`), providing the paired `pi_prime_l05` baseline plus the `hermes_l05` adapter comparison and the `pi_noloop` (`LoopCD-Logits = 0.0`) ablation.

## Arms Archived Here

| Arm | Checkpoint | `LoopCD-Logits` | Notes |
|---|---|---:|---|
| `hermes_l05` | `inkling-2-mini-hermes-adapted` | `0.5` | Hermes-adapted LoRA merged onto ModelOpt base |
| `pi_noloop` | `inkling-2-mini-pi-adapted` | `0.0` | LoopCD disabled ablation on Pi-adapted checkpoint |
| `pi_prime_l05` | `inkling-2-mini-pi-plus-prime` | `0.5` | Combined Pi + Prime adapter baseline paired with `../mo_pi_prime_cortheon__*.jsonl` |

## 1. Multi-Turn Agentic Harnesses (`agent_harnesses`, `n = 36` per arm)

| Arm | Overall | Harness | Pass | Mean Turns | Calls (Fail) | Zero-Code | Loops | Mean Comp Toks | Med Wall (s) | DFlash2 Accept | Mean Decode tok/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hermes_l05` | 23/36 (63.9%) | `pi_schema` | 8/12 | 5.75 | 64 (0) | 0 | 0 | 4299.4 | 47.56 | 0.5219 | 76.43 |
| `hermes_l05` | 23/36 (63.9%) | `hermes_schema` | 7/12 | 3.42 | 34 (0) | 0 | 0 | 3282.3 | 41.89 | 0.5301 | 72.96 |
| `hermes_l05` | 23/36 (63.9%) | `notools_repl` | 8/12 | 3.58 | 31 (0) | 0 | 0 | 2688.7 | 32.77 | 0.5671 | 62.20 |
| `pi_noloop` | 18/36 (50.0%) | `pi_schema` | 6/12 | 4.25 | 44 (0) | 0 | 0 | 4768.2 | 48.03 | 0.5520 | 85.44 |
| `pi_noloop` | 18/36 (50.0%) | `hermes_schema` | 5/12 | 3.83 | 43 (0) | 0 | 0 | 4521.1 | 46.30 | 0.5565 | 85.29 |
| `pi_noloop` | 18/36 (50.0%) | `notools_repl` | 7/12 | 4.67 | 42 (0) | 3 | 2 | 4744.8 | 49.10 | 0.5727 | 73.59 |
| `pi_prime_l05` | 23/36 (63.9%) | `pi_schema` | 8/12 | 5.08 | 58 (0) | 0 | 0 | 2097.9 | 29.17 | 0.6088 | 78.62 |
| `pi_prime_l05` | 23/36 (63.9%) | `hermes_schema` | 7/12 | 3.92 | 40 (0) | 0 | 0 | 1621.8 | 17.79 | 0.6581 | 75.47 |
| `pi_prime_l05` | 23/36 (63.9%) | `notools_repl` | 8/12 | 4.67 | 44 (0) | 0 | 0 | 2045.2 | 20.02 | 0.6302 | 67.27 |

## 2. Structured Tools & General Regression Battery (`n = 326` per arm)

| Suite (`n`) | `hermes_l05` Pass (Mean Tok / Med Wall / LenCap) | `pi_noloop` Pass (Mean Tok / Med Wall / LenCap) | `pi_prime_l05` Pass (Mean Tok / Med Wall / LenCap) |
|---|---|---|---|
| `macaq_tools` (`46`) | 44/46 (95.7%) — 105.9 / 1.51s / 0 | 46/46 (100.0%) — 110.9 / 1.32s / 0 | 46/46 (100.0%) — 92.9 / 1.37s / 0 |
| `macaq_extract` (`40`) | 39/40 (97.5%) — 420.1 / 4.01s / 0 | 39/40 (97.5%) — 418.8 / 3.56s / 0 | 39/40 (97.5%) — 308.2 / 2.99s / 0 |
| `ifbench` (`60`) | 41/60 (68.3%) — 3149.1 / 41.09s / 6 | 33/60 (55.0%) — 3255.7 / 29.61s / 12 | 42/60 (70.0%) — 1513.1 / 18.27s / 1 |
| `aime26` (`30`) | 25/30 (83.3%) — 6205.1 / 72.84s / 4 | 25/30 (83.3%) — 6507.1 / 55.99s / 4 | 28/30 (93.3%) — 3002.4 / 29.13s / 1 |
| `hmmt_feb26` (`30`) | 18/30 (60.0%) — 9005.5 / 112.43s / 10 | 16/30 (53.3%) — 9155.1 / 105.10s / 11 | 22/30 (73.3%) — 4409.3 / 44.24s / 2 |
| `supergpqa` (`60`) | 30/60 (50.0%) — 3946.6 / 59.19s / 12 | 33/60 (55.0%) — 4007.6 / 48.63s / 11 | 34/60 (56.7%) — 960.5 / 11.86s / 0 |
| `humanevalplus` (`60`) | 58/60 (96.7%) — 1108.2 / 11.58s / 1 | 59/60 (98.3%) — 1145.6 / 9.42s / 0 | 57/60 (95.0%) — 466.3 / 5.28s / 0 |

## 3. Paired Phase 2D Comparison (`../mo_pi_prime_cortheon__*.jsonl` vs `pi_prime_l05`)

`mo_pi_prime_cortheon` scored **151/206 (73.3%)** across 5 suites (`0` errors, `0` fallbacks, `0` malformed tools), including `lcb_hard` **15/40 (37.5%)** (`111.64s` med wall, `6801.3` mean comp tokens). On the 4 overlapping single-pass suites:

| Suite | `n` | `pi_prime_l05` Pass | `mo_pi_prime_cortheon` Pass | Delta (pts) | 95% CI (pts) | McNemar `p` | Jointly Solved | Wall Ratio (Joint) | Tokens Ratio (Joint) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `aime26` | 30 | 28/30 (93.3%) | 28/30 (93.3%) | `0.0` | `[-13.3, 13.3]` | `1.0` | 26 | `1.587x` | `1.738x` |
| `hmmt_feb26` | 30 | 22/30 (73.3%) | 21/30 (70.0%) | `-3.3` | `[-20.0, 13.3]` | `1.0` | 18 | `2.267x` | `2.492x` |
| `ifbench` | 60 | 42/60 (70.0%) | 41/60 (68.3%) | `-1.7` | `[-11.7, 8.3]` | `1.0` | 37 | `1.072x` | `0.994x` |
| `macaq_tools` | 46 | 46/46 (100.0%) | 46/46 (100.0%) | `0.0` | `[0.0, 0.0]` | `1.0` | 46 | `1.008x` | `1.000x` |

## 4. Key Takeaways

1. **Disabling `LoopCD-Logits` (`pi_noloop`) hurts agentic reliability and instruction following despite higher raw `tok/s`:** Although `pi_noloop` decoded faster (`73.6–105.8 tok/s` mean), `agent_harnesses` dropped to `18/36 (50.0%)` (exhibiting `3` zero-code turns and `2` loop triggers in `notools_repl`) and `ifbench` dropped to `33/60 (55.0%)` with `12` length-cap hits.
2. **`pi_prime_l05` dominates token efficiency:** `hermes_l05` matched `pi_prime_l05` on overall multi-turn agent passes (`23/36 = 63.9%`) and slightly edged `humanevalplus` (`58/60` vs `57/60`), but consumed `1.5–4.1×` more completion tokens across coding/math/GPQA and missed 2 `macaq_tools` calls (`44/46` vs `46/46`).
3. **Diminishing returns for Gated Cortheon once single-pass math is saturated:** On `pi_prime_l05` (already at `28/30` `aime26` and `22/30` `hmmt_feb26`), adding Gated Cortheon yielded `+0.0` / `-3.3 pp` (`mcnemar p = 1.0`) while spending `1.59–2.27×` more wall time.
