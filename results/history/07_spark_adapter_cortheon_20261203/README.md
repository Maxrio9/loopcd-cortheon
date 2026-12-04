# DGX Spark ModelOpt NVFP4 Adapter + Gated Cortheon Matrix (`Phase 2D`, Dec 2026)

This directory archives all raw item-level receipts and paired non-Cortheon baselines for the 3-arm **Gated Cortheon + `LoopCD-Logits 0.5`** evaluation on **NVIDIA DGX Spark (`GB10`, `sm_121`, CUDA `13.2`)** using **Inkling-2-Mini ModelOpt NVFP4** weights and adapter merges.

## 1. Experimental Setup & File Layout

- **Hardware:** Single NVIDIA DGX Spark (`GB10`, `sm_121`).
- **Engine & Weights:** TensorFold ModelOpt NVFP4 serving `Inkling-2-Mini` (`base`, `prime-v11` merge, `pi-plus-prime` merge) + `DFlash2 FP8` drafter (`--context 32768 --parallel 8 --kv-cache fp8 --loopcd-logits 0.5`).
- **Cortheon Configuration:** Gated Cortheon (`ForgeConfig`: `hardware_profile="single_gpu"`, `strict_gates=True`, `enable_memory=False`, `request_timeout_s=900.0`) with Stage-3 measured `C=1..16` scaling curves (`agg_tok_s`):
  - `modelopt_base_l05`: `C1=58.24, C2=69.83, C4=99.01, C8=115.25, C16=150.27`
  - `modelopt_prime_l05`: `C1=52.32, C2=57.77, C4=82.58, C8=124.55, C16=150.98`
  - `modelopt_pi_prime_l05`: `C1=53.10, C2=68.62, C4=83.96, C8=113.59, C16=152.94` *(note: `mo_pi_prime_cortheon` ran with the base probe curve `56.87 / 73.56 / 91.37 / 124.49 / 148.60`)*
- **Files in this directory (`0` errors, `0` duplicates, `0` corrupt rows across all `79` JSONL files / `3,514` rows):**
  - Top level (`mo_*_cortheon__<suite>.jsonl`, `618` total rows across 3 Phase 2D Gated Cortheon arms × 5 suites):
    - `mo_base_cortheon__{lcb_hard,aime26,hmmt_feb26,ifbench,macaq_tools}.jsonl` (`206` rows)
    - `mo_prime_cortheon__{lcb_hard,aime26,hmmt_feb26,ifbench,macaq_tools}.jsonl` (`206` rows)
    - `mo_pi_prime_cortheon__{lcb_hard,aime26,hmmt_feb26,ifbench,macaq_tools}.jsonl` (`206` rows)
  - `spark1_adapters/` (`{base_noloop,base_l05,pi_l05,prime_noloop,prime_l05}__<suite>.jsonl`, `40` files, `1,810` total rows across 5 single-pass arms × 8 suites; provides the paired `base_l05` and `prime_l05` baselines plus `LoopCD=0.5` vs `0.0` ablations).
  - `spark2_adapters/` (`{hermes_l05,pi_noloop,pi_prime_l05}__<suite>.jsonl`, `24` files, `1,086` total rows across 3 single-pass arms × 8 suites; see [`spark2_adapters/NOTES.md`](spark2_adapters/NOTES.md); provides the paired `pi_prime_l05` baseline).

*(Paired statistics below match `scripts/analyze_loopcd_cortheon.py`: exact two-sided McNemar test, 4,000-sample paired bootstrap 95% CI, and geometric-mean wall/token/call ratios on jointly solved items.)*

---

## 2. Five-Suite Phase 2D Results (`n = 206` per Arm)

| Arm | `lcb_hard` (`n=40`) | `aime26` (`n=30`) | `hmmt_feb26` (`n=30`) | `ifbench` (`n=60`) | `macaq_tools` (`n=46`) | Total (`n=206`) |
|---|---:|---:|---:|---:|---:|---:|
| **`mo_base_cortheon`** | `14/40` (`35.0%`) · `426.1s` · `19,122 tok` | `26/30` (`86.7%`) · `89.1s` · `6,850 tok` | `20/30` (`66.7%`) · `98.5s` · `10,962 tok` | `40/60` (`66.7%`) · `48.9s` · `3,309 tok` | `44/46` (`95.7%`) · `1.64s` · `123 tok` | **`144/206` (`69.9%`)** |
| **`mo_prime_cortheon`** | `13/40` (`32.5%`) · `223.2s` · `11,727 tok` | **`30/30` (`100.0%`)** · `40.7s` · `8,767 tok` | **`22/30` (`73.3%`)** · `115.6s` · `12,526 tok` | `39/60` (`65.0%`) · `23.8s` · `2,023 tok` | **`46/46` (`100.0%`)** · `1.44s` · `97 tok` | **`150/206` (`72.8%`)** |
| **`mo_pi_prime_cortheon`** | **`15/40` (`37.5%`)** · `111.6s` · `6,801 tok` | `28/30` (`93.3%`) · `34.9s` · `5,859 tok` | `21/30` (`70.0%`) · `126.7s` · `12,266 tok` | **`41/60` (`68.3%`)** · `19.0s` · `1,431 tok` | **`46/46` (`100.0%`)** · `1.38s` · `93 tok` | **`151/206` (`73.3%`)** |

Cells show `pass (pct%) · median wall_s · mean completion_tokens`. Across all `618` runs, `fallback_used = false` (`0` fallbacks) and `malformed_calls = 0`.

---

## 3. Effect of Adding Gated Cortheon Over Matched `LoopCD=0.5` Baselines (`spark1_adapters/` + `spark2_adapters/`, `n = 166`)

| Comparison | `aime26` (`n=30`) | `hmmt_feb26` (`n=30`) | `ifbench` (`n=60`) | `macaq_tools` (`n=46`) | Pooled 4-Suite (`n=166`) |
|---|---|---|---|---|---|
| **`mo_base_cortheon` vs `base_l05`** | `23 -> 26` (**`+10.0 pp`**, `+5/−2`, `p=0.4531`, `1.157×` wall, `1.299×` tok) | `18 -> 20` (**`+6.7 pp`**, `+5/−3`, `p=0.7266`, `1.098×` wall, `1.226×` tok) | `39 -> 40` (`+1.7 pp`, `+3/−2`, `p=1.0`, `1.048×` wall, `0.986×` tok) | `44 -> 44` (`0.0 pp`, `0.969×` wall, `1.000×` tok) | `124 -> 130` (**`+3.6 pp`**, CI `[-1.8, +9.0]`, `+13/−7`, `p=0.2632`, `1.042×` wall, `1.071×` tok) |
| **`mo_prime_cortheon` vs `prime_l05`** | `27 -> 30` (**`+10.0 pp`**, CI `[0.0, 23.3]`, `+3/−0`, `p=0.2500`, `1.759×` wall, `2.001×` tok) | `19 -> 22` (**`+10.0 pp`**, CI `[-3.3, 23.3]`, `+4/−1`, `p=0.3750`, `2.035×` wall, `2.290×` tok) | `38 -> 39` (`+1.7 pp`, `+5/−4`, `p=1.0`, `1.082×` wall, `1.065×` tok) | `46 -> 46` (`0.0 pp`, `0.969×` wall, `1.000×` tok) | `130 -> 137` (**`+4.2 pp`**, CI `[-0.6, +9.0]`, `+12/−5`, `p=0.1435`, `1.264×` wall, `1.331×` tok) |
| **`mo_pi_prime_cortheon` vs `pi_prime_l05`** | `28 -> 28` (`0.0 pp`, `+2/−2`, `p=1.0`, `1.587×` wall, `1.738×` tok) | `22 -> 21` (`-3.3 pp`, `+3/−4`, `p=1.0`, `2.267×` wall, `2.492×` tok) | `42 -> 41` (`-1.7 pp`, `+4/−5`, `p=1.0`, `1.072×` wall, `0.994×` tok) | `46 -> 46` (`0.0 pp`, `1.008×` wall, `1.000×` tok) | `138 -> 136` (`-1.2 pp`, CI `[-6.6, +4.2]`, `+9/−11`, `p=0.8238`, `1.263×` wall, `1.272×` tok) |

**Takeaway:** Gated Cortheon adds **`+6.7` to `+10.0 pp`** on Olympiad math both on the unadapted NVFP4 base (`base_l05`) and on `prime-v11` (`prime_l05`), pushing `prime-v11` to **`30/30 (100.0%)` on `aime26`** and lifting `hmmt_feb26` to `22/30` (`73.3%`). Once `pi-plus-prime` has already reached `28/30` / `22/30` in single-pass `LoopCD=0.5`, adding Cortheon gives diminishing math returns (`0.0` / `-3.3 pp`) while spending `1.59–2.27×` more joint wall time. Across all three arms, `ifbench` and `macaq_tools` remain unaffected by gating regressions (`±1.7 pp` and `0.0 pp`).

---

## 4. Adapter + Cortheon vs Base + Cortheon (`n = 206`)

| Comparison | `lcb_hard` (`n=40`) | `aime26` (`n=30`) | `hmmt_feb26` (`n=30`) | `ifbench` (`n=60`) | `macaq_tools` (`n=46`) | Pooled 5-Suite (`n=206`) |
|---|---|---|---|---|---|---|
| **`mo_prime_cortheon` vs `mo_base_cortheon`** | `14 -> 13` (`-2.5 pp`, `p=1.0`, **`0.215×` wall**, **`0.235×` tok**) | `26 -> 30` (**`+13.3 pp`**, CI `[3.3, 26.7]`, `p=0.1250`, **`0.870×` wall**, `0.965×` tok) | `20 -> 22` (`+6.7 pp`, `p=0.6875`, `1.215×` wall, `1.292×` tok) | `40 -> 39` (`-1.7 pp`, `p=1.0`, **`0.498×` wall**, **`0.513×` tok**) | `44 -> 46` (`+4.3 pp`, `p=0.5`, `0.829×` wall, `0.847×` tok) | `144 -> 150` (`+2.9 pp`, `+15/−9`, `p=0.3075`, **`0.693×` wall**, **`0.728×` tok**) |
| **`mo_pi_prime_cortheon` vs `mo_base_cortheon`** | `14 -> 15` (`+2.5 pp`, `p=1.0`, **`0.219×` wall**, **`0.229×` tok**) | `26 -> 28` (`+6.7 pp`, `p=0.5`, **`0.626×` wall**, `0.670×` tok) | `20 -> 21` (`+3.3 pp`, `p=1.0`, `1.031×` wall, `1.082×` tok) | `40 -> 41` (`+1.7 pp`, `p=1.0`, **`0.417×` wall**, **`0.409×` tok**) | `44 -> 46` (`+4.3 pp`, `p=0.5`, `0.825×` wall, `0.816×` tok) | `144 -> 151` (`+3.4 pp`, `+21/−14`, `p=0.3105`, **`0.609×` wall**, **`0.618×` tok**) |

Even with more frequent `reason` escalation on math (`27/30` vs `12/30` on `aime26`), **`mo_prime_cortheon` solved all `30/30` `aime26` problems in `0.870×` the joint wall time of `mo_base_cortheon`**, and across all 5 suites both adapter+Cortheon stacks finished **~`1.4–1.6×` faster overall** (`0.693×` / `0.609×` pooled joint wall time, driven by **`0.215–0.219×` wall / `0.229–0.235×` tokens** on `lcb_hard` and **`0.417–0.498×` wall** on `ifbench`).

---

## 5. Routing & Gating Observations

1. **Base-model self-router under-escalated competition math:**
   - When the router escalated math prompts to `ReasonForge`, `mo_base_cortheon` performed nearly as strongly as `mo_prime_cortheon`: **`12/12 (100.0%)`** on `aime26` and **`13/16 (81.2%)`** on `hmmt_feb26` (**`25/28 = 89.3%`** combined).
   - However, on the unadapted base model the router kept **`32/60` math prompts (`18/30` `aime26`, `14/30` `hmmt_feb26`) in `direct_default`**, where accuracy dropped to `14/18 (77.8%)` on `aime26` and `7/14 (50.0%)` on `hmmt_feb26` (`21/32 = 65.6%`). By contrast, `mo_prime_cortheon` escalated `54/60` (`27/30` + `27/30`), hitting `27/27 (100.0%)` on escalated `aime26` and `22/27 (81.5%)` on escalated `hmmt_feb26` (`49/54 = 90.7%`). On `mo_pi_prime_cortheon`, `reason` hit `19/20` on `aime26` and `20/28` on `hmmt_feb26` (`10/12` in `direct_default`).
   - This identifies self-router math classification sensitivity (rather than `ReasonForge` capacity) as the primary bottleneck on the base ModelOpt model.
2. **Single-GPU `lcb_hard` hardware gating behaved deterministically:**
   - `hardware_policy_direct_code` kept `39/40` (`mo_base_cortheon`; 1 `direct_default`) and `40/40` (`mo_prime_cortheon`, `mo_pi_prime_cortheon`) `lcb_hard` prompts in `direct` mode because single-GB10 `C=2` scaling (`speedup_c2 = 1.10–1.29×`) stays below `code_speedup_threshold=1.50`. Thus the `~4.6×` speedup on jointly solved `lcb_hard` items reflects conciseness from `prime-v11` / `pi-plus-prime` rather than multi-stream `CodeForge`.
3. **Deterministic format & tool guards:**
   - Across all three arms, `strict_constraint_guard` triggered identically on `18/60` `ifbench` prompts (`meta_override_guard` `1/60`, `direct_default` `40–41/60`; only `1/60` escalated on `mo_prime_cortheon` and passed), and `macaq_tools` routed `46/46` via `tools_direct` with `0` malformed tool calls.

---

## 6. Single-Pass `spark1_adapters/` Summary (`n = 362` per Arm)

Full 8-suite single-pass matrix completing the 8-arm DGX Spark adapter / `LoopCD` dataset alongside [`spark2_adapters/NOTES.md`](spark2_adapters/NOTES.md):

| Arm | `agent_harnesses` (`36`) | `macaq_tools` (`46`) | `macaq_extract` (`40`) | `ifbench` (`60`) | `aime26` (`30`) | `hmmt_feb26` (`30`) | `supergpqa` (`60`) | `humanevalplus` (`60`) | Total (`362`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base_noloop`** | `14/36` (`38.9%`) | `44/46` (`95.7%`) | `39/40` (`97.5%`) | `37/60` (`61.7%`) | `24/30` (`80.0%`) | `19/30` (`63.3%`) | `26/60` (`43.3%`) | `57/60` (`95.0%`) | `260/362` (`71.8%`) |
| **`base_l05`** | `20/36` (`55.6%`) | `44/46` (`95.7%`) | `39/40` (`97.5%`) | `39/60` (`65.0%`) | `23/30` (`76.7%`) | `18/30` (`60.0%`) | `28/60` (`46.7%`) | `56/60` (`93.3%`) | `267/362` (`73.8%`) |
| **`pi_l05`** | `24/36` (`66.7%`) | `45/46` (`97.8%`) | `39/40` (`97.5%`) | `41/60` (`68.3%`) | `26/30` (`86.7%`) | `19/30` (`63.3%`) | `31/60` (`51.7%`) | `58/60` (`96.7%`) | `283/362` (`78.2%`) |
| **`prime_noloop`** | `24/36` (`66.7%`) | **`46/46` (`100.0%`)** | `39/40` (`97.5%`) | `37/60` (`61.7%`) | `27/30` (`90.0%`) | `19/30` (`63.3%`) | **`39/60` (`65.0%`)** | **`59/60` (`98.3%`)** | **`290/362` (`80.1%`)** |
| **`prime_l05`** | **`25/36` (`69.4%`)** | **`46/46` (`100.0%`)** | `39/40` (`97.5%`) | `38/60` (`63.3%`) | `27/30` (`90.0%`) | `19/30` (`63.3%`) | `30/60` (`50.0%`) | `57/60` (`95.0%`) | `281/362` (`77.6%`) |

- **`LoopCD=0.5` fixes multi-turn agent failures on base and Pi:** `base_l05` vs `base_noloop` lifted `agent_harnesses` from `14/36 -> 20/36` (`+16.7 pp`, `zero_code_turns 9 -> 3`, `0.886×` tokens), and `pi_l05` vs `spark2_adapters/pi_noloop` lifted `agent_harnesses` from `18/36 -> 24/36` (`+16.7 pp`, `p=0.0312`, `0.820×` tokens) and pooled 8-suite accuracy from `269/362 -> 283/362` (`+3.9 pp`, `p=0.0336`).
- **`prime-v11` cuts tokens and wall time ~`2×`:** Across all 362 items, `prime_l05` vs `base_l05` improved accuracy `267/362 -> 281/362` (`+3.9 pp`, `p=0.0541`) in **`0.575×` joint wall time** (`0.593×` tokens), including `0.443×` wall / `0.480×` tokens on `agent_harnesses` (`25/36` vs `20/36`). On `prime-v11`, `LoopCD=0.5` stayed neutral overall (`281/362` vs `290/362` `-2.5 pp, p=0.1755`; `prime_noloop` scored higher on `supergpqa` `39/60` vs `30/60`, while `prime_l05` saved tokens `0.837×` on agents and `0.940×` overall).
