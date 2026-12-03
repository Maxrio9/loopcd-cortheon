# LoopCD-Logits + Patch 0050 + Gated Cortheon Benchmark Report

## 1. Spark Stage-3 Patch 0050 Stray-Call Gates & Scaling Probes

- `stray_gate_spark1.json` (`inkling-2-mini-modelopt-nvfp4`): probes=`18`, stray_hits=`9`, runnable_on=`17`, ab_token_sha_identical=`6/6`, rescued_only_when_on=`6/6`
- `stray_gate_spark2.json` (`inkling-2-mini-exl3-4.0bpw`): probes=`18`, stray_hits=`8`, runnable_on=`16`, ab_token_sha_identical=`6/6`, rescued_only_when_on=`6/6`

**`probe_spark1.json` throughput & DFlash2 acceptance (`C=1..16`):**

| Arm | C=1 tok/s | C=4 tok/s | C=8 tok/s | C=16 tok/s | DFlash2 C=1 accept |
|---|---:|---:|---:|---:|---:|
| `modelopt_base_noloop` | 69.81 | 100.44 | 141.0 | 184.03 | 0.4688 |
| `modelopt_base_l05` | 58.24 | 99.01 | 115.25 | 150.27 | 0.4942 |

**`probe_spark2.json` throughput & DFlash2 acceptance (`C=1..16`):**

| Arm | C=1 tok/s | C=4 tok/s | C=8 tok/s | C=16 tok/s | DFlash2 C=1 accept |
|---|---:|---:|---:|---:|---:|
| `exl3_40_noloop` | 73.26 | 131.6 | 143.65 | 204.96 | 0.4174 |
| `exl3_40_l035` | 64.68 | 103.18 | 144.27 | 172.22 | 0.4746 |
| `exl3_40_l05` | 65.32 | 100.2 | 130.4 | 172.98 | 0.4605 |
| `modelopt_base_noloop` | 68.74 | 102.86 | 132.05 | 177.65 | 0.4786 |
| `modelopt_base_l05` | 56.87 | 91.37 | 124.49 | 148.6 | 0.4779 |

## 2. Desktop D1: EXL3 4.0bpw Agent Harnesses (`exl3_l05` vs `exl3_noloop`)

| Arm | Slice | Pass | Med wall | Med tok | Fail calls | Stray srv | Loop trig |
|---|---|---:|---:|---:|---:|---:|---:|
| `exl3_noloop` | overall | 16/36 (44.4%) | 36.64s | 7487 | 0 | 0 | 3 |
| `exl3_noloop` | `pi_schema` | 6/12 (50.0%) | 33.24s | 7110 | 0 | 0 | 0 |
| `exl3_noloop` | `hermes_schema` | 4/12 (33.3%) | 37.90s | 8290 | 0 | 0 | 1 |
| `exl3_noloop` | `notools_repl` | 6/12 (50.0%) | 35.82s | 7442 | 0 | 0 | 2 |
| `exl3_l05` | overall | 20/36 (55.6%) | 31.02s | 5238 | 0 | 0 | 0 |
| `exl3_l05` | `pi_schema` | 7/12 (58.3%) | 32.42s | 5657 | 0 | 0 | 0 |
| `exl3_l05` | `hermes_schema` | 6/12 (50.0%) | 42.41s | 7092 | 0 | 0 | 0 |
| `exl3_l05` | `notools_repl` | 7/12 (58.3%) | 18.10s | 3130 | 0 | 0 | 0 |

| Comparison | N | Base | Candidate | Delta (95% CI) | +/− | McNemar p | Wall ratio (both) | Tok ratio | Call ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exl3_l05` vs `exl3_noloop` (overall) | 36 | 16/36 (44.4%) | 20/36 (55.6%) | +11.1 pp [+2.8, +22.2] | 4/0 | 0.1250 | 0.829x (16) | 0.711x | 0.846x |
| `exl3_l05` vs `exl3_noloop` (`pi_schema`) | 12 | 6/12 (50.0%) | 7/12 (58.3%) | +8.3 pp [+0.0, +25.0] | 1/0 | 1.0000 | 0.801x (6) | 0.705x | 0.759x |
| `exl3_l05` vs `exl3_noloop` (`hermes_schema`) | 12 | 4/12 (33.3%) | 6/12 (50.0%) | +16.7 pp [+0.0, +41.7] | 2/0 | 0.5000 | 0.962x (4) | 0.857x | 0.882x |
| `exl3_l05` vs `exl3_noloop` (`notools_repl`) | 12 | 6/12 (50.0%) | 7/12 (58.3%) | +8.3 pp [+0.0, +25.0] | 1/0 | 1.0000 | 0.778x (6) | 0.632x | 0.918x |

## 3. Desktop D2: 4-Way Cortheon + LoopCD Matrix & `open_ended` 16k Control

| Arm | `lcb_hard` | `aime26` | `hmmt_feb26` | `supergpqa` | `ifbench` | `macaq_extract` | `macaq_tools` | `open_ended` | Aggregate (n=336) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plain_base` | 12/60 (78.6s) | 23/30 (35.6s) | 17/30 (42.5s) | 28/60 (26.2s) | 35/60 (11.3s) | 39/40 (1.4s) | 44/46 (0.6s) | 0/10 (46.1s) | 198/336 (58.9%) |
| `plain_loopcd` | 10/60 (110.1s) | 23/30 (43.6s) | 15/30 (58.3s) | 29/60 (27.4s) | 43/60 (17.6s) | 39/40 (1.6s) | 44/46 (0.7s) | 3/10 (53.9s) | 206/336 (61.3%) |
| `cortheon_gated_base` | 21/60 (129.3s) | 26/30 (26.3s) | 22/30 (39.3s) | 34/60 (29.3s) | 40/60 (18.0s) | 39/40 (1.4s) | 45/46 (0.6s) | 8/10 (49.5s) | 235/336 (69.9%) |
| `cortheon_gated_loopcd` | 27/60 (158.4s) | 28/30 (30.9s) | 22/30 (32.4s) | 38/60 (28.8s) | 38/60 (19.8s) | 38/40 (1.9s) | 45/46 (0.7s) | 9/10 (50.1s) | 245/336 (72.9%) |

| Comparison | N | Base | Candidate | Delta (95% CI) | +/− | McNemar p | Wall ratio (both) | Tok ratio | Call ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plain_loopcd` vs `plain_base` (all 8 suites) | 336 | 198/336 (58.9%) | 206/336 (61.3%) | +2.4 pp [-1.2, +6.2] | 24/16 | 0.2682 | 1.129x (182) | 0.956x | 1.000x |
| `cortheon_gated_base` vs `plain_base` (all 8 suites) | 336 | 198/336 (58.9%) | 235/336 (69.9%) | +11.0 pp [+6.5, +15.5] | 54/17 | 0.0000 | 1.141x (181) | 1.081x | 1.547x |
| `cortheon_gated_loopcd` vs `plain_base` (all 8 suites) | 336 | 198/336 (58.9%) | 245/336 (72.9%) | +14.0 pp [+9.8, +18.5] | 55/8 | 0.0000 | 1.278x (190) | 1.018x | 1.498x |
| `cortheon_gated_loopcd` vs `cortheon_gated_base` (all 8 suites) | 336 | 235/336 (69.9%) | 245/336 (72.9%) | +3.0 pp [-0.9, +6.8] | 27/17 | 0.1742 | 1.101x (218) | 0.931x | 1.011x |
|   `cortheon_gated_loopcd` vs `plain_base` (`lcb_hard`) | 60 | 12/60 (20.0%) | 27/60 (45.0%) | +25.0 pp [+15.0, +36.7] | 15/0 | 0.0001 | 1.884x (12) | 1.358x | 2.000x |
|   `cortheon_gated_loopcd` vs `plain_base` (`aime26`) | 30 | 23/30 (76.7%) | 28/30 (93.3%) | +16.7 pp [+0.0, +33.3] | 6/1 | 0.1250 | 1.349x (22) | 1.106x | 4.163x |
|   `cortheon_gated_loopcd` vs `plain_base` (`hmmt_feb26`) | 30 | 17/30 (56.7%) | 22/30 (73.3%) | +16.7 pp [+0.0, +33.3] | 6/1 | 0.1250 | 0.834x (16) | 0.679x | 3.748x |
|   `cortheon_gated_loopcd` vs `plain_base` (`supergpqa`) | 60 | 28/60 (46.7%) | 38/60 (63.3%) | +16.7 pp [+6.7, +28.3] | 11/1 | 0.0063 | 1.300x (27) | 1.017x | 1.000x |
|   `cortheon_gated_loopcd` vs `plain_base` (`ifbench`) | 60 | 35/60 (58.3%) | 38/60 (63.3%) | +5.0 pp [-5.0, +16.7] | 7/4 | 0.5488 | 1.618x (31) | 1.182x | 1.672x |
|   `cortheon_gated_loopcd` vs `plain_base` (`open_ended`) | 10 | 0/10 (0.0%) | 9/10 (90.0%) | +90.0 pp [+70.0, +100.0] | 9/0 | 0.0039 | — (0) | — | — |

### 3b. `open_ended` 16384-Token Plain Control

| Arm | Pass | Med wall | Med comp tok | Mode breakdown |
|---|---:|---:|---:|---|
| `plain_base` (8k) | 0/10 (0.0%) | 46.1s | 8192 | `{'plain': 10}` |
| `plain_loopcd` (8k) | 3/10 (30.0%) | 53.9s | 7821 | `{'plain': 10}` |
| `plain_base_16k` (16k) | 4/10 (40.0%) | 80.2s | 16384 | `{'plain_16k': 10}` |
| `plain_loopcd_16k` (16k) | 7/10 (70.0%) | 81.7s | 9566 | `{'plain_16k': 10}` |
| `cortheon_gated_base` | 8/10 (80.0%) | 49.5s | 7841 | `{'direct': 7, 'reason': 2, 'think': 1}` |
| `cortheon_gated_loopcd` | 9/10 (90.0%) | 50.1s | 7939 | `{'direct': 4, 'think': 6}` |

| Comparison | N | Base | Candidate | Delta (95% CI) | +/− | McNemar p | Wall ratio (both) | Tok ratio | Call ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cortheon_gated_loopcd` vs `plain_base_16k` (`open_ended`) | 10 | 4/10 (40.0%) | 9/10 (90.0%) | +50.0 pp [+10.0, +90.0] | 6/1 | 0.1250 | 0.797x (3) | 0.716x | 4.610x |
| `cortheon_gated_loopcd` vs `plain_loopcd_16k` (`open_ended`) | 10 | 7/10 (70.0%) | 9/10 (90.0%) | +20.0 pp [+0.0, +50.0] | 2/0 | 0.5000 | 0.687x (7) | 0.824x | 4.894x |

## 4. Desktop D3: Cortheon Config Hill-Climb

| Arm | Suite | Pass | Status | Med wall | Med tok |
|---|---|---:|---|---:|---:|
| `hc_fast_first_gate` | `lcb_hard` | 29/60 (48.3%) | DONE | 160.3s | 22716 |
| `hc_fast_first_gate` | `aime26` | 26/30 (86.7%) | DONE | 27.9s | 4500 |
| `hc_fast_first_gate` | `hmmt_feb26` | 18/30 (60.0%) | DONE | 36.0s | 6024 |
| `hc_fast_first_gate` | `open_ended` | 9/10 (90.0%) | DONE | 50.4s | 7750 |
| `hc_loopcd_035` | `lcb_hard` | 25/60 (41.7%) | DONE | 152.5s | 22706 |
| `hc_loopcd_035` | `aime26` | 28/30 (93.3%) | DONE | 23.8s | 4878 |
| `hc_loopcd_035` | `hmmt_feb26` | 18/30 (60.0%) | DONE | 32.2s | 5556 |
| `hc_loopcd_035` | `open_ended` | 7/10 (70.0%) | DONE | 57.7s | 8197 |
| `hc_tight_fast` | `lcb_hard` | 28/60 (46.7%) | DONE | 160.8s | 22668 |
| `hc_tight_fast` | `aime26` | 26/30 (86.7%) | DONE | 31.7s | 5925 |
| `hc_tight_fast` | `hmmt_feb26` | 22/30 (73.3%) | DONE | 35.2s | 6024 |
| `hc_tight_fast` | `open_ended` | 9/10 (90.0%) | DONE | 52.3s | 8152 |
| `hc_v4_c4_parallel` | `lcb_hard` | 23/60 (38.3%) | DONE | 161.8s | 22581 |
| `hc_v4_c4_parallel` | `aime26` | 28/30 (93.3%) | DONE | 29.1s | 4662 |
| `hc_v4_c4_parallel` | `hmmt_feb26` | 20/30 (66.7%) | DONE | 36.7s | 6195 |
| `hc_v4_c4_parallel` | `open_ended` | 8/10 (80.0%) | DONE | 48.5s | 7994 |

| Comparison | N | Base | Candidate | Delta (95% CI) | +/− | McNemar p | Wall ratio (both) | Tok ratio | Call ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hc_fast_first_gate` vs `cortheon_gated_loopcd` (common D3 items) | 130 | 86/130 (66.2%) | 82/130 (63.1%) | -3.1 pp [-7.7, +1.5] | 3/7 | 0.3438 | 0.876x (79) | 0.899x | 0.987x |
| `hc_loopcd_035` vs `cortheon_gated_loopcd` (common D3 items) | 130 | 86/130 (66.2%) | 78/130 (60.0%) | -6.2 pp [-12.3, +0.0] | 4/12 | 0.0768 | 0.839x (74) | 0.908x | 0.934x |
| `hc_tight_fast` vs `cortheon_gated_loopcd` (common D3 items) | 130 | 86/130 (66.2%) | 85/130 (65.4%) | -0.8 pp [-6.2, +4.6] | 6/7 | 1.0000 | 0.876x (79) | 0.905x | 0.924x |
| `hc_v4_c4_parallel` vs `cortheon_gated_loopcd` (common D3 items) | 130 | 86/130 (66.2%) | 79/130 (60.8%) | -5.4 pp [-10.8, +0.0] | 3/10 | 0.0923 | 0.922x (76) | 0.954x | 0.971x |

## 5. Desktop D4: Upstream `Cortheon v2.6.0` Head-to-Head

| Arm | Suite | Pass | Status | Med wall | Med tok |
|---|---|---:|---|---:|---:|
| `v26_gated_loopcd` | `lcb_hard` | 21/60 (35.0%) | DONE | 159.2s | 22918 |
| `v26_gated_loopcd` | `aime26` | 28/30 (93.3%) | DONE | 22.5s | 4096 |
| `v26_gated_loopcd` | `hmmt_feb26` | 22/30 (73.3%) | DONE | 31.8s | 6026 |
| `v26_gated_loopcd` | `open_ended` | 8/10 (80.0%) | DONE | 52.9s | 8068 |

| Comparison | N | Base | Candidate | Delta (95% CI) | +/− | McNemar p | Wall ratio (both) | Tok ratio | Call ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v26_gated_loopcd` vs `cortheon_gated_loopcd` (v2.6.0 vs v2.4.0) | 130 | 86/130 (66.2%) | 79/130 (60.8%) | -5.4 pp [-10.8, +0.0] | 3/10 | 0.0923 | 0.912x (76) | 0.955x | 0.987x |

