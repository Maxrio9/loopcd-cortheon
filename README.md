# LoopCD-Cortheon (`cortheon-v2.6.0` Port Branch)

> **Branch note:** This branch (`cortheon-v2.6.0`) ports our hardware-gated Cortheon layer (`hardware.py`, `stray_rescue.py`, `router.py`, `code_hc2` TIR escalation) onto upstream [`ashhart/Cortheon v2.6.0`](https://github.com/ashhart/Cortheon) (`CodeForge v9`, `ReasonForge v5`, `Cortheon Evolve v2`, `llama.cpp` `reasoning_budget_tokens`, loopback proxy bypass, `mode="fast"` `verified=False`). Phase D4 head-to-head receipts against `v2.4.0` (`main`) are now recorded below (`79/130` vs `86/130`: exact item-for-item tie on math `28/30 AIME`, `22/30 HMMT` at `0.912x` wall; `main` remains recommended default for single-GPU Python/math).

Validated local-reasoning and agentic execution stack combining **adaptive `LoopCD-Logits`**, **Patch 0050 (`TF_INKLING2_STRAY_CALLS`)** stray tool-call rescue inside TensorFold, and **hardware-gated Cortheon (`flash_forge`)** for `thinkingmachines/Inkling-2-Mini` (EXL3 4.0bpw & ModelOpt NVFP4).

Builds on [ashhart/Cortheon](https://github.com/ashhart/Cortheon) (MIT) and [TensorFold](https://github.com/ashhart/TensorFold) with verified telemetry, paired statistical tests, and curated negative ablations.

---

## Headline Results (`Inkling-2-Mini`, RTX PRO 4500 EXL3 4.0bpw)

### 1. Multi-Turn Agent Harnesses (Desktop D1, `36` tasks across 3 harnesses)
Turning on `LoopCD-Logits = 0.5` eliminates degenerate loops (`3 -> 0`), improves overall pass rate **`+11.1 pp`** (`16/36 -> 20/36`), and cuts jointly solved wall time (`0.829x`), completion tokens (`0.711x`), and tool calls (`0.846x`):

| Arm | Overall (`n=36`) | `pi_schema` (`n=12`) | `hermes_schema` (`n=12`) | `notools_repl` (`n=12`) | Med Wall | Med Tokens | Loop Triggers |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exl3_noloop` (`0.0`) | `16/36 (44.4%)` | `6/12` | `4/12` | `6/12` | `36.64s` | `7487` | `3` |
| **`exl3_l05` (`0.5`)** | **`20/36 (55.6%)`** | **`7/12`** | **`6/12`** | **`7/12`** | **`31.02s`** | **`5238`** | **`0`** |

### 2. Full 8-Suite Paired Evaluation (`n=336` items, Desktop D2)
Pairing **Gated Cortheon** with **`LoopCD-Logits = 0.5`** improves overall accuracy by **`+14.0 pp` (`95% CI [+9.8, +18.5]`, `McNemar p < 0.0001`, `+55/−8` flips)** over plain decoding:

| Stack | `lcb_hard` | `aime26` | `hmmt_feb26` | `supergpqa` | `ifbench` | `macaq_extract` | `macaq_tools` | `open_ended` | Aggregate (`n=336`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plain_base` | `12/60` (`78.6s`) | `23/30` (`35.6s`) | `17/30` (`42.5s`) | `28/60` (`26.2s`) | `35/60` (`11.3s`) | `39/40` (`1.4s`) | `44/46` (`0.6s`) | `0/10` (`46.1s`) | `198/336 (58.9%)` |
| `plain_loopcd` | `10/60` (`110.1s`) | `23/30` (`43.6s`) | `15/30` (`58.3s`) | `29/60` (`27.4s`) | `43/60` (`17.6s`) | `39/40` (`1.6s`) | `44/46` (`0.7s`) | `3/10` (`53.9s`) | `206/336 (61.3%)` |
| `cortheon_gated_base` | `21/60` (`129.3s`) | `26/30` (`26.3s`) | `22/30` (`39.3s`) | `34/60` (`29.3s`) | `40/60` (`18.0s`) | `39/40` (`1.4s`) | `45/46` (`0.6s`) | `8/10` (`49.5s`) | `235/336 (69.9%)` |
| **`cortheon_gated_loopcd`** | **`27/60`** (`158.4s`) | **`28/30`** (`30.9s`) | **`22/30`** (`32.4s`) | **`38/60`** (`28.8s`) | `38/60` (`19.8s`) | `38/40` (`1.9s`) | **`45/46`** (`0.7s`) | **`9/10`** (`50.1s`) | **`245/336 (72.9%)`** |

### 3. `open_ended` `16384`-Token Control, D3 Hill-Climb (`4` Arms), & D4 `Cortheon v2.6.0` Head-to-Head
- At `max_tokens=16384`, `plain_base_16k` scored **`4/10` (`80.2s`)** and `plain_loopcd_16k` scored **`7/10` (`81.7s`)** vs **`cortheon_gated_loopcd` `9/10` (`50.1s`)** (`0.687x` wall time, `0.824x` tokens vs `plain_loopcd_16k`).
- **Desktop D3 Hill-Climb (all 4 arms `DONE`, `n=130` vs `cortheon_gated_loopcd` `86/130`):**
  - `hc_tight_fast` (`num_streams=3, code_hc2=True, reason_deep_escalate_budget=10000`): **`85/130 (65.4%)`** (`lcb_hard 28/60`, `aime26 26/30`, `hmmt_feb26 22/30`, `open_ended 9/10`) in **`0.876x` wall time** (`0.905x` tokens, `p=1.0000`).
  - `hc_fast_first_gate`: `82/130 (63.1%)` with a new D3 high **`29/60 (48.3%)` on `lcb_hard`** (`0.876x` wall time, `p=0.3438`).
  - `hc_v4_c4_parallel` (`code_hc2=False`): `79/130 (60.8%, p=0.0923)` — drops `lcb_hard` to `23/60`.
  - `hc_loopcd_035` (`LoopCD=0.35`): `78/130 (60.0%, p=0.0768)` — confirms `LoopCD=0.5` beats `0.35` (`25/60 lcb_hard`, `7/10 open_ended`).
- **Desktop D4 `Cortheon v2.6.0` Head-to-Head (`v26_gated_loopcd` vs `v2.4.0` `86/130`):** **`79/130 (60.8%)`** (`p=0.0923`, `0.912x` wall time) — exact item-for-item tie on math (`aime26 28/30`, `hmmt_feb26 22/30`, `+0/−0`), `8/10` on `open_ended`, and `21/60` on `lcb_hard` (where single-GPU hardware gating routes `59/60` items to `mode=direct`, leaving `CodeForge v9` idle on single-GPU Python).
- See [`docs/REPORT.md`](docs/REPORT.md) for all paired CIs and Stage-3 Patch 0050 gates (`6/6` token-SHA identical A/B rescues) and [`docs/FAILURES_AND_LESSONS.md`](docs/FAILURES_AND_LESSONS.md) for curated negative ablations.

---

## Repository Structure

- [`flash_forge/`](flash_forge) & [`cortheon/`](cortheon): Gated Cortheon orchestration engine (`hardware.py` scaling-curve parallelism gating, `stray_rescue.py`, `router.py` fast-path direct/reason/code routing, sandboxed TIR verification). Branch `cortheon-v2.6.0` ports this layer onto upstream `ashhart/Cortheon v2.6.0`.
- [`patches/`](patches/README.md): Unified 5-commit `git format-patch` stack (`tensorfold-v5-sm-aware/` on TensorFold `f69e94bd4`) combining Wave A/B/C kernels, SM-aware EXL3 + Inkling2 optimization, opt-in decode MoE pruning, adaptive LoopCD-Logits, and Patch 0050 (`TF_INKLING2_STRAY_CALLS`).
- [`scripts/`](scripts): Parameterized evaluation runners (`desktop_suite.py`, `cortheon_spark_hillclimb.py`, `stage3_gates_and_probe.py`, `spark_runner.py`) and paired-stats aggregator (`scripts/analyze_loopcd_cortheon.py`).
- [`results/`](results): Raw validated JSONL/JSON receipts (`desktop_d1_agents/`, `desktop_d2_cortheon_4way/`, `desktop_d2_open_ended_16k/`, `desktop_d3_cortheon_hc/`, `desktop_d4_v26_ab/`, `spark_stage3_gates_probes/`, plus upstream Cortheon reference ledgers).
- [`tests/`](tests): Unit tests covering Gated Cortheon routing, stray-call rescue, CodeForge, ReasonForge, and statistical parity.

## Quick Verification

```bash
# Run unit tests (gated routing, stray rescue, CodeForge v7/v8/v9, ReasonForge, paired stats)
pytest -q tests/test_gated_cortheon.py tests/test_stray_rescue.py tests/test_reason_forge_v5.py tests/test_code_forge_v7.py tests/test_code_forge_v8.py tests/test_code_forge_v9.py tests/test_stats_and_ablation.py

# Regenerate docs/REPORT.md from raw JSONL/JSON receipts
python scripts/analyze_loopcd_cortheon.py
```

## License & Upstream Attribution

MIT License ([`LICENSE`](LICENSE)). Orchestration framework derived from [`ashhart/Cortheon`](https://github.com/ashhart/Cortheon); engine patches target [`TensorFold`](https://github.com/ashhart/TensorFold).
