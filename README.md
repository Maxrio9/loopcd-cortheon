# LoopCD-Cortheon (`cortheon-v2.6.0` Port Branch)

> **Branch note:** This branch (`cortheon-v2.6.0`) ports our hardware-gated Cortheon layer (`hardware.py`, `stray_rescue.py`, `router.py`, `code_hc2` TIR escalation) onto upstream [`ashhart/Cortheon v2.6.0`](https://github.com/ashhart/Cortheon) (`CodeForge v9` polyglot compiler/sanitizer gate + Python static hygiene + smart brute-fuzz, `ReasonForge v5`, `Cortheon Evolve v2`, `llama.cpp` `reasoning_budget_tokens`, loopback proxy bypass, `mode="fast"` `verified=False`). Section 5 (Desktop Phase D4: `v2.6.0` head-to-head vs verified `v2.4.0` on `main`) is staged and will populate after D4 finishes.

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

### 3. `open_ended` `16384`-Token Plain Control & D3 Hill-Climb (`hc_tight_fast`)
- At `max_tokens=16384`, `plain_base_16k` scored **`4/10` (`80.2s`)** and `plain_loopcd_16k` scored **`7/10` (`81.7s`)** vs **`cortheon_gated_loopcd` `9/10` (`50.1s`)** (`0.687x` wall time, `0.824x` tokens vs `plain_loopcd_16k`).
- In D3 config hill-climbing, `hc_tight_fast` (`num_streams=3, code_hc2=True, reason_deep_escalate_budget=10000`) achieved **`28/60 (46.7%)`** on `lcb_hard` and `85/130 (65.4%)` overall across D3 suites in `0.876x` wall time (`0.905x` tokens) vs `cortheon_gated_loopcd`.
- See [`docs/REPORT.md`](docs/REPORT.md) for all paired CIs and Stage-3 Patch 0050 gates (`6/6` token-SHA identical A/B rescues) and [`docs/FAILURES_AND_LESSONS.md`](docs/FAILURES_AND_LESSONS.md) for negative ablations (including why `code_hc2=False` drops `lcb_hard` to `23/60`).

---

## Repository Structure

- [`flash_forge/`](flash_forge) & [`cortheon/`](cortheon): Gated Cortheon orchestration engine (`hardware.py` scaling-curve parallelism gating, `stray_rescue.py`, `router.py` fast-path direct/reason/code routing, sandboxed TIR verification). Branch `cortheon-v2.6.0` ports this layer onto upstream `ashhart/Cortheon v2.6.0`.
- [`patches/`](patches/README.md): Exported `git format-patch` stacks for TensorFold (`loopcd-logits/` 9-commit CUDA+server stack & `patch-0050-stray-calls/` `TF_INKLING2_STRAY_CALLS`).
- [`scripts/`](scripts): Parameterized evaluation runners (`desktop_suite.py`, `cortheon_spark_hillclimb.py`, `stage3_gates_and_probe.py`, `spark_runner.py`) and paired-stats aggregator (`scripts/analyze_loopcd_cortheon.py`).
- [`results/`](results): Raw validated JSONL/JSON receipts (`desktop_d1_agents/`, `desktop_d2_cortheon_4way/`, `desktop_d2_open_ended_16k/`, `desktop_d3_cortheon_hc/`, `spark_stage3_gates_probes/`, plus upstream Cortheon reference ledgers).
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
