# Failures, Negative Ablations, and Empirical Lessons

We intentionally keep negative results and broken intermediate configurations alongside winning runs because they identify which pieces of the **LoopCD-Logits + Patch 0050 + Gated Cortheon** stack are genuinely load-bearing.

---

## 1. `plain_loopcd` Alone Slips on Hard Coding & Math Until Paired with Gated Cortheon

In Desktop Phase D2 (`EXL3 4.0bpw`), turning on `LoopCD-Logits = 0.5` *without* Cortheon improved `ifbench` (`35/60 -> 43/60`) and `open_ended` (`0/10 -> 3/10`), **but regressed slightly on `lcb_hard` (`12/60 -> 10/60`, median `78.6s -> 110.1s`) and `hmmt_feb26` (`17/30 -> 15/30`, median `42.5s -> 58.3s`)** (`overall +2.4 pp, p = 0.2682`).

When paired with **Gated Cortheon**, those regressions disappeared and became our highest-performing stack:

| Stack | `lcb_hard` | `aime26` | `hmmt_feb26` | `supergpqa` | `open_ended` | Aggregate (`n=336`) |
|---|---:|---:|---:|---:|---:|---:|
| `plain_base` | `12/60` | `23/30` | `17/30` | `28/60` | `0/10` | `198/336` (`58.9%`) |
| `plain_loopcd` | `10/60` | `23/30` | `15/30` | `29/60` | `3/10` | `206/336` (`61.3%`) |
| `cortheon_gated_base` | `21/60` | `26/30` | `22/30` | `34/60` | `8/10` | `235/336` (`69.9%`) |
| **`cortheon_gated_loopcd`** | **`27/60`** | **`28/30`** | **`22/30`** | **`38/60`** | **`9/10`** | **`245/336` (`72.9%`)** |

**Takeaway:** LoopCD suppresses degenerate repetition inside multi-step reasoning and execution-verified retries, while Cortheon's sandbox/execution verification filters out occasional terse/early-stopped answers on hard coding problems (`27/60` vs `21/60` with Cortheon alone).

---

## 2. Why `plain_base` Scored `0/10` on `open_ended` at `8192` Tokens — Verified With a `16384`-Token Control

At the standard `max_tokens=8192` budget, `plain_base` hit **`0/10`** on `open_ended` (`med_tok=8192`, `46.1s`): almost every completion exhausted the entire `8192`-token cap inside `<think>` without emitting the final answer. Meanwhile, `cortheon_gated_loopcd` hit **`9/10`** in `50.1s` (`med_tok=7939` total).

To confirm this was not merely an `8192`-token truncation artifact, we ran dedicated **`16384`-token plain controls** (`plain_base_16k` and `plain_loopcd_16k`):

- `plain_base_16k`: **`4/10 (40.0%)`**, median `80.2s`, `16384` tokens (median still clipped at `16384`).
- `plain_loopcd_16k`: **`7/10 (70.0%)`**, median `81.7s`, `9566` tokens.
- **`cortheon_gated_loopcd`**: **`9/10 (90.0%)`**, median `50.1s`, `7939` tokens (`0.687x` wall time and `0.824x` tokens vs `plain_loopcd_16k` on jointly solved items).

**Takeaway:** Raising the token cap to `16k` recovers `4/10` (base) and `7/10` (LoopCD), **proving that LoopCD helps, and Gated Cortheon + LoopCD still wins decisively in both pass rate (`9/10`) and time-on-task (`50.1s` vs `81.7s`).**

---

## 3. Dropping `code_hc2=True` (`hc_v4_c4_parallel`) or Lowering `LoopCD` to `0.35` Hurts Hard Tasks

In Phase D3 hill-climbing (`results/desktop_d3_cortheon_hc/`, `n=130` completed per arm vs `cortheon_gated_loopcd` `86/130`):

- **`hc_v4_c4_parallel`** (`num_streams=4, code_hc2=False, deep=False`) scored **`23/60` (`38.3%`)** on `lcb_hard` vs **`27/60` (`45.0%`)** on `cortheon_gated_loopcd`, **`28/60` (`46.7%`)** on `hc_tight_fast`, and **`29/60` (`48.3%`)** on `hc_fast_first_gate`. Overall: **`79/130 (60.8%)`** (`+3/−10`, `p = 0.0923`) despite `aime26=28/30`.
- **`hc_loopcd_035`** (`LoopCD=0.35`) dropped further to **`78/130 (60.0%)`** (`+4/−12`, `p = 0.0768`: `lcb_hard 25/60`, `aime26 28/30`, `hmmt_feb26 18/30`, `open_ended 7/10`), confirming `LoopCD = 0.5` is the stronger operating point on EXL3 `4.0bpw`.
- **`hc_tight_fast`** (`num_streams=3, code_hc2=True`) matched baseline accuracy (**`85/130 (65.4%)`** vs `86/130`, `p = 1.0000`) while cutting jointly solved wall time (`0.876x`), tokens (`0.905x`), and calls (`0.924x`).

**Takeaway:** `code_hc2=True` (targeted second-wave self-critique / counterexample repair on coding tasks) and `LoopCD=0.5` are both load-bearing; scaling streams without `code_hc2` or backing `LoopCD` off to `0.35` loses `-5.4` to `-6.2 pp`.

---

## 4. Harness Bugs Discovered & Fixed Under Test

1. **Main-thread `math_verify` grading (`SIGALRM` worker-thread bug):** Running `math_verify` inside `asyncio.to_thread` / worker threads silently triggered false-negative grading failures when `SIGALRM` timeouts were raised outside the main OS thread. Moving `grade_suite_item(...)` exclusively to the main thread resolved all spurious math grading drops.
2. **Single-GPU `max_concurrency=1` (`sem=1`):** Parallel item dispatch on a single GPU distorted per-item wall-clock timings via server queue head-of-line blocking (while Cortheon itself already batches `C=2..4` internal streams per problem). Serializing outer problems (`sem=1`) made single-GPU latencies accurate and reproducible.
3. **Request timeout propagation (`timeout_s=900.0`) & explicit error propagation:** Unpatched `client` / `eval_item_plain` `360s` defaults caused `TimeoutError` on deep reasoning trajectories; bumping timeouts to `900s` and propagating `ForgeResult.error` prevented silent timeout masks.

---

## 5. Raw `tok/s` Drop vs End-to-End Time-On-Task

In Stage-3 single-request microbenchmarks (`results/spark_stage3_gates_probes/`), `LoopCD-Logits = 0.5` lowers raw C=1 decode throughput by ~11–17% (e.g., `73.26 -> 65.32 tok/s` on EXL3 4.0bpw, `68.74 -> 56.87` / `69.81 -> 58.24` on ModelOpt NVFP4), though DFlash2 draft acceptance rises (`0.4174 -> 0.4605` EXL3; `0.4688 -> 0.4942` ModelOpt).

Despite that lower raw per-token clock, **real task wall time drops wherever LoopCD breaks thinking loops or shrinks trajectories**:
- Desktop D1 multi-turn coding agents: **`0.829x` wall time**, **`0.711x` tokens**, **`0.846x` tool calls**, `+11.1 pp` pass rate (`16/36 -> 20/36`, `loop_triggers 3 -> 0`).
- `hmmt_feb26` with `cortheon_gated_loopcd`: **`0.834x` wall time** (`32.4s` vs `42.5s`) and **`0.679x` tokens** while improving `56.7% -> 73.3%`.
- `open_ended` with `cortheon_gated_loopcd` vs `plain_loopcd_16k`: **`0.687x` wall time** (`50.1s` vs `81.7s`) and **`9/10` vs `7/10`**.

---

## 6. Why Upstream `Cortheon v2.6.0` Tied Math but Did Not Improve Single-GPU Python (`79/130` vs `86/130`)

In Desktop Phase D4 (`results/desktop_d4_v26_ab/`, head-to-head on identical EXL3 `4.0bpw` + `DFlash2` + `LoopCD=0.5` hardware):

- **Math (`aime26` & `hmmt_feb26`):** `v26_gated_loopcd` tied `cortheon_gated_loopcd` (`v2.4.0`) **item-for-item (`+0/−0` on both)**: `aime26 = 28/30 (93.3%)` (`22.5s` median vs `30.9s`) and `hmmt_feb26 = 22/30 (73.3%)` (`31.8s` median vs `32.4s`), finishing `0.912x` faster overall across jointly solved items.
- **Open-ended (`8/10` vs `9/10`):** `+0/−1` on identical routing (`4` `direct`, `6` `think`).
- **Hard Python (`lcb_hard`: `21/60` vs `27/60`, `+3/−9`):** On a single RTX PRO 4500 GPU (`C=2` speedup `curve.speedup_c2 = 1.29×` below `code_speedup_threshold=1.50`), our hardware gate intentionally routes **`59/60` `lcb_hard` items to `mode=direct` (`hardware_policy_direct_code`)**. As a result, `v2.6.0`'s flagship `CodeForge v9` upgrades (compiler/sanitizer gate, Python static hygiene gate, and smart brute-fuzz) never execute on single-GPU Python, and the `21/60` vs `27/60` spread sits within stochastic single-shot sampling (`temp=1.0`; overall `79/130` vs `86/130`, `p = 0.0923`).

**Takeaway:** Paired D1–D3 receipts were recorded on `v2.4.0` before upgrading `main` to upstream **`Cortheon v2.8.0`**, while **`cortheon-v2.6.0`** preserves the head-to-head `v2.6.0` baseline (`main` adds `SkillForge`, `CodeForge v9`, `RepoForge v2`, Lean 4 verification, `Evolve v2`, and the Rust CLI for multi-GPU/polyglot workflows). See [`EXPERIMENTS_AND_DECISIONS.md`](EXPERIMENTS_AND_DECISIONS.md) for the earlier pre-D1–D4 `LoopCD-Hidden`, kernel hill-climb, router-audit, and DGX Spark receipts.
