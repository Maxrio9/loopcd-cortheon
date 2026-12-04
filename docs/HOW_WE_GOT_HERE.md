# How We Got Here: Origin, Patch Stack, Isolated Wins & Inference Optimization Roadmap

This document explains **where this repository started**, **which exact patches delivered every measured gain**, **which ideas failed**, **what worked in isolated experiments but is not yet integrated into defaults**, and **where to push inference optimization next** for this stack. Every figure links directly to verified receipts in [`docs/REPORT.md`](REPORT.md), [`docs/EXPERIMENTS_AND_DECISIONS.md`](EXPERIMENTS_AND_DECISIONS.md), [`docs/FAILURES_AND_LESSONS.md`](FAILURES_AND_LESSONS.md), and [`results/`](../results).

---

## 1. Where We Started: Upstream Baselines and Failure Modes

We started from three upstream pieces paired on **Inkling 2 Mini** (`EXL3 3.3–4.0 bpw` / `ModelOpt NVFP4` + `DFlash2` speculative decoding):

1. **Inference engine:** [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)
2. **Weights & drafter:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) + [`DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
3. **Verification proxy / orchestrator:** [`ashhart/Cortheon`](https://github.com/ashhart/Cortheon) (`v2.4.0` baseline during D1–D3, later rebased onto `v2.8.0`)

Running that raw combination exposed four concrete failure modes right away:

- **Silent `<think>` loops and budget burn on plain Inkling:** Unassisted `Inkling-2-Mini` got trapped in multi-turn agent loops (`16/36 = 44.4%` EXL3 with `3` loop traps in [Desktop D1](REPORT.md#2-desktop-d1-exl3-40bpw-agent-harnesses-exl3_l05-vs-exl3_noloop); `14/36 = 38.9%` ModelOpt NVFP4 with `9` zero-code turns in [`spark1_adapters/`](../results/history/07_spark_adapter_cortheon_20261203/README.md#6-single-pass-spark1_adapters-summary-n--362-per-arm)) and exhausted the full `8192`-token cap inside `<think>` on open-ended synthesis (`0/10` at `8K`; still `4/10` clipped at `16K`, [`FAILURES_AND_LESSONS.md`](FAILURES_AND_LESSONS.md#2-why-plain_base-scored-010-on-open_ended-at-8192-tokens--verified-with-a-16384-token-control)).
- **Broken think-close budget enforcement (`#5362`):** Upstream TensorFold checked only for a literal `</think>` token, whereas Inkling uses `<|end_message|><|message_model|><|content_text|>`. Think budgets were silently ignored, so `231/267` math calls and `270/271` CodeForge calls burned out inside `<think>` (`39/60` Cortheon math vs `57/60` plain long call; [`04/broken_budgets`](../results/history/04_rtx6000_leones_20261128)).
- **Raw upstream Cortheon regressed hard coding & misrouted non-computable prompts:** Even after enforcing think budgets, raw `CodeForge v7` lost **`-20 pp`** on `LiveCodeBench v6 hard` vs a single long CoT call (`14/60` vs `26/60`, `p=0.004`), spending tokens on `w3_repair` (`0/6` saves) and `Red-Team` overrides (`0` true kills, `3` false kills of passing Wave-1 code). Meanwhile, the raw router sent **`10/10` SuperGPQA MCQs** to 4-stream Python PAL and **`8/10` IFBench prompts** to multi-agent rewriting (`br-router-probe-on`), and Linux `bwrap --ro-bind / /` exposed `~/.ssh` and host `/run`.
- **High initial `LoopCD-Logits` decode overhead (`-27%` to `-32%`):** Early `LoopCD-Logits` dropped C1 decode from `158.1 -> 115.5 tok/s` (`-32%` visible `140.0 -> 95.7 tok/s`) because unbatched `rows < 32` verify reads re-streamed the `0.922 GB` BF16 `unembed` matrix for every draft token and ran a separate second pass for the pass-1 reference head.

---

## 2. Patch Trail: Every Layer That Moved Accuracy, Tokens, or Speed

Every improvement in this repository falls into two cleanly separated layers: **(A) Engine-level patches** in [`Maxrio9/TensorFold`](https://github.com/Maxrio9/TensorFold) + [`patches/tensorfold-v5-sm-aware/`](../patches/tensorfold-v5-sm-aware), and **(B) Orchestrator & sandbox patches** in [`flash_forge/`](../flash_forge).

### A. Engine Layer (`Maxrio9/TensorFold` + `patches/tensorfold-v5-sm-aware/`)

| Patch / Change | Where | Measured Impact | Notes / Receipts |
|---|---|---|---|
| **Inkling `<\|end_message\|>` think-close (`#5362`)** | `Maxrio9/TensorFold` (`ashhart/TensorFold` PR `#5402`) | **`+15 pp` math** (`39/60 -> 48/60`, `p=0.02`); thinking-cap hits `231 -> 0` | Mandatory foundation (`INKLING_THINK_CLOSE_NOTE`) · [`EXPERIMENTS_AND_DECISIONS.md`](EXPERIMENTS_AND_DECISIONS.md#41-baseline-spark--rtx-pro-6000-controls-nov-2729) |
| **`LoopCD-Logits` (`ω_max = 0.5`) + pass-1 coda + control shielding + DFlash2 solo-keep fix** | [`inkling2-mini-decode-hill`](https://github.com/Maxrio9/TensorFold/tree/inkling2-mini-decode-hill) (`f69e94bd4`) | `5,492/5,492` FP32 bit-exact (`1.176e-5` max adaptive err vs FP64); `48/48` C1/C4 parity; **`-23%` LCB long-call tokens**; EXL3 agents `16/36 -> 20/36` (`loop_triggers 3 -> 0`); Python REPL **`−49.5%` wall / `−57.9%` tokens**; NVFP4 agents `14/36 -> 20/36` (`zero_code_turns 9 -> 3`) | Leaves all 3 recurrent passes intact; shares no hidden state across contrastive heads · [`05_loopcd_logits_qual_20261128`](../results/history/05_loopcd_logits_qual_20261128) · [`REPORT.md`](REPORT.md#2-desktop-d1-exl3-40bpw-agent-harnesses-exl3_l05-vs-exl3_noloop) |
| **Kernel hill-climb (`t1-r1..t1-r4` + `v4`)**: `skip_ref_head`, batched `[final; ref]` LM head (`rows >= 32` tiling), 1024-thread 2-pass online softmax | [`inkling2-mini-decode-hill`](https://github.com/Maxrio9/TensorFold/tree/inkling2-mini-decode-hill) (`8ee246912b` → `f69e94bd4`) | **`skip` C1 think `+15.1%`**; zero `off` regression; on `v4` (`4.0bpw` EXL3 + `DFlash2` + `L0.5`), throughput reached **`161.4` (`C=1`) → `568.0 tok/s` (`C=16`)** (`3.52×` scaling vs `3.45×` `L0`) | Raw `L0.5` C1 penalty narrowed from `~30%` down to `~11%` EXL3 / `~17%` NVFP4 · [`06/ledger.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/ledger.jsonl) |
| **Wave A/B/C kernels & SM-aware EXL3 tuning** | [`patches/0001`](../patches/tensorfold-v5-sm-aware/0001-stack-cherry-pick-Wave-A-B-C-decode-prefill-kernels.patch), [`patches/0002`](../patches/tensorfold-v5-sm-aware/0002-prof-add-zero-overhead-TF_INKLING2_PROFILE_ROUND-CUD.patch), [`patches/0003`](../patches/tensorfold-v5-sm-aware/0003-exl3-inkling2-SM-aware-split-K-seg_wc-occupancy-__by.patch) (`inkling2-mini-sm-aware` `453914542`) | SM-aware split-K (`TF_EXL3_MIN_TILES`), `seg_wc` occupancy, `__byte_perm`, short-expert `red_fast`, plus zero-overhead per-stage CUDA profiler (`TF_INKLING2_PROFILE_ROUND=1`) | Pre-applied on `inkling2-mini-sm-aware`; see [`patches/README.md`](../patches/README.md) |
| **Patch `0050` native stray-call rescue** | [`patches/0005`](../patches/tensorfold-v5-sm-aware/0005-inkling2-port-Patch-0050-stray-call-rescue-TF_INKLIN.patch) (`TF_INKLING2_STRAY_CALLS=1`) | Rescued **`6/6` stray A/B probes** on each of two DGX Sparks with **`6/6` bit-identical token hashes** when non-stray | Adapted from `@CaryPalmerr` / MiaAI-Lab onto token-ID Inkling 2 parser · [`spark_stage3_gates_probes`](../results/spark_stage3_gates_probes) |

### B. Orchestrator & Sandbox Layer (`flash_forge/` in `loopcd-cortheon`)

| Patch / Change | Where | Measured Impact | Notes / Receipts |
|---|---|---|---|
| **`CodeForge` `CF-2` (`code_hc2=True`)** | [`flash_forge/code_forge.py`](../flash_forge/code_forge.py), [`flash_forge/engine.py`](../flash_forge/engine.py) | On `LCB v6 hard` (`n=60`): lifted **`14/60 -> 28/60 (46.7%)`** (`+14/−0`, `p=0.00012`); truncations **`41.3% -> 2.1%`**; verifier precision **`35.6% -> 59.1%`**; `-41.9%` tokens on `s20` | Pruned `w3_repair` & `s2_redteam`, kept Wave-2 targeted self-critique (`code_hc2=True`) · [`full60-cf2-on.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/full60-cf2-on.jsonl) |
| **`ReasonForge` `cf3`/`cf3b`** | [`flash_forge/reason_forge.py`](../flash_forge/reason_forge.py) | Low-T deterministic PAL (`T=0.25..0.60, top_k=20`, `20/20` consensus precision) + conditional unanchored `26k` `deep_escalate` + `_INT_EXPECTED_RE` + `suspect_zero`: **`28/30` AIME26 (`-65.6%` med tokens)**, **`26/30` HMMT26 (`-64%` med tokens)** | Only pays deep `26k` budget when `<2` PAL scripts agree or `0` is suspect · [`md-aime26-cf3b-on.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/md-aime26-cf3b-on.jsonl) |
| **Default-`direct` Router + Stage-0 Guards + Confidence/Margin Gates** | [`flash_forge/router.py`](../flash_forge/router.py) | Fixed `10/10` SuperGPQA + `10/10` IFBench misroutes → **`94/94 (100%)` live routing accuracy**, `0/44` false escalations, `0.644s` gate latency | Deterministic `mcq_guard`, `strict_constraint_guard`, `json_schema_extract_guard`, `meta_override_guard`, `short_factual_guard`; rejected 2-of-3 `direct` consensus (`37/60` at `+143%` tok vs single `38/60`) |
| **Hardware Scaling Gate + Full-Stack `D2` Pairing** | [`flash_forge/hardware.py`](../flash_forge/hardware.py), [`flash_forge/engine.py`](../flash_forge/engine.py) | Across 8 benchmarks (`n=336` paired on RTX PRO 4500 4.0bpw): **`58.9% -> 72.9%` (`198 -> 245/336`, `+14.0 pp`, `p < 0.0001`)**; `lcb_hard` `12 -> 27/60`; `open_ended` `0/10 -> 9/10` (`4/10 -> 9/10` vs `16K` control in `-38%` wall / `-52%` tokens) | Keeps un-oracled Python in `direct_code` when single-GPU `curve.speedup_c2 < 1.50` · [`REPORT.md`](REPORT.md#3-desktop-d2-4-way-cortheon--loopcd-matrix--open_ended-16k-control) |
| **Strict `bwrap` Sandbox, Client Stray Rescue, Harness Fixes, `v2.8.0` Base** | [`sandbox.py`](../flash_forge/sandbox.py), [`stray_rescue.py`](../flash_forge/stray_rescue.py), [`client.py`](../flash_forge/client.py), `SkillForge` / `RepoForge v2` / Lean 4 | Strict `ro_paths` allow-list closes `~/.ssh` exposure; client-side `stray_rescue` covers non-TensorFold servers (`18/18` rescued, `0` false rescues); main-thread `math_verify` eliminates `SIGALRM` false negatives; `900s` request timeout propagation | Rebased cleanly onto upstream `Cortheon v2.8.0` (`main` passes full pytest suite) · [`EXPERIMENTS_AND_DECISIONS.md`](EXPERIMENTS_AND_DECISIONS.md#5-phase-5-desktop-confirmation-d1d4-upstream-v26v28-and-spark-adapter-trials-dec-23-2026) |

---

## 3. Dead Ends Already Tested (Don't Repeat These)

Before changing defaults or spending GPU hours, check our 10 documented rejections in [`EXPERIMENTS_AND_DECISIONS.md`](EXPERIMENTS_AND_DECISIONS.md#decision-matrix-what-worked-what-didnt-and-why) and [`FAILURES_AND_LESSONS.md`](FAILURES_AND_LESSONS.md):

1. **`LoopCD-Hidden` (`ω=0.3` hidden-state mixing):** Null across `1,395` paired rows (`p=0.09`; `15/19` pooled math flips were `32K` cap hits). Replaced by `LoopCD-Logits`.
2. **`--loopcd-skip-thinking` mode:** Matched `L0` item-for-item (`8/20`) while burning **`+35.5%` more tokens** (`851,908` vs `628,542`) than full `--loopcd-logits 0.5`.
3. **Lowering `LoopCD-Logits` from `0.5` to `0.35` (`hc_loopcd_035`):** Dropped `-6.2 pp` across D3 (`78/130` vs `86/130`, `hmmt_feb26 18/30`, `open_ended 7/10`).
4. **Raising LM-head tiling to `rows >= 2` (`t1-r3`) or `rows >= 16` (`t1-r5`):** `rows >= 2` regressed `off`/`skip` by `-4%..-8.5%`; `rows >= 16` created a `warm()`/`DepthRule` drafting discontinuity (`acc% 60.6 -> 51.1%`). Keep `rows >= 32`.
5. **Forcing `2` loop passes on fixed `3`-pass `Inkling-2-Mini`:** Broke generation (`is_varloop: false`); 2-pass speedup (`+34%`) applies only to `TML-d24-varloop-research`.
6. **Making `last_loop` KV cache the default:** Halves global KV to unlock `1M` context on `32 GB`, **but** regressed `20/20 -> 18/20` on `longctx` (`two_hop` loops) and broke prefill chunk invariance (`0/2` vs `2/2`).
7. **Raw `CodeForge v7` / keeping Wave-3 repair + Red-Team:** `-20 pp` behind single long CoT on `LCB v6 hard` (`14/60` vs `26/60`) until Wave-3 & Red-Team were pruned.
8. **Global high temperature (`T=1.0, top_k=0`) in `ReasonForge` (`cf2`):** Bloated tokens `3.4×` and broke PAL extraction.
9. **2-of-3 `direct` consensus on general prompts (`solve_direct_consensus`):** Scored worse (`37/60` vs `38/60`) at `+143%` tokens on `SuperGPQA-60`.
10. **Dropping `code_hc2=True` in favor of `C=4` streams (`hc_v4_c4_parallel`):** Fell back `-5.4 pp` overall (`79/130` vs `86/130`; `lcb_hard 23/60` vs `27–29/60`).

---

## 4. Promising Isolated Wins (Not Yet Integrated in `main`)

Everything below showed strong signal in **isolated experiments or code branches**, **not** full integrated end-to-end verification in `main`. We explicitly document them here so contributors know both the upside and what still needs end-to-end validation:

| Candidate / Finding | Status in `main` | Observed Isolated Result | What Is Missing / Unverified | Receipts |
|---|---|---|---|---|
| **Fix base-model self-router math under-escalation** | **Diagnostic only** (not yet implemented in [`router.py`](../flash_forge/router.py)) | On DGX Spark Base ModelOpt NVFP4 (`mo_base_cortheon`), whenever the router escalated to `ReasonForge` it hit **`12/12 (100.0%)` `aime26`** & **`13/16 (81.2%)` `hmmt_feb26`** (`89.3%`), **but `32/60` math prompts were left in `direct_default` (`65.6%`)** vs only `6/60` unescalated on `prime-v11` | Needs Stage-0 Olympiad-math detector or router calibration tested across both math & non-math (`ifbench` / `supergpqa`) to verify zero false-escalation regression | [`07_spark_adapter_cortheon_20261203/README.md`](../results/history/07_spark_adapter_cortheon_20261203/README.md#5-routing--gating-observations) |
| **Adapter merging (`prime-v11` / `pi-plus-prime`) + `LoopCD` + `Gated Cortheon`** | **Isolated NVFP4 weights experiments** (not packaged into default EXL3 recipes) | `mo_prime_cortheon` hit **`30/30 (100%)` `aime26`** (`0.870×` wall vs `mo_base_cortheon`) and cut `lcb_hard` (`0.215×` wall / `0.235×` tok) & `ifbench` (`0.498×` wall) by `2×–4.6×`. Meanwhile `pi_prime_l05` already hit `28/30` & `22/30` single-pass (saturation boundary: adding Cortheon gave `0.0 / -3.3 pp` at `1.59–2.27×` wall) | Testing `prime-v11` / `pi-plus-prime` merged onto EXL3 (`4.0bpw` desktop) and tuning router thresholds when adapters already shorten/stabilize thinking | [`07_spark_adapter_cortheon_20261203/README.md`](../results/history/07_spark_adapter_cortheon_20261203/README.md) |
| **`hc_tight_fast` (`num_streams=3, code_hc2=True`)** | **Isolated Desktop D3 config** (default `ForgeConfig.num_streams` is still `4`) | **`85/130 (65.4%)`** vs baseline `86/130` (`p=1.0`), finishing in **`0.876×` wall time**, **`0.905×` tokens**, **`0.924×` calls** (`hmmt_feb26` matched `22/30`, `lcb_hard` `28/60`, `open_ended` `9/10`) | Full 8-suite D2 matrix confirmation (`336` items) and DGX Spark verification | [`REPORT.md`](REPORT.md#4-desktop-d3-cortheon-config-hill-climb) |
| **Opt-in decode MoE expert pruning (`Patch 0004`)** | **Shipped behind flags (default OFF)** in [`patches/0004`](../patches/tensorfold-v5-sm-aware/0004-inkling2-add-opt-in-experimental-decode-MoE-pruning-.patch) | Adds `TF_INKLING2_MOE_TOPK` and `TF_INKLING2_MOE_BATCH_PRUNE` (`TF_INKLING2_MOE_KEEP_MIN`, `TF_INKLING2_MOE_MIN_WT`) restricting active EXL3 decode experts per wave (`rows <= 8`) with weight renormalization | Accuracy/KL vs `tok/s` sweep across math, coding, and `macaq_tools` has **not** been benchmarked end-to-end | [`patches/0004`](../patches/tensorfold-v5-sm-aware/0004-inkling2-add-opt-in-experimental-decode-MoE-pruning-.patch) |
| **`Cortheon v2.8.0` (`SkillForge`, `CodeForge v9`, `RepoForge v2`, Lean 4) under multi-GPU / fast-parallel scaling** | **Integrated on `main` & unit-tested** (paired single-GPU D1–D3 receipts are `v2.4.0`) | `SkillForge` + `CodeForge v9` + `RepoForge v2` have strong standalone receipts on MLX/API models (`results/skillforge_card_free_ablation_qwen25_7b.json`, `results/repoforge_v2_multifile_qwen36_35b.json`), **but** on single-GPU cards (`speedup_c2 < 1.50×`), the hardware gate bypasses un-oracled `CodeForge v9` (`59/60` direct) | End-to-end paired `v2.8.0` run on a multi-GPU / RTX PRO 6000 (`speedup_c2 >= 1.50×`) endpoint + multi-episode `SkillForge` playbook distillation with `Inkling-2-Mini` | [`EXPERIMENTS_AND_DECISIONS.md`](EXPERIMENTS_AND_DECISIONS.md#6-open-directions-what-has-not-been-tested-yet) · [`FAILURES_AND_LESSONS.md`](FAILURES_AND_LESSONS.md#6-why-upstream-cortheon-v260-tied-math-but-did-not-improve-single-gpu-python-79130-vs-86130) |

---

## 5. Inference Optimization Roadmap for This Stack

For contributors specifically focused on **making `Inkling-2-Mini + LoopCD-Logits + DFlash2 + Gated Cortheon` faster and cheaper to serve**, here is the concrete engineering map grounded in our profiler and kernel ledger (`t1-r0..r5`).

First, turn on Patch `0002`'s zero-overhead CUDA round breakdown on `inkling2-mini-sm-aware` before tuning anything:

```sh
TF_INKLING2_PROFILE_ROUND=1 ./zig-out/native/bin/tensorfold-native serve ...
```

### Target 1 — Eliminate the `0.922 GB` BF16 `unembed` LM-Head Bandwidth Tax (`LoopCD-Logits`)
- **Current bottleneck:** `Inkling-2-Mini` has a `200,058 × 2,304` BF16 `unembed` matrix (`0.922 GB` read per token **per head**), which accounts for virtually the entire `~11–18%` raw C1 decode penalty of `--loopcd-logits 0.5` (`65.3` vs `73.3 tok/s` on EXL3 4.0bpw Spark; `56.9–58.2` vs `68.7–69.8 tok/s` on NVFP4 Spark; [`REPORT.md`](REPORT.md#1-spark-stage-3-patch-0050-stray-call-gates--scaling-probes)).
- **Next experiments to try:**
  1. **Two-stage shortlist reference head:** Compute the full `200,058`-vocab final-pass logits first, gather the top-`K` candidate token IDs (plus any `<|...|>` control tokens), and run `unembed_ref` *only* over those `K` rows (for example `K = 64..256`). That cuts reference-head HBM reads by **>100×** while keeping the contrast exact over all plausible candidate tokens.
  2. **Quantized (`FP8` / `INT8` per-row) reference `unembed` copy:** Because pass-1 coda weights only shift probabilities near decision boundaries (`ω_max = 0.5`), halving the memory footprint of the second head halves its bandwidth cost at `C=1..8`.
  3. **Fused `[final; ref]` GEMM + online-softmax epilogue:** Avoid materializing the full `2 × 200,058` intermediate FP32 logit buffers in global memory before running `tf_ink2_loop_logit_params`. *(Remember lesson `t1-r3` / `t1-r5`: keep verify-window tiling aligned at `rows >= 32` so `warm()`/`DepthRule` drafting stays smooth!)*

### Target 2 — Cross-Stream Prefix KV Sharing for Parallel Cortheon Waves
- **Current bottleneck:** When `ReasonForge`, `CodeForge`, or `ThinkForge` fans out `B = 3–4` concurrent streams (plus the router call beforehand), all streams share `~85–95%` identical system + problem prompt tokens. Without cross-stream KV page sharing, prefill compute and prompt KV slots are duplicated `3–4×`, slowing TTFT and tightening KV pressure under `parallel >= 8`.
- **Next experiments to try:**
  1. Prefix-tree / radix KV page reuse across concurrent streams within a Cortheon request (`--prompt-cache-gib` + prefix page pinning across router → wave-1 → wave-2 calls).
  2. Batched prompt prefill + wave-synchronized decode step scheduling so wave-1 early-abort releases KV pages the exact millisecond consensus clears (`<2` PAL matches or passing Wave-1 test).

### Target 3 — `DFlash2` × `LoopCD-Logits` Co-Tuning
- **Observed signal:** `LoopCD-Logits = 0.5` consistently *raises* `DFlash2` draft acceptance (`0.4174 -> 0.4605` on EXL3; `0.4688 -> 0.4942` on base NVFP4; `0.6088–0.6581` on `pi_prime_l05`), partially masking the second LM-head read at higher acceptance.
- **Next experiments to try:**
  1. Tune verify block length & `TF_INKLING2_DFLASH2_SHARED` specifically with `LoopCD=0.5` enabled across `sm_86`, `sm_89`, `sm_120`, and `sm_121`.
  2. Distill / fine-tune a `DFlash2` drafter directly on `LoopCD=0.5` (+ `prime-v11` / `pi-plus-prime`) target distributions to push average accepted tokens per draft step even higher.

### Target 4 — `sm_121` (DGX Spark) & `sm_120` (Blackwell) Kernel / MoE Batch Scaling
- **Why this unlocks more than raw `tok/s`:** On `flash_forge/hardware.py`, single-GPU `CodeForge` escalation stays disabled whenever `curve.speedup_c2 < 1.50×`. Currently `speedup_c2` is `1.29×` on RTX PRO 4500 (`v4`) and `1.10–1.29×` on DGX Spark ModelOpt NVFP4 (`L0.5`). Pushing **`C=2` / `C=4` aggregate decode efficiency past `1.50×`** on `sm_121` / `sm_120` unlocks parallel execution-verified `CodeForge v9` on single cards *without* sacrificing wall-clock latency!
- **Next experiments to try:**
  1. Sweep `TF_EXL3_MIN_TILES`, `TF_INKLING2_GATE_SPLIT`, and `TF_INKLING2_MOE_GATE_SK` using `TF_INKLING2_PROFILE_ROUND=1` per architecture (`sm_86`, `sm_89`, `sm_120`, `sm_121`).
  2. Benchmark `Patch 0004`'s batch-aware decode MoE pruning (`TF_INKLING2_MOE_BATCH_PRUNE=1`, `TF_INKLING2_MOE_TOPK=6`) for quality/KL trade-offs under `C=2..8` Cortheon waves where union-of-experts weight movement dominates latency.
  3. Profile ModelOpt NVFP4 `C=2..8` grouped MoE & linear dispatch on `sm_121` (where `modelopt_prime_l05` only scaled `52.32 -> 57.77 tok/s` = `1.104×` at `C=2`, vs `1.6×` on EXL3 multi-card).

### Target 5 — Architecture-Level Efficiency (`varloop` + `LoopCD-Logits` & Hybrid KV)
- **`varloop` + `LoopCD-Logits`:** Reducing recurrent passes (`3 -> 2`) on true `is_varloop` checkpoints boosted decode `+34%` at `0.028 nats/tok` NLL ([`EXPERIMENTS_AND_DECISIONS.md`](EXPERIMENTS_AND_DECISIONS.md#12-variable-loop-passes-varloop-check)). Porting `LoopCD-Logits` onto a `varloop` branch lets you trade 2-pass decode on easy `<think>`/direct spans with 3-pass `LoopCD` contrast on hard spans.
- **Selective `last_loop` KV sharing:** Blanket `last_loop` cut global KV `50%` (1M context on `32 GB`), at the cost of `2/2` `two_hop` loops. Testing *partial* (middle-layer-only or long-context-triggered) `last_loop` KV sharing could reclaim most of the `50%` KV savings while preserving `20/20` `longctx` accuracy.
