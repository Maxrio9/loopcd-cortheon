# Experiments, Negative Ablations, and Design Decisions Ledger

This document records the complete chronological trail of engine modifications, Cortheon tuning experiments, dead ends, bug discoveries, and architectural choices made across the **LoopCD + Patch 0050 + Gated Cortheon** project—together with raw receipts archived in [`results/history/`](../results/history) and [`results/`](../results) so contributors can inspect or extend every decision without re-running dead ends.

---

## Decision Matrix (What Worked, What Didn't, and Why)

| Experiment / Idea | Verdict | Headline Measured Effect | Why / Decision | Receipts |
|---|---|---|---|---|
| **`LoopCD-Hidden` (`ω=0.3`, source-space mix)** | **Rejected** | Null on 1,395 paired rows (`IFEval -0.7 pp`, `HE+ +0.6 pp`, `MBPP+ -2.1 pp`, `AIME25+26 +2.9 pp`, `p=0.09`; `15/19` flips were `32K` cap hits); initial `-5` math claim was `temp=1.0` seed noise (`57/60` vs `52/60`) | Replaced by `LoopCD-Logits` | [`01_loopcd_hidden_20261125`](../results/history/01_loopcd_hidden_20261125) · [`04_rtx6000_leones_20261128`](../results/history/04_rtx6000_leones_20261128) |
| **Varloop `2`-pass forcing on fixed `3`-pass Mini** | **Rejected** | Broke generation on `Inkling-2-Mini` (`is_varloop: false`); only valid on `TML-d24-varloop-research` | Keep `3` passes for Inkling 2 Mini | [`04/enforced_budgets_r2`](../results/history/04_rtx6000_leones_20261128/enforced_budgets_r2) |
| **`--loopcd-skip-thinking` mode** | **Rejected (as default)** | `s20-b-skip` matched `L0` item-for-item (`8/20`, `+0/−0`) and burned `+35.5%` more tokens than full `L0.5` (`851,908` vs `628,542`) | Skipping during `<think>` forfeits LoopCD's thinking-loop compression; keep full `--loopcd-logits 0.5` | [`06/runs/s20-b-skip.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/s20-b-skip.jsonl) |
| **`LoopCD-Logits` (`ω_max = 0.5`) + Kernel Hill-Climb** | **Keep (`0.5`)** | `5,492/5,492` coda logit bit-exactness (max FP64 err `1.176e-5`); `-23%` long-call tokens on LCB hard (`29.8k` vs `38.7k`); `-36.6%..-70.9%` median math tokens when paired with Cortheon | Note `0.35` lost `-6.2 pp` (`hc_loopcd_035`: `78/130` vs `86/130`) | [`05_loopcd_logits_qual_20261128`](../results/history/05_loopcd_logits_qual_20261128) · [`06/ledger.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/ledger.jsonl) |
| **Engine LM-head tiling at `rows >= 2` (`t1-r3`) or `rows >= 16` (`t1-r5`)** | **Rejected & Reverted** | `rows>=2` slowed 8-row `off` (`-4.2..-4.4%`) and `skip` (`-8.5%`); `rows>=16` skewed `warm()`/`DepthRule` drafting (`acc% 60.6->51.1%`, `-5.9..-7.2%` sampled) | Keep batched `[final; ref]` LM head with `rows>=32` tiling (`t1-r4` `8ee246912b`) | [`06/configs/`](../results/history/06_hillclimb_engine_and_cortheon_20261130/configs) · [`06/ledger.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/ledger.jsonl) |
| **`last_loop` KV cache vs `per_loop`** | **Conditional / Alt** | Exact `50%` global KV reduction (`16,896 -> 8,448 B/tok` FP8), unlocks **1M context on 32 GB** (`4/4` needles at `478K` & `918K`), `18/20` paired `longctx` | Not default: `2/2` `two_hop` loops at 32K and `0/2` prefill chunk-size invariance vs `20/20` & `2/2` on `per_loop` | [`02_lastloop_kv_20261126`](../results/history/02_lastloop_kv_20261126) |
| **Raw Default Cortheon vs Single Long CoT (`Qwen3.8` / `Inkling`)** | **Rejected (`CodeForge` v7 raw)** | Tied 1-long-call on Spark AIME25 (`75/90` vs `75/90` at `~2x` tok) and lost `-20 pp` on RTX 6000 LCB hard (`14/60` vs `26/60`, `p=0.004`) | Fix `</think>` close bug (`#5362`), drop W3 + Red-Team (`CF-2`), add router/hardware gates | [`03_cortheon_spark_qwen38_20261127`](../results/history/03_cortheon_spark_qwen38_20261127) · [`04/enforced_budgets_r2`](../results/history/04_rtx6000_leones_20261128/enforced_budgets_r2) |
| **Cut `CodeForge` Wave 3 & `Red-Team`; keep `code_hc2` (`CF-2`)** | **Keep (`code_hc2`)** | On LCB hard (`n=60`): lifted `14/60 (C)` / `16/60 (D)` -> **`28/60 (46.7%)`** (`+14/-0`, `p=0.00012` vs `C`), cut truncations `41.3% -> 2.1%`, verifier precision `35.6% -> 59.1%` | Dropping `code_hc2=True` in D3 (`hc_v4_c4_parallel`) fell back to `23/60` (`38.3%`) | [`06/runs/full60-cf2-on.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/full60-cf2-on.jsonl) · [`desktop_d3_cortheon_hc`](../results/desktop_d3_cortheon_hc) |
| **ReasonForge global high-T (`cf2`) vs low-T PAL + `26k` Deep Escalate (`cf3`/`cf3b`)** | **Keep (`cf3b`)** | Global `T=1.0, top_k=0` bloated tokens `3.4x` (`12.6k` vs `3.7k`) & broke PAL (halted at `14/15`). Low-T PAL + `26k` deep escalate + `suspect_zero` hit **`26/30`** HMMT26 & **`28/30`** AIME26 (`-65.6%` med tok) | Keep Wave-1/2 low-T determinism + conditional unanchored deep proof only on `<2` agreeing PAL scripts or `0` | [`06/runs/md-hmmt26-cf3-on.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/md-hmmt26-cf3-on.jsonl) · [`06/runs/md-aime26-cf3b-on.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/md-aime26-cf3b-on.jsonl) |
| **Default-`direct` Router + Hardware Scaling Gate (instead of 2-of-3 `direct` consensus)** | **Keep** | Fixed `10/10` SuperGPQA & `10/10` IFBench misroutes (`94/94 = 100%` live routing, `0/44` false escalations, `0.644s` gate); single `direct` (`38/60`) beat 2-of-3 consensus (`37/60` at `+143%` tok) | Enables `+14.0 pp` overall (`198 -> 245/336`, `p<0.0001`) while speeding up single-GPU tasks | [`06/runs/v4-gated-eval.json`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/v4-gated-eval.json) · [`desktop_d2_cortheon_4way`](../results/desktop_d2_cortheon_4way) |
| **Patch `0050` Native + Client Stray-Call Rescue** | **Keep** | Rescued `18/18` stray blocks (`6/6` bit-identical token hashes, `6/6` runnable ON vs `0/6` OFF); `0` false rescues on declared tools | Zero inference downside; eliminates silent tool/code drops | [`06/runs/stray-rescue-eval.json`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/stray-rescue-eval.json) · [`spark_stage3_gates_probes`](../results/spark_stage3_gates_probes) |
| **Gated Cortheon over Base vs Tuned Adapters (Spark ModelOpt NVFP4)** | **Conditional** | `mo_base_cortheon`: `144/206` (`+10.0/+6.7 pp` math over `base_l05`, `12/12` `aime26` when escalated vs `32/60` left `direct_default`); `mo_prime_cortheon`: `150/206` (**`30/30` `aime26`**, `0.693×` pooled wall vs base); `mo_pi_prime_cortheon`: `151/206`, `0.0/−3.3 pp` math (`1.6–2.3×` wall) | Big math gain on base & `prime-v11` (+ ~`4.6×` LCB / `2×` IFBench speedup from adapter conciseness); diminishing returns once an adapter already saturates (`pi-plus-prime`) | [`07_spark_adapter_cortheon_20261203`](../results/history/07_spark_adapter_cortheon_20261203/README.md) |

---

## 1. Phase 1: `LoopCD-Hidden` vs `LoopCD-Logits` and `varloop` (Nov 25–29, 2026)

### 1.1 `LoopCD-Hidden` (`3.3bpw` EXL3, RTX PRO 4500) — Null Result
We first implemented **hidden-state mixing** (`LoopCD-Hidden`, mixing pass-1 and pass-3 attention-residual source tensors before layer 18) on `Inkling-2-Mini EXL3 3.3bpw` (`1,395` graded rows across 6 suites, `FP8 KV`, `DFlash2 FP8`, `ctx=65536`, `longctx=270336`) comparing `ω = 0` vs `ω = 0.3` ([`01_loopcd_hidden_20261125`](../results/history/01_loopcd_hidden_20261125)):

| Suite (`n`) | `ω = 0` | `ω = 0.3` | Δ pp `[95% CI]` | Verdict |
|---|---:|---:|---|---|
| `IFEval` prompt-strict (`541`) | `91.9` | `91.1` | `−0.7 [−2.8, +1.1]` | No difference |
| `HumanEval+` plus (`164`) | `93.3` | `93.9` | `+0.6 [−2.4, +3.7]` | No difference |
| `MBPP+` plus (`378`) | `77.0` | `74.9` | `−2.1 [−5.6, +1.3]` | No difference |
| `AIME 2025` (`30 × 4`) | `87.5` | `89.2` | `+1.7 [−2.5, +5.8]` | No difference |
| `AIME 2026` (`30 × 4`) | `82.5` | `86.7` | `+4.2 [0.0, +8.3]` | No difference (`p = 0.13`) |
| `AIME 25+26` pooled (`60 × 4`) | `85.0` | `87.9` | `+2.9 [0.0, +5.8]` | **`15/19` flips were `32K` cap hits** (`p = 0.09`) |
| `longctx` multi-needle (`72`) | `91.7` | `88.9` | `−2.8 [−11.1, +4.2]` | No difference |

An additional `ω ∈ {0, 0.15, 0.3, 0.5}` sweep on the first 200 IFEval prompts stayed flat (`89.5, 90.0, 89.0, 88.0`). Meanwhile on RTX PRO 6000 (`Nov 28–29`), a second seed on plain `temp=1.0` AIME+HMMT scored `52/60` against `57/60`, proving the earlier `−5` `LoopCD-Hidden` discrepancy at `ω=0.15` was pure seed variance.

**Decision:** Abandon `LoopCD-Hidden`; Inkling's authors specifically recommended **adaptive `LoopCD-Logits`** contrasting final-pass vs pass-1-coda logits (`ω_max = 0.5`).

### 1.2 Variable Loop Passes (`varloop`) Check
We also tested `thinkingmachines/TML-d24-varloop-research` vs fixed-pass `Inkling-2-Mini`:
- `TML-d24-varloop-research` (`2` vs `3` passes): `34%` faster decode (`13.3` vs `9.9 tok/s` at C1, `69.6` vs `52.4` at C16 on the slow NVFP4 path; `29/32` top-1 tokens matched vLLM at 3 passes; `0.028 nats/tok` NLL cost at 2 passes).
- **Fixed-pass `Inkling-2-Mini` (`is_varloop: false`):** forcing `2` passes produced broken output. Never override loop pass count on fixed-pass Inkling 2 Mini.

---

## 2. Phase 2: `last_loop` vs `per_loop` KV Cache for 1M Context on 32 GB (Nov 26, 2026)

In [`02_lastloop_kv_20261126`](../results/history/02_lastloop_kv_20261126) (RTX PRO 4500 32 GB, `3.3bpw` EXL3, `--parallel 1 --no-drafts`):
- Sharing the global KV cache across the 3 loop passes (`last_loop`, keeping all 48 convolution states pass-local) cuts global KV per token by **50%** (`32,768 -> 16,384 B/tok` BF16; `16,896 -> 8,448 B/tok` FP8).
- In **FP8 KV**, `per_loop` OOMs above 512K (`23.07 GiB` process at 512K; refused at 768K/1M), whereas **`last_loop` fits the full `1,048,576` window (`23.71 GiB` process, `26.35 GiB` device peak)** and solved live 4-needle probes at **`478,493` tokens (`4/4`, `328.7s`)** and **`918,322` tokens (`4/4`, `878.4s`)**.
- **Why `per_loop` stays default:** across 20 paired `longctx` items (`32K–246K`), `per_loop` scored **`20/20`** while `last_loop` scored **`18/20`** (both misses were 32K `two_hop` prompts entering filler-copying loops). Moreover, changing prefill chunk size (`TF_INKLING2_PREFILL_ROWS` `2048` vs `4096`) remained **`2/2`** token-identical under `per_loop` vs **`0/2`** under `last_loop` (and cross-mode identity was **`0/8`**). Use `last_loop` only when >512K context on 32 GB is explicitly required.

---

## 3. Phase 3: `LoopCD-Logits` Exactness Qualification & Kernel Hill-Climb (Nov 28 – Dec 1, 2026)

### 3.1 Pass-1 Coda & Control-Token Qualification (`Gates a–e`)
In [`05_loopcd_logits_qual_20261128`](../results/history/05_loopcd_logits_qual_20261128) (RTX PRO 4500, `3.3bpw` EXL3, FP8 KV, DFlash2 FP8):
- **Architecture:** Pass-1 coda runs layers `18..23` from the pre-pass-2 attention-residual source boundary `{block_0, B12, layer_17_partial}` using 6 dedicated per-stream visit cache slots (`5` sliding rings + `1` global FP8 plane + convolution/rewind backup states), preserving exact KV paging and semantics.
- **Bitwise exactness:** `16/16` off-path (`WMAX=0`) prompt/concurrency hashes matched baseline; `5,492/5,492` teacher-forced positions across code/math/prose matched a separate single-pass reference CUDA model **bit-for-bit in FP32**, with max adaptive error `1.176 × 10⁻⁵` vs FP64. Mean teacher NLL moved `-0.657062 (off) -> -0.664954 (cap 0.3) -> -0.683651 (cap 0.5)`.
- **Bug caught in [`first-server-run/comparisons.json`](../results/history/05_loopcd_logits_qual_20261128/first-server-run/comparisons.json):** On fully accepted solo DFlash2 windows, the CUDA host skipped the optional `keep` callback, desynchronizing the thinking-token tracker (`on`/`skip` diverged across solo vs concurrent runs). Reconstructing thinking state from `(pre_window_thinking, retained_tokens)` fixed all **`48/48`** C1/C4 × plain/drafted comparisons.

### 3.2 Bandwidth Bottleneck & Kernel Hill-Climb (`t1-r0` .. `t1-r5` + `v4`)
Initial `LoopCD-Logits` (`engine-note`) suffered a **`-27%` to `-32%` C1 decode penalty** (`158.1 -> 115.5 tok/s` think, `140.0 -> 95.7 tok/s` visible) and still lost **`-21%`** in `--loopcd-skip-thinking`. Why: `m.w.unembed` is **`0.922 GB` (`200,058 × 2,304 × 2`) in BF16**, and unbatched `rows < 32` `tf_ink2_rowdot` re-read `0.922 GB` separately for every row in `DFlash2` verify windows (`7.4–14.7 GB` per step) plus a separate second pass for the reference coda head.

Every engine experiment is logged in [`06_hillclimb_engine_and_cortheon_20261130/ledger.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/ledger.jsonl) (`4.75bpw` EXL3, RTX PRO 4500):

| Step | Change Tested | C1 Think | C1 Vis | C8 Sum / Agg | Sampled Think / Vis | Verdict |
|---|---|---:|---:|---:|---:|---|
| `t1-r0` | Baseline `engine-note` (`off` / `on` / `skip`) | `158.1` / `115.5` / `124.2` | `140.0` / `95.7` / `93.2` | `250.5/234.7` · `193.5/182.6` · `193.6/182.2` | — | Reference |
| `t1-r1` | Always shield Inkling control tokens in `on` (`on == skip` when visible) | `160.9` / `115.3` / `127.4` | `141.7` / `94.4` / `95.3` | `253.9/238.0` · `196.1/185.0` · `199.6/188.1` | — | **Kept** |
| `t1-r2` | `skip_ref_head` on all-thinking rounds (`skip` mode) | `skip`: **`146.7`** | `skip`: `95.2` | `skip`: **`228.9 / 212.9`** | `off` `129.4`/`121.6` · `skip` `118.9`/`94.0` | **Kept** (`+15.1%` C1 think) |
| `t1-r3` | Batched `[final; ref]` LM head **+** `rowdot_tiles` at `rows >= 2` | `on`: `123.4` · `off`: `163.8` | `on`: `98.1` | `on`: `210.6 / 197.6` | `off` `124.0`/`116.2` (`-4.2/-4.4%`) · `skip` **`108.8` (`-8.5%`)** | **Rejected `rows>=2`** (32-row tile waste on 8-row verify) |
| `t1-r3b` | Batched `[final; ref]` LM head only (restore `rows >= 32` tiling) | `on`: `119.3` · `skip`: `147.9` | `on`: `96.4` · `skip`: `96.4` | `on`: `204.7/190.4` · `skip`: `229.0/214.0` | `off` **`131.2`**/`120.5` · `skip` **`119.8`**/`94.5` | **Kept** (0 `off` regression) |
| **`t1-r4`** | `+ 1024`-thread 2-pass online-softmax `tf_ink2_loop_logit_params` (`8ee246912b`) | `on`: **`120.6`** · `skip`: `147.8` | `on`: **`98.1`** · `skip`: **`97.8`** | `on`: **`206.0/191.3`** · `skip`: **`231.8/215.4`** | `on`: **`105.1`/`96.6`** · `skip`: `119.8`/**`96.1`** | **Winner (`8ee246912b`)** (`4/4` bit-exact) |
| `t1-r5` | Raise `rowdot_tiles` trigger to `rows >= 16` | `on`: `120.9` · `skip`: `144.7` | `on`: `95.7` · `skip`: `95.6` | `on`: `213.8/200.8` · `skip`: `229.2/214.3` | `skip`: `111.2` (`-7.2%`) / `90.4` (`-5.9%`); `acc% 60.6->51.1%` | **Rejected & Reverted** (created `warm()` `DepthRule` discontinuity) |

Moving this patch set onto `TensorFold v4` (`f69e94bd4` on `4.0bpw` EXL3 + `DFlash2 FP8`, [`conc-probe-v4.json`](../results/history/06_hillclimb_engine_and_cortheon_20261130/configs/conc-probe-v4.json)) pushed `L0.5` throughput to `C=1: 161.4 -> C=2: 208.2 -> C=4: 283.8 -> C=8: 393.8 -> C=16: 568.0 tok/s` (`3.52×` scaling vs `3.45×` when `L0` off), with `TF_INKLING2_DFLASH2_SHARED=2` beating `=4` across `C=1..4`.

---

## 4. Phase 4: Early Cortheon Failure Modes, Sandbox Audit, & Budget Fixes (Nov 27 – Dec 1, 2026)

### 4.1 Baseline Spark & RTX PRO 6000 Controls (`Nov 27–29`)
1. **DGX Spark `Qwen3.8-Flash-Next` ([`03_cortheon_spark_qwen38_20261127`](../results/history/03_cortheon_spark_qwen38_20261127)):** Across 3 configs on `AIME 2025`, Cortheon beat short single capped calls (`27/30` vs `18/30` Hibana; `22/30` vs `15/30` TF 4-bit) **but tied a single unconstrained long call (`75/90` vs `75/90` pooled, `+3/-2`, `+1/-1`, `+3/-4`, all `p=1.0`) at ~`2×` the tokens** (`23.9k` vs `10.7k`). That run also exposed that upstream Linux `bwrap` (`--ro-bind / /`) allowed reading `~/.ssh` and host `/run`, prompting our strict allow-list `ro_paths` patch in [`sandbox.py`](../flash_forge/sandbox.py).
2. **RTX PRO 6000 `#5362` Broken Think-Close Bug ([`04/broken_budgets`](../results/history/04_rtx6000_leones_20261128/broken_budgets)):** Upstream TensorFold checked only for a literal `</think>` token, whereas Inkling uses `<|end_message|><|message_model|><|content_text|>`. With budgets silently ignored, `231/267` math calls and `270/271` CodeForge calls burned their entire `max_tokens` inside `<think>` (`39/60` math vs `57/60` plain long call). Fixing `#5362` (with `ashhart/TensorFold` PR `#5402`) immediately lifted Cortheon math by **`+15 pp` (`39/60 -> 48/60`, `p=0.02`)** and eliminated thinking-cap hits (`231 -> 0`).
3. **Why Raw Default `CodeForge` Still Lost `-20 pp` Even After Enforcing Budgets ([`04/enforced_budgets_r2`](../results/history/04_rtx6000_leones_20261128/enforced_budgets_r2)):**
   On `LCB v6 hard` (`n=60`), default `CodeForge v7` scored **`14/60` (`C`, off)** and **`16/60` (`D`, `L0.5`)** vs **`26/60` (`A`, single long call)** and **`27/60` (`B`, `L0.5`, `-23%` tokens `29.8k` vs `38.7k` and `-22%` GPU-s/correct)**. Simply multiplying budgets by `4×` (`cap4` `18/60`; `N-hi` `19/60`) failed because `35.5%–43.7%` of calls still hit length truncations and wasted tokens inside anchored retries.

### 4.2 Diagnosing & Fixing `CodeForge`, `ReasonForge`, and `Router` (`Nov 30 – Dec 1`)
Detailed per-call diagnostics on a 20-problem `LCB v6 hard` dev slice (`s20`) plus multi-domain probes isolated four concrete Cortheon failure mechanisms (receipts in [`06/runs/`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs)):

1. **`CodeForge` (`CF-1` -> `CF-2`, [`full60-cf2-on.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/full60-cf2-on.jsonl)):**
   - Default `Sample-First` mode starved oracle verification; meanwhile `w3_repair` (`14.4%` of tokens in `CF-1`) saved **`0/6`** problems, and `s2_redteam` + arbiter (`18.0%` of tokens) produced **`0`** passing kills while causing **`3`** false `__rt_fatal__` overrides on valid Wave-1 code (`abc390_g`, `abc399_e`, `arc194_b`).
   - Pruning Wave 3 & `redteam` + raising implementation room (`codeforge_hc2`, `--no-code-redteam` / `--no-code-w3`) cut total tokens `-41.9%` (`1.32M -> 765k` on `s20`) and on **full 60/60 `LCB v6 hard`** achieved **`28/60 (46.7%)`** — beating raw Cortheon `C` (`+14/-0`, `+23.3 pp`, `p=0.00012`), `D` (`+12/-0`, `+20.0 pp`, `p=0.00049`), `cap4` (`+11/-1`, `p=0.00635`), and `N-hi` (`+10/-1`, `p=0.01172`), cutting length truncations from `41.3% -> 2.1%` and lifting verifier precision from `35.6% -> 59.1%`.
2. **`ReasonForge` (`cf2` failed -> `cf3`/`cf3b` won):**
   - Raising temperature globally to `T=1.0, top_k=0` (`hmmt26-cf2-on`, halved/halted at `14/15`) bloated tokens **`3.4×`** (`12.6k` vs `3.7k`) and broke deterministic PAL extraction (`#7` burned `72.6k` tokens across `19` calls).
   - Keeping Wave-1/2 PAL crisp (`T=0.25..0.60, top_k=20` = `100%` consensus precision: `20/20`) and triggering an **unanchored `26k` native-sampler `deep_escalate` proof** only when `<2` agreeing PAL scripts exist (plus fixing `_INT_EXPECTED_RE` for `$am+bn$` integer sums and `suspect_zero` re-escalation in `cf3b`) lifted `HMMT Feb 26` to **`26/30 (86.7%)`** (vs `24/30` plain `long off`, at **`4,298` median tokens**, `-64%`) and `AIME 26` to **`28/30 (93.3%)`** at `2,910` median tokens (`-65.6%`).
3. **Router & Hardware Gating (54-prompt Audit -> Gated Default-`direct`):**
   - [`br-router-probe-on.jsonl`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/br-router-probe-on.jsonl) caught that Cortheon's classifier routed **`10/10` non-computable SuperGPQA MCQs to `reason`** (spawning 4 Python PAL workers) and `8/10` `IFBench` format-constrained prompts to multi-agent rewriting (`think`) or `fast`.
   - Adding a default-`direct` route + Stage-0 deterministic guards (`mcq_guard`, `strict_constraint_guard`, `json_schema_extract_guard`, etc.) + a hardware-concurrency gate ([`router-probe-v2`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/br-router-probe-v2-on.jsonl) & [`v4-gated-eval.json`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/v4-gated-eval.json)) achieved **`94/94 (100%)`** live routing accuracy with **`0/44` false escalations** and `0.644s` median gate time.
   - **Why single `direct` beat `solve_direct_consensus` (2-of-3):** On `SuperGPQA-60`, native single `direct` + `L0.5` scored **`38/60 (63.3%)` at `4,013` mean tokens**, whereas 2-of-3 `solve_direct_consensus` scored `37/60 (61.7%)` at `9,771` tokens (`+143%`). We rejected consensus for general `direct` tasks.
4. **`ThinkForge` on Open-Ended Synthesis & Patch `0050`:**
   - `ThinkForge` + `L0.5` hit **`10/10 (100%)`** (`13/13` critical traps, `10/10` quantitatively verified) on `open_ended_bench` vs `8/10` vanilla (`0/10` quantitatively verified).
   - Porting Patch `0050` (`stray_rescue`) rescued `18/18` single-turn stray code/tool emissions (`6/6` runnable ON vs `0/6` OFF, `6/6` bit-identical token hashes when non-stray, `0` false rescues when tools were declared; [`stray-rescue-eval.json`](../results/history/06_hillclimb_engine_and_cortheon_20261130/runs/stray-rescue-eval.json)).

---

## 5. Phase 5: Desktop Confirmation (`D1–D4`), Upstream `v2.6`/`v2.8`, and Spark Adapter Trials (Dec 2–3, 2026)

- **Desktop RTX PRO 4500 (`4.0bpw` EXL3 D1–D4):** Full 4-way (`plain_base -> plain_loopcd -> cortheon_gated_base -> cortheon_gated_loopcd`, `n=336`, `+14.0 pp`, `McNemar p < 0.0001`), D1 coding agents (`16/36 -> 20/36`, `0.829×` wall, `0.711×` tokens), D3 hill-climb configs (`hc_tight_fast` `85/130` at `0.876×` wall vs `hc_loopcd_035` `-6.2 pp` and `hc_v4_c4_parallel` `-5.4 pp`), and D4 `v2.6.0` head-to-head (`79/130`, `0.912×` wall) are reported in [`REPORT.md`](REPORT.md) and [`FAILURES_AND_LESSONS.md`](FAILURES_AND_LESSONS.md).
- **DGX Spark ModelOpt NVFP4 Base & Adapter + Gated Cortheon (`Phase 2D`, [`07_spark_adapter_cortheon_20261203/README.md`](../results/history/07_spark_adapter_cortheon_20261203/README.md)):**
  Across `n=206` tasks per arm (`5` suites, `0` errors) plus paired single-pass controls (`spark1_adapters/` + `spark2_adapters/`, all `8` single-pass adapter/LoopCD arms × `8` suites = `2,896` rows, including the `4`-suite `n=166` paired `*_l05` controls):

  | Arm | `lcb_hard` (`40`) | `aime26` (`30`) | `hmmt_feb26` (`30`) | `ifbench` (`60`) | `macaq_tools` (`46`) | Total (`206`) | vs Matched `*_l05` (`166`) |
  |---|---:|---:|---:|---:|---:|---:|---|
  | `mo_base_cortheon` | `14/40` (`35.0%`) | `26/30` (`86.7%`) | `20/30` (`66.7%`) | `40/60` (`66.7%`) | `44/46` (`95.7%`) | `144/206` (`69.9%`) | `+3.6 pp` (`aime26 +10.0`, `hmmt26 +6.7`, `1.042×` wall) |
  | `mo_prime_cortheon` | `13/40` (`32.5%`) | **`30/30` (`100.0%`)** | **`22/30` (`73.3%`)** | `39/60` (`65.0%`) | **`46/46` (`100.0%`)** | `150/206` (`72.8%`) | `+4.2 pp` (`aime26 +10.0`, `hmmt26 +10.0`, `1.264×` wall) |
  | `mo_pi_prime_cortheon` | **`15/40` (`37.5%`)** | `28/30` (`93.3%`) | `21/30` (`70.0%`) | **`41/60` (`68.3%`)** | **`46/46` (`100.0%`)** | `151/206` (`73.3%`) | `-1.2 pp` (`aime26 0.0`, `hmmt26 -3.3`, `1.263×` wall) |

  - **Base vs `prime-v11` synergy:** Compared directly against `mo_base_cortheon`, `mo_prime_cortheon` lifted **`aime26` by `+13.3 pp`** (`26 -> 30/30`, CI `[3.3, 26.7]`) in **`0.870×` joint wall time**, **`hmmt_feb26` by `+6.7 pp`**, and **`macaq_tools` to `46/46`**, while matching `lcb_hard` (`-2.5 pp`) and `ifbench` (`-1.7 pp`) in **`0.215×` (`~4.6×` faster)** and **`0.498×` (`~2×` faster)** jointly solved wall time (`0.693×` pooled wall time, `0.728×` tokens across all `206` tasks). `mo_pi_prime_cortheon` was fastest overall (`0.609×` pooled wall vs base), while Cortheon yielded diminishing returns on math once `pi-plus-prime` already hit `28/30` / `22/30` in single-pass `LoopCD=0.5`.
  - **Self-router math under-escalation on Base ModelOpt:** Whenever `mo_base_cortheon` escalated to `ReasonForge`, it hit **`12/12 (100.0%)` on `aime26` and `13/16 (81.2%)` on `hmmt_feb26` (`25/28 = 89.3%`)**; however, the self-router left **`32/60` base math prompts (`18/30` `aime26`, `14/30` `hmmt_feb26`) in `direct_default`** (`21/32 = 65.6%`) compared with only `6/60` unescalated on `mo_prime_cortheon` (`49/54 = 90.7%` in `reason`). On single-GPU `lcb_hard`, `hardware_policy_direct_code` kept `39/40` (base) and `40/40` (`prime-v11`, `pi-plus-prime`) items `direct` (`0` fallbacks).

---

## 6. Open Directions (What Has Not Been Tested Yet)

1. **`Cortheon v2.8.0` (`SkillForge` + `CodeForge v9`) on multi-GPU / high-concurrency setups:** On our single RTX PRO 4500 (`C=2` scaling `speedup_c2 = 1.29× < 1.50×`), the hardware gate intentionally keeps un-oracled Python in `direct_code` so `CodeForge v9` stays bypassed ([`FAILURES_AND_LESSONS.md`](FAILURES_AND_LESSONS.md#L69-L77)). Evaluating `v2.8.0` (`main`) with parallel `CodeForge v9` enabled on a multi-GPU / RTX PRO 6000 / fast-parallel endpoint—and enabling `SkillForge` playbook distillation across episodes—remains untested end-to-end.
2. **Multi-seed `LCB v6 hard` confirmation for `hc_tight_fast` & `CF-2-on`:** Our `60/60` RTX PRO 6000 and `D3` coding runs used `1` seed (`temp=1.0`); multi-seed paired evaluation is needed to narrow the `±13 pp` confidence interval against single long CoT.
3. **`LoopCD-Logits` + true `varloop` (`2`- vs `3`-pass):** We tested `varloop` without `LoopCD-Logits` and `LoopCD-Logits` on fixed `3`-pass `Inkling-2-Mini`; combining adaptive `LoopCD-Logits` with tunable loop count requires porting both patches onto the same engine branch.
4. **Fixing self-router math under-escalation on unadapted checkpoints:** On DGX Spark ModelOpt NVFP4 base, `32/60` Olympiad math prompts stayed in `direct_default` (`65.6%`) despite `ReasonForge` hitting `89.3%` (`25/28`) when triggered; lightweight Stage-0 math escalation guards or router calibration for base weights remain an untested easy win.
