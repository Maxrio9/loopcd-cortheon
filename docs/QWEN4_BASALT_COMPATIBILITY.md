# Cortheon <-> Basalt NVFP4 (Qwen4-35B-A3B, Without Harness LoRA) Compatibility & Validation Guide

## 1. Distilled Historical Lessons & Prior Failure Audit

Recovered from prior `loopcd-cortheon` validation audits (`docs/FAILURES_AND_LESSONS.md`, `docs/EXPERIMENTS_AND_DECISIONS.md`, `docs/HOW_WE_GOT_HERE.md`):

1. **Fair Baseline Controls (No Asymmetric Caps):** Do not benchmark Cortheon against a short-capped baseline (`8K` baseline vs `32K+` Cortheon). Pair Cortheon directly against single-call Basalt NVFP4 at `reasoning_effort="xhigh"` and full output ceiling (`45120` code / `57344` math) using a shared `--inference-seed`.
2. **Avoid Known Negative / Low-ROI Passes:**
   - **Prose falsification** (`-16.7 pp` across math runs), **CodeForge Wave-3 repair** (`0/6` saves), **Red-Team overrides** (`0` kills, `3` false overrides), and **2-of-3 direct consensus** (`37/60` at `+143%` tokens) all hurt accuracy/latency; keep `code_hc2=True` (proven `+14/-0, p=0.00012` on LCB hard).
   - **Qwen4 hard code & `lcb_hard` budgets:** Unoracled direct code on Qwen4-35B-A3B needs ~30K+ thinking budget (`32768`/`45120`), while `code_hc2` uses `14000` thinking + `5000` answer room.
   - **Sampler mismatch (`cf2` bloat):** Inkling-2 sampling (`T=1.0, top_p=1.0, top_k=0`) caused `3.4x` token bloat on Qwen family; Qwen3/4 direct & deep calls require `T=0.6, top_p=0.95, top_k=20`.
   - **DGX Spark (GB10) ModelOpt NVFP4 base under-escalation:** Without harness LoRA, base `mo_base_cortheon` left `32/60` hard math items in `direct_default` despite `25/28` (`89%`) accuracy when escalated. The paired harness logs `X-Cortheon-Route`, `X-Cortheon-Gate-Reason`, `confidence`, and `margin` per item to monitor escalation calibration directly.
   - **Never send `</think>` in `stop`:** Basalt handles reasoning end cleanly via `<think>` / `</think>`; stop sequences should only use `<|im_end|>` / `<|endoftext|>`.
   - **Single-GPU LAN topology & grading hygiene:** Localhost AND private-LAN Basalt/llama.cpp hosts must resolve to `single_gpu` (`code_without_oracle_escalate=False`, `code_streams=2`), execute `outer_concurrency=1` with `request_timeout_s=900`, and grade on the main thread (never `SIGALRM` in worker threads).

---

## 2. Basalt NVFP4 + `qwen4-nvfp4-recipes` Compatibility Matrix (No LoRA)

| Surface | Basalt NVFP4 Behavior (`basalt-qwen4/serve/`) | Cortheon Behavior (`Cortheon v2.11.0 + Basalt NVFP4`) | Status |
|---|---|---|---|
| **Effort Spellings** | Accepts `none`, `low`, `medium`, `high`, `xhigh`, `max`. **Gotcha:** `Service.minimal_off()` turns `"minimal"` into `enable_thinking=False` for `Qwen4` (`minimal_effort=False`). | `BASALT_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")` omits `"minimal"`; `>=16384` selects `"xhigh"`. | Fixed |
| **`--answer-room 8192` & `auto`** | `Service.answer_budget()` reserves `8192` (or `min(max(512, max_new//4), max_new//2)` for `auto`) from `max_tokens`, clamping short-capped calls down to as low as `1` token. | `_basalt_min_max_tokens_for_budget()` raises `max_tokens` to prevent clamping; `/props` auto-detects `basalt.answer_room`; `--basalt-answer-room` / `CORTHEON_BASALT_ANSWER_ROOM` overrides unpatched servers. | Fixed |
| **Throughput Scaling Probe** | `reasoning_budget_tokens: 0` opts out of `answer_budget` clamp without turning off thinking (`serve/service.py:329`). | `probe_live_scaling` sends `thinking_budget=0` + Qwen4 sampling on Basalt (`_is_basalt`). | Fixed |
| **Overflow Retry (`--fit-max-tokens`)** | When `--fit-max-tokens` is off, overflow emits `"Send a smaller max_tokens (at most N here)"` (`serve/prompt.py:27`). | `_post_with_fallback` regex matches `at most N (?:reply/completion tokens|here)` and shrinks both `thinking_budget` and `reasoning_budget_tokens`. | Fixed |
| **Router `top_logprobs` & Gate Fallback** | `/v1/models` omits `capabilities`, while `handler.py` supports `logprobs` + `top_logprobs` unconstrained (so Qwen4 can emit `"Reason"`, `"Direct"`, `" direct"`). | `_is_basalt` sets `logprobs=True`; case-insensitive `choices`/`alias` matching; `top_k_lp >= 10`; sticky `_logprobs_rejected`; `require_secondary_confirm` triggers when `margin is None`. | Fixed |
| **`better-evals` `json_fields` Safety** | Prompt asks for JSON objects with exact keys. | `_JSON_EXTRACT_RE` routes multi-field JSON format requests directly so `ReasonForge` (`ANSWER:`/`\\boxed{}`) does not break JSON schema constraints. | Fixed |
| **Sampling (`deep_analytical_escalate` & `code_hc2`)** | Qwen4 NVFP4 without LoRA expects `0.6 / 0.95 / 20`. | Shared `direct_sampling_for_model()` applies `(0.6, 0.95, 20)` for `qwen3`/`qwen4` across direct pass, `deep_analytical_escalate`, and `code_hc2` (`native_sampler=True`). | Fixed |
| **Inline `<think>` & `reasoning_content`** | Returns `reasoning_content` (or compact `r</think>a` when raw). | `split_inline_think()` parses both formats cleanly. | Fixed |
| **LoopCD Separation** | No LoopCD on Basalt Qwen4 NVFP4. | `loopcd_enabled=False` default; `strip_loopcd_fields()` strips `loopcd*` from all upstream & passthrough requests. | Fixed |
| **Short-Prefix Cache Root & Qwen4 Continuation (`--prompt-cache-root 128`)** | `qwen4_encoding.py:210-212` prepends a ~10-tok `system` turn (`Reasoning effort is set to <effort>.`) before client `system`, so `root_boundary()` stops at token `10 < 128`, AND Qwen4 GDN slots (`session_engine.cpp:513`, `slots_share_cells=False`) only reuse idle slots matching `slot_held` (`process.py:1942`). | `caps.prompt_cache = is_basalt`; `ReasonForge` & `CodeForge` call effort-matched `warm_prefix([system, user: PROBLEM], enable_thinking=True, reasoning_effort=..., thinking_budget=0)` and continue `[system, user: PROBLEM, assistant: "Understood.", user: role_card]`; launch Basalt with `--prompt-cache-root 128 --prompt-cache 16`. | Fixed |
| **Single-GPU `c4` & High-Throughput `CodeForge` Unlock** | GB10 scales modestly at `c=2` (`1.16–1.28x`) but strongly at `c=4` (`1.71–1.79x`), while RTX PRO 6000 delivers `c4 >= 550 tok/s` with `c4/c1 < 1.65x`. | `build_parallelism_policy()` unlocks `code_without_oracle_escalate` when `speedup_c2 >= 1.50`, `speedup_c4 >= 1.65`, or `c4_tok_s >= 400.0`, while keeping slower non-scaling cards bypassed. | Fixed |
| **Hardened Long-Prompt Router & `0.60` Threshold** | Dense competitive prompts can trigger `tg=64, end=length` or `0.56–0.79` conf abstentions without LoRA. | Encloses `REQUEST` in `<user_request>...</user_request>`, adds case/length-resilient leading-label extraction + single-token fallback retry, and sets default `gate_min_confidence=0.60`. | Fixed |
| **Recipes Prefix Cache (`start.sh`)** | Some serving launcher scripts pass `--prompt-cache 0` in benchmark mode. | Keep prefix cache **ON** (do NOT pass `--prompt-cache 0`) when running Cortheon parallel/multi-step waves. | Recipe Note |

---

## 3. Optional Unpushed Basalt Server Patch (`patches/basalt-cortheon-compat.patch`)

Cortheon runs cleanly against **unmodified** Basalt when launched with `--basalt-answer-room 8192` (or `CORTHEON_BASALT_ANSWER_ROOM=8192`). Applying [`patches/basalt-cortheon-compat.patch`](../patches/basalt-cortheon-compat.patch) to `basalt-qwen4` additionally provides:

1. Exact `completion_tokens_details.reasoning_tokens` in OpenAI `/v1/chat/completions` `usage` (`serve/api/openai.py`).
2. `answer_room` and `fit_max_tokens` inside `/props` `basalt` metadata (`serve/handler.py`) for automatic client-side `answer_room` discovery.

Verify locally without modifying main checkout:

```bash
git -C /path/to/basalt-qwen4 apply --check /path/to/loopcd-cortheon/patches/basalt-cortheon-compat.patch
```

---

## 4. Turnkey Live GPU Launch Plan (`<= 3h`, Strictly Without Harness LoRA)

### Step 0: Start Basalt NVFP4 on Assigned GPU Host (No LoRA, DFlash2 ON, Prefix Cache ON)

Use a `65536+` context (`131072` on RTX PRO 6000 96GB / DGX Spark; `65536` on RTX 5090 32GB / PRO 4500) and **NO `--prompt-cache 0`**:

```bash
# Example single-GPU launch (adjust --model-dir / --drafter-dir per host):
python -m serve \
  --model /path/to/Qwen4-35B-A3B-NVFP4 \
  --drafter /path/to/Qwen4-35B-A3B-DFlash2 \
  --host 127.0.0.1 --port 8080 \
  --max-context 65536 \
  --max-running 8 \
  --answer-room 8192 \
  --fit-max-tokens \
  --prompt-cache-root 128 \
  --prompt-cache 16
```

### Step 1: Gate-0 Preflight (`~1 min`)

```bash
.venv/bin/python -m bench.run_basalt_qwen4_validation \
  --url http://127.0.0.1:8080/v1 \
  --basalt-answer-room 8192 \
  --inference-seed 42 \
  --preflight-only
```

Confirms `/v1/models`, `/props`, `/metrics?format=prometheus`, `logprobs` router probe, `reasoning_budget_tokens` adherence under `--answer-room 8192`, and `reasoning_budget_tokens=0` opt-out.

### Step 2: Paired A/B Live GPU Sprint (`~105–155 min`, fits `<= 3h`)

Run paired `base_basalt` (single-call `xhigh`, T=0.6/top_p=0.95/top_k=20, no LoRA) vs `cortheon` (`FlashForge`, `loopcd_enabled=False`, `--basalt-answer-room 8192`) at shared `--inference-seed 42`:

```bash
.venv/bin/python -m bench.run_basalt_qwen4_validation \
  --url http://127.0.0.1:8080/v1 \
  --basalt-answer-room 8192 \
  --inference-seed 42 \
  --limit-coding 30 \
  --limit-reasoning 30 \
  --aime26-path /path/to/aime26.jsonl \
  --lcb-path /path/to/lcbh.json \
  --out-dir runs/qwen4_basalt_nolo_v1 \
  --resume
```

*(Omit `--aime26-path` / `--lcb-path` if only running `better-evals` hard coding & reasoning, or auto-detect if placed under `bench/datasets/`.)*

### Runtime Budget Estimate (`Qwen4-35B-A3B` NVFP4 + DFlash2, `~120–180 tok/s`)

| Slice | Items (Paired) | Estimated Wall Time |
|---|---:|---:|
| Gate-0 Preflight + C={1,2,4} scaling probe | 1 + 7 | ~1–2 min |
| `better_evals_coding` (`difficulty=4`, `python_tests`) | 30 x 2 arms | ~20–30 min |
| `better_evals_reasoning` (`difficulty>=3`, `numeric`/`exact`/`json_fields`) | 30 x 2 arms | ~20–30 min |
| `aime26` (full 30 problems) | 30 x 2 arms | ~25–35 min |
| `lcb_hard` (optional 30–60 subset within 3h cap) | 30–60 x 2 arms | ~35–75 min |
| **Total Turnkey Suite** | **90–150 items x 2** | **~101–172 min (<= 3h)** |

### Acceptance Gates

1. `0` HTTP 400/422 rejections from Basalt across router `logprobs`, `reasoning_effort`, and `reasoning_budget_tokens` under `--answer-room 8192`.
2. Non-zero DFlash2 acceptance (`basalt_draft_tokens_accepted_total / basalt_draft_tokens_total`) and non-zero prefix cache hit rate (`basalt_prefix_cache_hit_tokens_total / basalt_prefix_cache_query_tokens_total`) reported cleanly.
3. Paired pass rate, Wilson 95% CI, exact two-sided McNemar `p`, mean wall latency, total/reasoning token ratios, and gate escalation counts written to `runs/qwen4_basalt_nolo_v1/summary.json` and `REPORT.md`.
