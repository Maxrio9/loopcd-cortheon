![LoopCD-Cortheon](docs/assets/social-preview.png)

# LoopCD-Cortheon

**Get more right answers from a local reasoning model on one GPU, and stop it from burning minutes in silent thinking
loops.**

LoopCD-Cortheon is a tuned stack for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and
other local models. It combines three things: **LoopCD-Logits** decoding, **Gated Cortheon** verification, and
**Patch 0050** stray tool-call rescue. It runs on top of any OpenAI-compatible local server, or natively inside
[TensorFold](https://github.com/ashhart/TensorFold).

## Why tokens per second is the wrong number

Reasoning models can get stuck thinking in circles: re-checking the same step, or never writing the answer. A server
can show a great tokens/second figure while the model spends those tokens going nowhere. What you actually wait for
is the **time until a correct answer**. That is what this stack improves, even though raw decode speed drops a little
(see the trade-off below).

## What you get

All numbers are measured, with paired statistics, in [`docs/REPORT.md`](docs/REPORT.md). Inkling 2 Mini, EXL3
4.0 bpw, on a single 32 GB RTX PRO 4500 unless noted.

> **Agents finish faster.** On Python REPL agent tasks, LoopCD-Logits cut median time from **35.8 s to 18.1 s (49%
> less)** and median tokens from **7,442 to 3,130 (58% fewer)**. Across all 36 multi-turn agent tasks, the pass rate
> rose from **16/36 to 20/36**. On the tasks both runs solved, they finished **17% faster with 29% fewer tokens**,
> and degenerate thinking loops went from **3 to 0**.
>
> **More tasks solved.** Gated Cortheon + LoopCD-Logits raised accuracy across 8 benchmarks from **58.9% to 72.9%**
> (**+14.0 points**, 245/336, 95% CI +9.8 to +18.5, McNemar p < 0.0001):
> - LiveCodeBench hard: 20% → 45%
> - AIME 2026: 76.7% → 93.3%
> - SuperGPQA: 46.7% → 63.3%
>
> **Open-ended work completes.** On 10 open-ended synthesis tasks: **0/10 → 9/10**. That's **4/10 → 9/10** even
> against a plain run given twice the output budget (16K tokens). It also took **38% less median time (80.2 s →
> 50.1 s)** and **52% fewer tokens (16,384 → 7,939)** than that 16K run.
>
> **Stray tool calls are rescued, not lost.** Patch 0050 recovered the stray tool call in **6/6** A/B probes on each of
> two DGX Sparks. The patch only made those turns usable: generation was token-identical with it on and off.
>
> **The trade-off.** Raw decode speed drops about 11–18% at one and sixteen streams with LoopCD-Logits on (11% for
> EXL3 at one stream, up to 18% for NVFP4). Task time still falls on agent loops and open-ended work. Hard competitive coding is slower: about
> **1.9× the wall time** for **more than twice the solved problems (12 → 27 of 60)**.

## How it works

- **LoopCD-Logits.** Inkling runs its middle layers several times per token. LoopCD compares the first pass's
  prediction with the final one, and pushes the output away from the early "first guess" (adaptive strength 0.5).
  The model commits to answers instead of looping.
- **Gated Cortheon.** Each request is routed: easy ones go **direct**, hard math goes to **reason** (several
  parallel attempts that are checked by running Python/SymPy/Z3), code goes to **CodeForge**, and design questions go
  to **think**. A hardware gate uses your GPU's measured (or preset) throughput curve for parallel streams. It only
  spends extra streams where they pay off, so a single GPU isn't flooded.
- **Patch 0050.** Sometimes the model writes a tool call or code block in a place the server doesn't expect. Instead
  of dropping that turn, Patch 0050 turns it back into a usable call. The engine side is a TensorFold patch. The
  client side (`flash_forge/stray_rescue.py`) also protects you on unpatched servers: vLLM, SGLang, llama.cpp,
  Ollama, oMLX.

## Quickstart

### Option A: works today with any local model server

Use this with Ollama, llama.cpp, vLLM, LM Studio or TensorFold.

```sh
# 1. Install
git clone https://github.com/Maxrio9/loopcd-cortheon.git && cd loopcd-cortheon
uv venv .venv && uv pip install --python .venv/bin/python -e .
# (without uv: python3 -m venv .venv && .venv/bin/pip install -e .)

# 2. See it on your own model: a 60-second plain vs Cortheon race
.venv/bin/cortheon showdown --url http://127.0.0.1:8080/v1

# 3. Run the proxy and point your apps at http://127.0.0.1:18652/v1
#    Ollama: http://127.0.0.1:11434/v1 · llama.cpp: http://127.0.0.1:8080/v1 · LM Studio: http://127.0.0.1:1234/v1
.venv/bin/cortheon proxy --upstream http://127.0.0.1:8080/v1 --port 18652

# 4. Optional: add the /cortheon command to Claude Code, Cursor, OpenCode, Codex, OMP and Pi
.venv/bin/cortheon install-commands --harness all
```

The proxy exposes the model `cortheon`, which routes automatically. You can also force a mode: `cortheon:reason`,
`cortheon:code`, `cortheon:think` or `cortheon:fast`. Tool-calling turns from coding agents pass straight through.
Run `.venv/bin/cortheon doctor` to check your sandbox and backend.

LoopCD-Logits itself lives in the inference engine, so Option A gives you Gated Cortheon and client-side stray
rescue. For all three parts, use Option B.

### Option B: full native stack (TensorFold + patches)

Apply the patch stack in [`patches/tensorfold-v5-sm-aware/`](patches/tensorfold-v5-sm-aware) to TensorFold
`f69e94bd4` (branch `inkling2-mini-sm-aware` of our TensorFold fork). That base already contains adaptive
LoopCD-Logits; the stack adds SM-aware kernels and Patch 0050.

```sh
git clone https://github.com/Maxrio9/TensorFold.git && cd TensorFold
git checkout f69e94bd4
git am /path/to/loopcd-cortheon/patches/tensorfold-v5-sm-aware/*.patch
```

Then build TensorFold as its own docs describe. [`patches/README.md`](patches/README.md) lists what each patch does,
and [`GETTING_STARTED.md`](GETTING_STARTED.md) covers serving with Cortheon built in, and connecting coding agents.

## Benchmark summary

| Test | Baseline | LoopCD-Cortheon | Notes |
|---|---:|---:|---|
| 36 multi-turn agent tasks (pass) | 16/36 | 20/36 | +11.1 pp, loops 3 → 0 |
| Python REPL agents (median time / tokens) | 35.8 s / 7,442 | 18.1 s / 3,130 | LoopCD-Logits only |
| 8 benchmarks, 336 items | 198/336 (58.9%) | 245/336 (72.9%) | +14.0 pp, p < 0.0001 |
| LiveCodeBench hard | 12/60 | 27/60 | ~1.9× wall time |
| AIME 2026 | 23/30 | 28/30 | |
| HMMT Feb 2026 | 17/30 | 22/30 | |
| SuperGPQA | 28/60 | 38/60 | |
| Open-ended synthesis | 0/10 (4/10 at 16K) | 9/10 | 50.1 s vs 80.2 s median at 16K |

Full tables, confidence intervals and the configs we tried that did *not* help are in
[`docs/REPORT.md`](docs/REPORT.md) and [`docs/FAILURES_AND_LESSONS.md`](docs/FAILURES_AND_LESSONS.md). Raw receipts
are in [`results/`](results).

## Branches

`main` is the verified default, built on Cortheon v2.4.0. `cortheon-v2.6.0` ports the same layer to upstream Cortheon
v2.6.0. In our head-to-head it scored 79/130 vs 86/130 for `main` (p = 0.09), so it is not the default.

## Repository layout

- [`flash_forge/`](flash_forge) and [`cortheon/`](cortheon): the Cortheon runtime: routing, hardware gating, stray
  rescue, sandboxed verification, proxy and CLI.
- [`patches/`](patches/README.md): the TensorFold patch stack.
- [`scripts/`](scripts): the evaluation runners, plus `analyze_loopcd_cortheon.py`, which rebuilds
  `docs/REPORT.md` from the receipts.
- [`results/`](results): raw JSON/JSONL receipts behind every number above.
- [`tests/`](tests): unit tests (`pytest -q`).

## License and credits

MIT License, see [`LICENSE`](LICENSE).
- The orchestration layer is derived from [ashhart/Cortheon](https://github.com/ashhart/Cortheon). The engine
  patches target our fork of [ashhart/TensorFold](https://github.com/ashhart/TensorFold).
- Patch 0050 (`TF_INKLING2_STRAY_CALLS`) was contributed by professorpalmer
  ([@CaryPalmerr](https://x.com/CaryPalmerr)).
- LoopCD is from *Decoding Looped Transformers Better for (Almost) Free*
  ([arXiv 2610.02185](https://arxiv.org/abs/2610.02185)).
- Inkling 2 Mini is by Thinking Machines.
