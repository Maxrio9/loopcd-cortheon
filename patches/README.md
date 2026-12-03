# TensorFold Engine Patch Stack (`v5` SM-Aware, NVIDIA CUDA)

This directory contains the unified `git format-patch` series targeting TensorFold base commit [`f69e94bd4`](https://github.com/Maxrio9/TensorFold/commit/f69e94bd45717006d217239dc55adb0ed60ab7b0) (`tensorfold-v5-sm-aware/`) on Linux with **NVIDIA CUDA GPUs** (`sm_86` RTX 30, `sm_89` RTX 40, `sm_120` RTX 50 / RTX PRO Blackwell, `sm_121` DGX Spark).

Both branches are published on our fork [`Maxrio9/TensorFold`](https://github.com/Maxrio9/TensorFold) (based on [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)):
- **`inkling2-mini-decode-hill` (`f69e94bd4`):** LoopCD-Logits base (`INKLING_THINK_CLOSE_NOTE`, control-token shielding, skip-ref-head, batched ref+final head, 2-pass online softmax, lossless `bf16x` target head, exact DFlash2 Block Verification).
- **`inkling2-mini-sm-aware` (`453914542`):** Ready-to-build branch with all 5 patches below already applied on top of `f69e94bd4` (recommended for normal builds — no `git am` step needed).

## `tensorfold-v5-sm-aware/` (base: `f69e94bd4`)

1. `0001-stack-cherry-pick-Wave-A-B-C-decode-prefill-kernels.patch` — `stack: cherry-pick Wave A/B/C decode & prefill kernels`
2. `0002-prof-add-zero-overhead-TF_INKLING2_PROFILE_ROUND-CUD.patch` — `prof: add zero-overhead TF_INKLING2_PROFILE_ROUND CUDA timer`
3. `0003-exl3-inkling2-SM-aware-split-K-seg_wc-occupancy-__by.patch` — `exl3+inkling2: SM-aware split-K & seg_wc occupancy, __byte_perm, short-expert red_fast`
4. `0004-inkling2-add-opt-in-experimental-decode-MoE-pruning-.patch` — `inkling2: add opt-in experimental decode MoE pruning (default off)`
5. `0005-inkling2-port-Patch-0050-stray-call-rescue-TF_INKLIN.patch` — `inkling2: port Patch 0050 stray-call rescue (TF_INKLING2_STRAY_CALLS)` (contributed by professorpalmer / `@CaryPalmerr` via MiaAI-Lab)

## Building directly (recommended)

```bash
git clone -b inkling2-mini-sm-aware https://github.com/Maxrio9/TensorFold.git && cd TensorFold
zig build native -Dsm=120 -Dnvcc="$(command -v nvcc)" -Doptimize=safe
```

*(Or use `-Dsm=86` for RTX 30, `-Dsm=89` for RTX 40, `-Dsm=86,89,120` for multi-card x86_64, or `-Dsm=121 -Dtarget=aarch64-linux-gnu.2.28` for DGX Spark.)*

## Applying manually (audit / custom rebase)

```bash
git clone -b inkling2-mini-decode-hill https://github.com/Maxrio9/TensorFold.git && cd TensorFold
git checkout f69e94bd4
git am /path/to/loopcd-cortheon/patches/tensorfold-v5-sm-aware/*.patch
```
