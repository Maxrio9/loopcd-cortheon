# TensorFold Engine Patch Stack (`v5` SM-Aware)

This directory contains the unified `git format-patch` stack targeting TensorFold commit `f69e94bd4` (`tensorfold-v5-sm-aware/`). That commit is on branch `inkling2-mini-sm-aware` of our fork, [Maxrio9/TensorFold](https://github.com/Maxrio9/TensorFold), which is based on [ashhart/TensorFold](https://github.com/ashhart/TensorFold).

The base `f69e94bd4` already includes the adaptive LoopCD-Logits stack (`INKLING_THINK_CLOSE_NOTE`, control-token shielding, skip-ref-head, batched ref+final head, 2-pass online softmax, and vectorized CUDA kernels) that previously lived in `patches/loopcd-logits/`. The standalone `patches/patch-0050-stray-calls/` patch is now included as commit `0005` in this unified series.

## `tensorfold-v5-sm-aware/` (base: `f69e94bd4`)

1. `0001-stack-cherry-pick-Wave-A-B-C-decode-prefill-kernels.patch` — `stack: cherry-pick Wave A/B/C decode & prefill kernels`
2. `0002-prof-add-zero-overhead-TF_INKLING2_PROFILE_ROUND-CUD.patch` — `prof: add zero-overhead TF_INKLING2_PROFILE_ROUND CUDA timer`
3. `0003-exl3-inkling2-SM-aware-split-K-seg_wc-occupancy-__by.patch` — `exl3+inkling2: SM-aware split-K & seg_wc occupancy, __byte_perm, short-expert red_fast`
4. `0004-inkling2-add-opt-in-experimental-decode-MoE-pruning-.patch` — `inkling2: add opt-in experimental decode MoE pruning (default off)`
5. `0005-inkling2-port-Patch-0050-stray-call-rescue-TF_INKLIN.patch` — `inkling2: port Patch 0050 stray-call rescue (TF_INKLING2_STRAY_CALLS)`

## Applying

```bash
git clone https://github.com/Maxrio9/TensorFold.git && cd TensorFold
git checkout f69e94bd4
git am /path/to/loopcd-cortheon/patches/tensorfold-v5-sm-aware/*.patch
```
