# TensorFold Engine Patch Stacks

These patch stacks add **adaptive LoopCD-Logits** (`think_close` / repetition suppression + thinking budget enforcement) and **Patch 0050 (`TF_INKLING2_STRAY_CALLS`)** stray tool-call rescue onto [TensorFold](https://github.com/ashhart/TensorFold).

## 1. `loopcd-logits/` (9 commits)
- **Base commit:** `353717987` (`tag: inkling2-mini-exl3-v2`)
- **Tip commit:** `8ee246912`
- Apply onto a clean TensorFold tree at base `353717987`:
  ```bash
  git checkout 353717987
  git am patches/loopcd-logits/*.patch
  ```

## 2. `patch-0050-stray-calls/` (1 commit)
- **Base commit:** `f69e94bd4` (`inkling2-mini-decode-hill`)
- **Commit:** `27c01422d` (`inkling2: port Patch 0050 stray-call rescue (TF_INKLING2_STRAY_CALLS)`)
- Apply onto `f69e94bd4` (or cherry-pick / `git am`):
  ```bash
  git checkout f69e94bd4
  git am patches/patch-0050-stray-calls/*.patch
  ```
