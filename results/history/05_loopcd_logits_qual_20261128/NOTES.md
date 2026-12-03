# Inkling 2 Mini LoopCD-Logits

Use the pass-1 attention-residual source set immediately after layer 17. It consists of block zero (the shared
embedding), the completed B12 block (layer 12's input), and the live partial after layer 17's MLP convolution. Carry
the separate BF16 sources into layers 18–23 and apply the usual learned output query and normalization before the
unembedding. The pass-1 message bank is captured at the boundary before the coda. Pass 2 then restarts from the prelude
with its own completed blocks, and pass 3 feeds the normal coda and drafter taps.

Append six visit cache slots to the layout. Five get their own sliding KV rings and the global visit gets another
plane in each paged pool entry. All six get per-stream convolution, rewind backup and per-row history. Prompt snapshots
carry those planes and convolution state through the same table and lease as the other visits. Stream release returns
its pages and permits reuse of its private slot. This uses the baseline engine's cache precision, paging and lifetime.

Both heads use the normal BF16 rounding and logit softcap before the FP32 contrast. The adaptive top-two margin uses
the whole unguided vocabulary at unit temperature. The full head is required while Logits is enabled.
With exclusions, the last Inkling control token determines whether a row predicts within a thinking block, including
speculative rows. Each round starts with the thinking status of the accepted prefix. Ordinary-token mass is conserved outside
thinking so all control-token logits and unit-temperature probabilities are preserved, following oMLX.
Branches with both positive Logits and an active Hidden weight are refused because the recipe needs the ordinary
pass-3 trajectory. WMAX zero is the off path.

Paper sections 3.1–3.2 and Appendix A
https://arxiv.org/html/2610.02185v1

Ruixiang Zhang's Nov 24–25 thread and follow-up on the independent coda cache
https://x.com/onloglogn/status/2125295749613363374

Reference code reviewed in capy-flash v0.16.5 commit 0bbd5ae and oMLX PR 5640 (both Apache-2.0, as is TensorFold).
The CUDA and Zig implementation uses the existing TensorFold forward and is written independently.
https://github.com/ValerioDolci/capy-flash/commit/0bbd5ae
https://github.com/jundot/omlx/pull/5640

TensorFold's B12 boundary analysis and prior Metal quality observations
https://github.com/ashhart/TensorFold/issues/4948

A verification call provisionally advances both the cache cursor and thinking status through its whole window.
When the engine keeps a shorter prefix, the backend reconstructs thinking status from the pre-window boolean and
retained input tokens. This also covers a fully accepted solo window, where the native host can omit the keep callback.
The original implementation depended on that callback. The first-run receipts preserve its solo/concurrent mismatch.

Teacher fixture sources were frozen before measuring. The code positions use HumanEval+ canonical references, the math
positions use MATH500 worked solutions, and the prose positions use three continuations from Project Gutenberg's
Alice's Adventures in Wonderland, ebook 11. The fixture JSON includes exact token IDs and source item identifiers.
