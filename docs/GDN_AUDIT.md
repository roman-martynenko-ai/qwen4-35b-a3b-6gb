# V7 GDN: live V6 audit and one independent candidate

## V6 results establish routing, not model acceptance

The 2K v6gdn2k diagnostic combined QF_SHARED_EXPERT_OVERLAP=1 and
QF_V5_GDN_POST=1. Nine rate-limited hit records covered submissions
1, 2, 3, 4, 8, 16, 32, 64 and 128, each skip=10, after decode began.
They count host/capture submissions, not graph replays or layers per token.
The only sampled rejects were recurrence-contract during prefill/warmup.
The exact backend fixture gave byte equality for all 16 recurrent steps,
both the output and state (32 pairs). The 30K model gate passed with
GDN_POST **off**, so it cannot clear GDN_POST. The 40.90 t/s diagnostic
has trace and different timing configuration; it cannot establish speedup.

Leave GDN_POST off in the recommended environment. First use two fresh
processes and the same validated 30K / 2048 forced trace, maps, seeds,
bank reserve, QSA, FA and overlap flags. Change only GDN_POST. Check live
GDN hits on a separate smoke run; keep verbose trace off for timing.
Compare to the prior f16-KV truth gate (top-1 floor 95.166%, PPL max 1.90807)
and direct flag-on/off change, including worst-token logprob and KLD.
Only then do matched 2K/122K repeat A/B. Unexplained graph-vs-kernel time
cannot be attributed as a fixed GDN overhead.

## Independent opt-in: QF_V7_GDN_CONV_STATE=1

The V7 CUDA patch folds the decode CONCAT and adjacent CPY that forms the
4-tap convolution frame and advances the 3-tap cache. It writes both
payloads in stock layouts and preserves every 32-bit payload. Subsequent
SSM_CONV, SiLU, Q/K normalization, GDN_POST and recurrent state math
are unchanged. It works independently of GDN_POST, default off. Optional
QF_V7_GDN_CONV_STATE_TRACE=1 prints up to 32 positive host submissions;
replay not counted.

Native NVIDIA SM86 only, one token/sequence, exact [3,8192] F32 history
with model name, one transposed current input, aligned [4,8192] window,
exact strided last-three-of-four view, named cache geometry, and a
following matching same-split SSM_CONV. Both outputs remain materialized.
Source and destination history may be exactly same-address only; each
thread owns all reads and writes for that channel. Other overlaps and
non-local tensors are rejected. Uses V6's complete/disjoint event-region
proof; never skips into a side stream, fork or join. No graph allocation
change or additional buffers.

If all 30 layers qualify, upper bound is 30 fewer launches and
30 × 96 KiB = 2.8125 MiB logical intermediate rereads avoided per token.
These may be served by cache, so this is not measured DRAM savings.
Packed cache stores and recurrent state traffic stay unchanged.
NVCC 12.9 SM86 kernel uses 18 registers, zero spills and zero barriers;
32 CTAs by 256 threads. No measured live hits, fusions, or speed.

## Validation

Production fusion.cu compiled under genuine NVCC 12.9 SM86. The host real
GGML graph fixture passed nine cases: disjoint, exact in-place, extra
window consumer, partial aliases, wrong tail, exported copy, wrong
provenance, foreign SSM_CONV and overlapping output. The exact standalone
device fixture compiled and linked against the production header; cloud GPU
runtime unavailable. The patch applies and reverses cleanly on exact V6.

Run the exact fixture (NVCC SM86, include ggml/src/ggml-cuda), verify model
trace hits, run model quality deltas, then matched same-binary A/B.
GDN_POST and CONV_STATE must be separate ablations. Keep off if live hits,
correctness or gain are not demonstrated.
