# Experimental V5 fused GDN recurrence + post

Apply `qf_v5_gdn.patch` atop integrated V4. Opt in on a fresh process with
`QF_V5_GDN_POST=1`. Keep V4 fusions enabled separately (`QF_V3_FUSIONS=1`)
for the meaningful V4-to-V5 comparison. `QF_V5_GDN_POST_TRACE=1` reports actual
positive host/capture submissions (not CUDA Graph replay counts); disable it
for profiling. Default off; when the matcher or guards fail V4 routes are
unchanged. No model construction changes or CMake changes.

## Scope and accounted bytes

The supplied 2K and 122K scheduler traces each contain 30 GDN kernels with
the local order `GATED_DELT → snapshot CPY → RMS_NORM → MUL → SIGMOID → MUL`.
That is an archival candidate count, not a validation of allocated pointers
or actual dispatch. Prefill, rollback/pending replay, KDA, non-SM86, extra
live observations, partial aliases, and concurrent-stream spans stay stock.
The route extends the existing direct-cache GDN match and proves local f32
shapes, graph closure, SM86, CUDA residency, and state/activation/cache
aliasing. Same-address state-in/state-out is supported because each unique
state element has one independent owner; shifting the span is rejected.
Neither weight nor z is touched by state writes, and final output cannot
reuse any recurrence input.

One 512-thread CTA processes a head with 8-lane column groups, following
V4's row sum and shuffle order. Its raw attention is kept in shared memory
for the full-head RMS/weight/sigmoid/mul epilogue, then the linear projection
continues as before. The new kernel eliminates one already-fused V4 post
launch and its raw 16-KiB write + 16-KiB read. The 30-layer ceiling is 30
launches and 960 KiB of intermediate traffic per token; not measured
DRAM savings. V4 already folds the snapshot CPY into GDN when matched.
The mandatory F32 state read+write remains 4 MiB per layer (120 MiB per
30 layers per token); this patch does not compress or remove it.

The old recurrence groups 256 CTAs x 128 threads, the experimental variant
32 x 512. Although 32 covers 30 SMs, the resource compile found 80 registers
per thread and 512 B shared per CTA, with zero spills. At that register use
only one CTA can reside per SM on 64-Kreg SM86; one CTA is 16 warps of the
48-warp architectural limit, and the two extra CTAs need another wave.
This occupancy and head synchronization can outweigh the launch savings.
Do not enable this variant unless a real same-machine V4/V5 A/B wins.

## Validation

- V4 LF patch applies and reverses cleanly with exact byte comparison.
- NVIDIA CUDA 12.9 SM86 compiled production `fusion.cu` with the new
  kernel. Real GGML-constructor matcher fixture linked and ran 8 cases,
  including exact in-place and disjoint state, shifted overlaps,
  live raw/state observers, output alias and exported raw result.
- Backend fixture compiled to a warning-clean C++ object; no GPU execution,
  full V5 CUDA library link, or Windows numbers are claimed here.

Run the exact entry-point fixture on your CUDA build. Link
`test_gdn_post_backend.cpp` with the patched `ggml-base` and `ggml-cuda`
libraries and their runtime dependencies. Use two fresh processes:

```text
QF_V3_FUSIONS=1 QF_V5_GDN_POST=0 ./test_gdn_post_backend stock.bin
QF_V3_FUSIONS=1 QF_V5_GDN_POST=1 QF_V5_GDN_POST_TRACE=1 ./test_gdn_post_backend v5.bin
python compare_snapshots.py stock.bin v5.bin
```

The backend fixture runs a 16-step update with exact state alias and
different next-token inputs, checking the full state plus final attention
features each step. Require a V5 trace; silent fallback is not evidence.
The fixture uses a strict byte-comparison gate, intentionally stronger
than a small FP32 tolerance. CUDA compiler contraction/reassociation may
still change bytes, so equal source math is not a passing device result.
Then run the actual model's state/logit gate, PPL, expert ID/greedy tests
and 2K/122K A/B performance. Synthetic graphs do not prove live model
coverage: record actual trace during model decode separately.
