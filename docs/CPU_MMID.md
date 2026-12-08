# V4 point 3: optional CPU routed-MUL_MAT_ID prepare-barrier bypass

**Do not enable by default.** Safe alternative schedule for a narrow Qwen4Exp decode shape; actual target-machine speed not measured. The cloud synthetic timing was mixed and its median did not improve. Graph and thread-pool dependency/abort barriers remain unchanged.

Apply `v4_mmid_no_prepare_barrier.diff` to the exact V3e base and rebuild the CPU backend and launcher/imports as normal. This only changes `ggml/src/ggml-cpu/ggml-cpu.c`. Use a fresh process with `QF_CPU_MMID_NO_PREP_BARRIER=1`; to inspect dispatch use `QF_CPU_MMID_NO_PREP_BARRIER_TRACE=1` in a separate diagnostic trial.

## Ownership / fallback

The stock internal prepare barrier publishes Q8_K activation block conversion, expert row mapping and per-expert dynamic chunk counters among workers. The alternate algorithm avoids publishing any of those objects. For each one-token expert output, partition [eight routes × output-row stripes of 16] deterministically across workers. A worker can quantize one private F32 input row into an aligned stack Q8_K row and call the **same loaded vec_dot** for each owned output. Never read another worker's scratch/output. Route -1 yields zeros only in the owned stripe, compatible with fixed hotcache's negative cold IDs. Output dependencies and task graph status/abort synchronization use the unchanged outer graph barriers. The upstream quantizer uses independent Q8_K blocks so complete-row private conversion matches stock partial-block conversion.

Eligibility: 256 available experts; 8 one-token routes; F32 contiguous activation of k=512 or 2048, with one broadcast row or eight route rows; output m=512,1024,2048, contiguous; loaded dot uses Q8_K; at least two workers. Reject duplicate active IDs, invalid IDs, scaled/reference calls, forced tiled mode (`GGML_CPU_TILED_MM_FORCE=1`), and all other shapes. Existing CPU extra-buffer backend handling retains priority. Both flags are read during ordinary once-only CPU initialization. Per-worker stack overhead ≤2.3 KiB. This does not replace 13.2 ms of target CPU matmul compute; only one **internal** preparation barrier per eligible op can disappear, not the reported ~2.4 ms outer barriers, which are still needed.

## Evidence / target gate

Rebuilt the actual patched CPU component and linked the production-path fixture against it (checked the loaded SONAME). The host's CPU has AVX-512, but the tested GGML build was AVX2/OpenMP. The owner's `hw/cpuid.txt`/summary show Tiger Lake supports AVX-512, and the project's checkpoint specifically says only the IQ3_S custom AVX-512 kernel was enabled in the native-prof2 engine; the later V3e system banner is truncated and is not re-proof of this per-quant dispatch. Patch adds no ISA flag; it leaves the production dot selected by the CPU build unchanged.

Six-case host executable: Q4_K up, IQ3_S down, IQ3_S with -1 IDs, duplicate IDs, scaled calls, and ref mode; positive trace confirms real down/negative path executes, while duplicate/scaled/ref show no fast dispatch. Explicit forced-tile mode log must remain without fast dispatch. Fixture also reruns with changed IDs and restores them to guard against stale route state. It can dump raw F32 bytes using `QF_CPU_FIXTURE_DUMP`; use binary compare for ON/OFF output parity.

At 8 threads, three alternate-order hot-graph Linux A/B pairs (100 iterations, repeated synthetic weights, AVX2/OpenMP) yielded median up **572→646 µs**, down **677→861 µs**. These shared-host results are not Windows/IQ512 prediction and are a reason to keep it off absent a clear target win. Manual scheduling trades less synchronization for a different memory access pattern, static work ownership and replicated quant work. No end-to-end claim.

Fixture build against CPU libs on Linux:
```
c++ -std=c++17 -O2 -I<repo>/ggml/include test_mmid_barrier.cpp \
  -L<build>/bin -Wl,-rpath,<build>/bin -lggml-cpu -lggml-base -o mmid-barrier
```
For MSVC dynamic builds, put the variant DLL directory on PATH, link `ggml-base.lib` only (not `ggml-cpu.lib`), and set `QF_CPU_FIXTURE_DLL` to the CPU backend DLL if not the default `ggml-cpu.dll`. Fixture resolves the CPU APIs via LoadLibrary/GetProcAddress; `avx512=N` reports loaded backend compile ABI feature, not a specific kernel invocation. Arguments: worker count, repetitions, optional `quick` (skip special cases). `QF_CPU_FIXTURE_CASE=down_iq3s` selects a single case for trace.

On the target machine, run unchanged V3e controls first and then barrier alone with the same 12 threads, placement, model, output lengths and matched host load; at least three interleaved OFF/ON pairs and cool-downs at 12K and 122K. Profile one diagnostic run with the counters; time runs with `QF_PROF=0` and trace off. Verify paired teacher-forced logits/PPL and test hotcache separately with -1 inputs before stacking. Keep it disabled if it does not lower CPU and end-to-end median beyond repeat noise, if P95 regresses, or if there are any bitwise/non-finite correctness failures for this change alone.
