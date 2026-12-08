# V4 bounded host wait at the V3e overlap seam

Included in the combined V4 patch; do not apply a separate diff. This adds a tiny optional
CUDA device registry entry and a cached scheduler callback, with no backend
ABI changes. Off by default. For a fresh process use:

```powershell
$env:QF_SHARED_EXPERT_OVERLAP = "1"
$env:QF_V4_TRANSITION_POLL = "1"
# Smoke only: check route, then disable both traces for timing.
$env:QF_SHARED_EXPERT_OVERLAP_TRACE = "1"
$env:QF_V4_TRANSITION_TRACE = "1"
```

Only already-armed, single-copy, validated V3e shared-expert prefetch
transitions can use the fast wait. The existing completion event is recorded
after both D2H copies, before the independent shared expert graph launch.
At the adjacent CPU split's first prefetched input the callback calls
`cudaEventQuery` until ready, an 8 µs steady-clock deadline is observed, or
64 queries are issued. The normal `cudaEventSynchronize` is used on timeout
on **the same event**. The other input observes the existing
`qf_overlap_waited` flag, so there remains one completion fence per transition.
Query errors retain CUDA error handling; no CPU consumer runs early.
This gates native NVIDIA SM86 (same Ampere capability predicate as A/B).
An unavailable proc, failed V3 trigger, non-SM86 device, absent or malformed
flag, generic prefetch, and error-cleanup path keep the stock fence.
No device spin, no host mapping, no streams/events added, no new data copy
or pinned allocation, no change to graph capture or allocator. The query
budget bounds polling between calls, not a guarantee about WDDM's own call
latency, OS preemption, or the fallback event wait.

Check that the unchanged V3 overlap diagnostic reports about 40 marked,
armed and CPU-run transitions per decode step before interpreting results.
If fewer are eligible the optimization cannot reach unarmed boundaries.
V3e suppresses the overlap with `GGML_CUDA_GRAPH_OPT=1` and other guards;
do not override them. Per-route transition trace identifies first-query
ready, ready-after-poll and stock-sync-fallback, emitting first four and
powers of two per route. Disable it for meaningful timing.

## Exact-helper CUDA microprobe

From patched tree root, with MSVC x64 CUDA 12.9 command prompt on Windows
(or corresponding Linux setup):

```text
nvcc -O2 -std=c++17 -arch=sm_86 -Iggml/src/ggml-cuda /path/qf_v4_transition_probe.cu -o qf_v4_transition_probe
qf_v4_transition_probe 20
```

Each regime alternates stock/query order over batches of 40 transitions.
`idle_ready` waits on an event already complete before the timer, isolating
API overhead. `D2H_only` makes the same shape of copies as the selected
model boundary: 8192 bytes F32 activation plus 32 bytes I32 IDs to pinned
host storage. `queued_short` / `queued_long` add a fixed, terminating
synthetic GPU predecessor and do not represent a particular model kernel.
Sentinel checks exercise completion visibility. There is no endless device
wait or TDR-dependent synchronization.

- `enqueue_host`: CPU wall time from pre-enqueue to return from event-record;
  for queue regimes this includes launch/copy API calls and any driver work
  they induce. Idle-ready conducts its setup outside this window.
- `wait_host`: CPU wall time from event submission/known readiness to
  fence-return. This is **not pure synchronization overhead** in the
  queued regimes: it contains whatever GPU/transfer/queue latency remains.
- `total_host`: measured wall time for both intervals per sample, not the
  sum of their separately calculated percentiles.
- Instrumented runs add CUDA events for `pre_window_gpu` (stream interval
  before D2H, includes synthetic kernel when enabled) and `copy_window_gpu`
  (stream interval spanning both copy commands; not an isolated copy-engine
  counter). These events alter the sequence slightly. Host and GPU clocks
  differ and overlap, so do not subtract marginal medians to claim an exact
  scheduler-overhead decomposition.
- `sync_api_calls` says which trials called the sync API, not how many
  physically slept. Stock V3 uses `cudaEventDisableTiming` without
  `cudaEventBlockingSync`; stock CUDA may already busy-wait and can beat this
  experiment, particularly if WDDM deferred submission means polling is
  ineffective or if CPU contention increases. Keep uninstrumented results
  separate from instrumented results.

## Verified / release gate

Linux NVIDIA NVCC 12.9 SM86 compiled the modified production CUDA TU; the
production scheduler C++ TU compiled. Probe compiled and linked and reports
CUDA driver unavailable on this host before running any test. Host-only
mock-runtime unit test against the exact wait helper passed: ready, delayed
ready, bounded fallback, error propagation, direct stock. Clean patch apply,
reverse, exact bytes verified on V3e. No actual RTX/WDDM latency, model
correctness run or speed result was measured here. Perform RTX/WDDM probe
and end-to-end token/s, CPU occupancy and CPU/expert validation in identical
A/B conditions. Keep the new switch off if slower, inconclusive, or any
quality gate fails.
