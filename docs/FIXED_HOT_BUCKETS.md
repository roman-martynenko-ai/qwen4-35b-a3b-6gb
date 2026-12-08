# V6: fixed-hot decode context buckets

Opt-in: keep the accepted V5 resident bank/plan and select a second **ID map** for
short single-token text graphs:

```bat
set "QF_FIXED_HOT_PLAN=v5\hot_1400mib.txt"
set QF_FIXED_HOT_MIB=1400
set QF_FIXED_HOT_RESERVE_MIB=850
set "QF_FIXED_HOT_SHORT_PLAN=v5\hot760_baseline.txt"
set QF_FIXED_HOT_SHORT_MAX_TOKENS=4096
rem diagnostic only:
set QF_FIXED_HOT_SHORT_TRACE=1
```

Keep the accepted V5 flags and budget that fit your machine for both ON/OFF.
Short is position 0–4095 with the example threshold (logical count 1–4096,
including the current token), not the configured context size or KV padding.
Qwen4Exp uses four IMRoPE coordinates; for pure text this reads its first,
sequence coordinate. One-coordinate text also works. One-sequence singleton
with valid position and the ordinary causal decode graph is required with
bucket mode on. Unsupported/mixed/ambiguous cases use stock experts.
When no short plan is supplied, existing fixed and legacy cache policies are
unchanged. Absolute position is not in the reuse key: only the resolved bucket
and cache identity are. A boundary therefore invalidates topology via the
existing scheduler graph rebuild path, not a special replay or wait primitive.

The paired archived plans have 702 short members and 1,283 resident members
across 40 layers; **all** 702 are present in the long plan. New per-layer GPU/CPU
maps reuse existing long bank slot numbers and preserve the router's original
eight IDs, scores, order, and weighted reduction. One of hot/cold offers each
route, with `-1` for the other, as before. Missing IDs in a custom short plan
stay on CPU, via its deterministic intersection with the resident plan; setup
reports requested, mapped, and missing counts. An invalid optional plan falls
back to stock **for the short bucket**, leaving the long plan. No per-token
weight upload, reallocation, mutation or eviction; the short maps for the
archived plans need approximately 40 KiB on CUDA and 40 KiB on CPU before
alignment and metadata, in addition to the existing bank. GPU map bytes are
included in the normal cache admission check; insufficient total capacity uses
the existing stock fallback.

**What this can and cannot fix.** V5 hardware report: hot1400 reduced 2K
generation from 41.74 to 39.46 t/s versus V4 hot760 (one pair), while at 122K
it rose to 37.95 versus 34.09 t/s. The change here reproduces short **routed
placement membership**, not the old bank's residency footprint or all V4
kernels. The 1.4 GiB bank remains resident even for short requests. If the
regression came from resident pressure or another changed kernel, this does
not prove recovery; separately test a process with only hot760 versus hot1400.
The V5 fixed path already excludes multi-token MoE microbatches; no prefill
op placement or computation is changed here. A one-token prompt tail sent
through the same decode API is indistinguishable from a one-token decode and
may take the bucket, as with the prior singleton fixed-hot path. Do not
attribute V5's single-pair short prompt-rate difference to this policy without
a paired test; 122K pp/TTFT were already essentially flat.

Validation:
1. Run `test_qf_fixed_hot_bucket.cpp` with the patched src/include headers,
   and pass both packaged plans (long first) to assert 702 mapped, zero missing.
   This checks the actual reuse predicate, IMRoPE/stock bucket cases, plan
   parsing bounds, and both maps for every original ID. It is a host test.
2. In a separate fresh process with `QF_FIXED_HOT_SHORT_TRACE=1`, verify the
   actual decode graph emits `mode=short` at ~2K, and `mode=normal` at 122K.
   A trace around 4095/4096 must rebuild when switching; optionally retest
   a fresh sequence at 2K in the same model instance. No dedicated new waits or
   graph replay invalidations are introduced beyond the topology key.
3. Clear trace. Compare V5 long-bank baseline vs V6 with exactly the same
   resident bank and V5 switches, and with the short policy as the only
   difference. Record generation, pp, TTFT, and peak VRAM in 2K/122K pairs.
   Compare stock/reference numerics at short and long points and a boundary,
   since a subset changes whether the existing CPU or existing CUDA kernel
   evaluates a routed expert. No new device numerical/speed result is claimed.

The exact V5 patch applies and round-trips. On this Linux host the three
affected C++ translation units passed syntax compilation, and the hot policy
host test passed. The real Windows/RTX 3060 end-to-end run was not available.
