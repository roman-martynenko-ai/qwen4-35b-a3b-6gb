# V4 CPU hot-expert trace and offline VRAM starting plan

Included in the combined V4 patch, in ggml-cpu/ggml-cpu.c.
Build the matching CPU DLL. The trace itself makes no weight placement or output
changes; the opt-in stderr trace reads CPU-resident IDs already passed to CPU
MUL_MAT_ID, before optional repack handling. No additional GPU transfer or
synchronization. Check exact startup device/placement/config; the trace only
sees CPU dispatched expert projections and does not cover already GPU-resident
projections or work the backend fuses away. The single-token shape filter
excludes multi-token prefill but can include a singleton prefill tail (do not
use --ubatch-size 1 or chunked one-token prefill for frequency profiling).
Trace performs CPU formatting and I/O inside graph compute, so never use it for
the measured performance pair. Environment is sampled once per fresh process.

1. Collect stderr from a profile matching your eventual batch/placement and
   only the expected model, e.g. in a fresh PowerShell harness session with
   `-EnvSet QF_HOT_ROUTE_TRACE=1`. Use representative code, Russian prose,
   reasoning, and context depths with at least hundreds of real generated
   tokens per condition. Record separately and split prompts for evaluation.
2. Choose hard VRAM budget from **minimum observed free VRAM** in the matched
   OFF run at target context, accounting for other GPU users. Leave explicit
   reserve for actual allocator padding, index maps, scratch and transient KV.
   Example inputs below are illustrative, not a laptop measurement.
3. With Python 3.10+, run:
   ```text
   python plan_hotroute.py trace.log --budget-mib 640 --reserve-mib 256 --config experts.txt
   ```
   Report JSON goes to stdout; optional config uses exact numeric `layer expert`
   lines and refuses overwrite or empty selection. Selection never exceeds
   768 MiB of estimated expert payload, and never exceeds budget minus reserve.
   Runtime must confirm actual bytes or decline; report is not proof of fit.
4. Log weights by canonical tensor name, part, storage type and contiguous slice
   stride/total bytes. The estimate is the sum of actual source tensor slice
   sizes, not CUDA actual allocated bytes. Include only complete bundles of
   separate gate/up/down or fused gate_up/down. Count only down to avoid
   double/triple counting. Incomplete/missing/ambiguous layers are not budgeted.
   Planner picks the better observed hit sum of two deterministic greedies, not
   a proof of optimal packing. Observed route-slot coverage is in-sample, not
   measured cache hit rate, not token-wide hit rate and not a speedup claim.
5. Freeze plan from training prompts. On held-out prompts test actual runtime
   allocated bank/map bytes and found/resident routes. Then run clean paired
   2K/122K performance and teacher-forced quality with trace off, recording
   failures/aborts, peak VRAM and temperature; do not tune on held-out results.

Validation: Python tests cover triple-count avoidance, mixed fused/separate
bundle cost, incomplete coverage, over-budget/empty selection and invalid
evidence. Patch apply checked against actual V3e. No Windows/SM86 execution.
