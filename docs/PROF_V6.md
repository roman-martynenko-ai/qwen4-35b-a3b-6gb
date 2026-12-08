# V6 replay-side profiling, 2K fixed hot/cold and GDN

The V5 result confirms sampled fixed-hot/cold *eager* markers at 12K (640 matched,
590 transitions 1→2, 253.5 μs median CPU backend call and 152.384 μs median GPU
stream bracket). It did not measure exact overlap in the 2K replay case. V5
per-GDN-family eager brackets are likewise a diagnostic, not true replay times.

## Exact common-clock diagnostic

- Optional CUDA-compilation dependency: NVIDIA NVTX3 header (no link-time
  nvToolsExt library). Ensure nvtx3/nvToolsExt.h is on the CUDA compiler include
  path. The known compile check used NVIDIA/NVTX v3.1.1. Without header the
  executable still builds and reports nvtx_compiled=0 if tracing requested;
  do not infer any exact overlap. This patch adds neither CUDA events nor graph
  nodes, does not alter any graph or scheduler decision, and does not force eager.
- Use the validated fixed expert plan (e.g. hot760 where it genuinely activates),
  exactly the intended BOS/prompt/token count, and QF_V6_NVTX_TIMELINE=1.
  Leave QF_EVENT_PROF_GDN absent/0 (it forces eager if V5 event profiler is on),
  and preferably disable QF_EVENT_PROF/QF_PROF for this trace to avoid unrelated
  perturbation. Preserve QF_CUDA_GRAPH_REPLAY=1 and the tested overlap flags.
  The adjacent GPU and CPU fixed-tagged MUL_MAT_ID splits get one id;
  the fast field is whether scheduler overlap was armed, not time proof.
  Non-adjacent pairs are not mislabeled. A GPU split can include shared work;
  this measures the whole kernel union, not just hot expert arithmetic.
- Use NVIDIA Nsight Systems with graph **node** trace. Representative commands
  (check your installed Nsight profile help), then drive the same 2K benchmark
  request against the profiled process:
  ```
  nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none -o v6_2k llama-server <same arguments>
  nsys export --type=sqlite --output=v6_2k.sqlite v6_2k.nsys-rep
  python nsys_qf6.py v6_2k.sqlite --begin-ms <confirmed-decode-start> --end-ms <confirmed-decode-end>
  ```
  For positive/negative control use the same build and plan with overlap OFF/ON,
  matched prompts, warm CUDA graph replay, same CPU affinity and GPU power
  mode. Mark a known decode window from the request/timeline rather than derive
  it from an arbitrary long prefill split. Select one process (option --pid).
  An ordinary speed comparison must have Nsight/trace **off**.
- The SQLite tool insists on actual graph-node activity, same process/thread
  and a unique runtime graph-launch correlation ID inside the exact GPU NVTX
  submission range. Each paired range must carry its exact matching CPU
  backend call. Explicit graph mode annotations separate hot/ordinary replay
  from capture-launch and only report the former; nonreplay, clipped, missing,
  and ambiguous observations do not become zero-overlap rows. The result is
  the union of observed GPU kernel execution intervals intersected with the
  CPU call's wall interval on the profiler's common clock. This is not
  proof that every CPU worker was on-core; it excludes host-idle holes only
  on the GPU side. It is not a per-op bandwidth or a cross-run speed result.
- GDN family statistics are actual kernel activity in the selected replay
  window, bucketed by captured kernel symbol (fused conv/coeff/post,
  recurrent, stock conv). Aggregate active union and sum are both reported
  because distinct kernels can overlap. No inference of GDN from a generic
  mixed GET_ROWS split. Unrecognized computational stages and kernels are
  not assigned a GDN time budget from mere proximity.

Fallback if Windows Nsight tracing or compiled NVTX is missing: keep V5
QF_EVENT_PROF=1 with QF_EVENT_PROF_GDN=0 and use paired marker-transition
evidence, plus graph mix. That can verify a replay mode and order, but no
custom exact CPU/GPU intersection without a calibrated common clock.
If graph trace exports do not expose authoritatively joined actual nodes,
report “not measured” rather than joining on timestamps alone.

References: NVIDIA Nsight Systems [User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/),
[Post-Collection Analysis Guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/),
[CUDA Graph profiling practices](https://docs.nvidia.com/dl-cuda-graph/latest/troubleshooting/performance-issues.html),
and [NVIDIA NVTX](https://github.com/NVIDIA/NVTX/releases/tag/v3.1.1).

Validation here: incremental patch dry apply, Linux NVCC 12.9.86 SM86 compile
with actual NVTX3 header and C++ scheduler compile, plus synthetic SQLite test
for graph mode, launch correlation, cross-process rejection, kernel interval
union and missing activity. No RTX/WDDM Nsight capture or speed claim here.

### GDN-containing replay split, beyond named kernels
The incremental patch appends ` gdn` to the exact hot/replay dispatch scope only
if its CUDA subgraph contains `GGML_OP_GATED_DELTA_NET`. This graph metadata scan
runs only under the existing NVTX opt-in and is outside CUDA graph capture.
The parser joins the marker through the same graph launch/correlation key;
`gdn_split_other` gives the remaining kernel symbols for those launches only,
grouped by replay mode and device with counts, durations and unions. Their
operation roles are **unknown**; symbols alone do not prove gather, copy, sync,
overlap or which operation dominated. Kernel records outside this split, capture
launches and uncorrelated activity are never used for that breakdown. Named GDN
family timing is a separate output and can include other explicitly traced
replay splits. Zero observed activity / missing symbols are not zero cost.
