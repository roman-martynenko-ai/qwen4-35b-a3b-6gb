## V7 no-Nsight GDN replay diagnostic

The replay diagnostic is included in the combined V7 diff after V6. Start a fresh one-request server
with QF_V7_GDN_REPLAY_TIMING=1, the established GDN and CUDA graph replay options,
and V5 GDN eager diagnostics OFF. Use a matched 2K prompt, then decode. The
marker is QF7_GDN_REPLAY mode=hot|replay with device, operation index, captured
chunk and number of fused neighboring ops. Capture-launch and eager are not
reported. If no marker appears, inspect that this workload actually captured and
replayed an eligible single-stream CUDA split containing a computed GDN; do not
count the missing measurements as zero.

* split_gpu_us: elapsed from first to last external graph event, across the
complete CUDA graph split replay (all chunks). Inter-chunk enqueue gaps and
other workload interference can contribute; not a sum of active kernel times.
* prefix_mixed_us and suffix_mixed_us: elapsed first graph marker to GDN
dispatch marker and GDN dispatch end marker to last graph marker respectively.
These are exact observed CUDA event intervals for mixed work, not labels for
projection/MUL_MAT-only costs. They are not per-kernel attribution.
* op_gpu_us: elapsed events recorded by two external event record nodes in the
graph executable, around dispatch starting at the first computed GDN node.
A GDN-starting fusion includes its downstream fused neighbors. Earlier fused
operations not starting at that GDN node are not measured by this bracket;
if that first GDN node was entirely skipped by an earlier fusion no trace is
emitted for that split. Multiple GDN nodes are not aggregated. Don't treat
split minus op as per-kernel attribution or as GDN's whole block cost.

Probing changes the diagnostic graph and synchronizes the split tail for up to
2048 logged replays, so throughput and overlap are not comparable to normal
runs. Max 96 timing graph allocations per process, four external timing events and one lifetime fence per owner.
After record budget saturation, keep the external event nodes and asynchronous
tail records until context exit; no further measured replay synchronizations.
The op events outlive all executables that reference them. Tail is recorded at
first instrumented capture-launch too and waited on before normal graph
eviction, so no handle depends on a context's stream destruction order.
Off: no additional CUDA API, synchronization, graph mutation, graph-node scan,
or event allocation. Profiling does not change which stock eager/graph/replay
route is selected. Requires CUDA Runtime >= 11.2 and real NVIDIA backend.
Run a normal A/B with flag off (and no Nsight) for throughput. Confirm identical
tokens or the agreed numeric gate with diagnostics on/off before accepting any
times. For CUDA API smoke on target: nvcc -arch=sm_86 replay_event_sm86.cu -o
replay_event_sm86.exe, then run it. This does not substitute for a genuine model
trace. NVIDIA official API: https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html
