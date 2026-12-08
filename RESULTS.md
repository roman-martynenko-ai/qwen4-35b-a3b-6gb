# Results

Hardware: laptop, RTX 3060 Laptop 6 GB (SM86), Intel i7-11800H (8C/16T, 12 threads used), 32 GB DDR4, Windows 10.
Model: Qwen4-35B-A3B GSQ-RCO IQ3_XXS (abliterated GGUF, two splits), 128K context, q4_0 K/V cache,
routed MoE experts on CPU (`--n-cpu-moe 41`) except a resident "hot" expert bank on GPU, everything else on GPU.
All numbers are single cold runs: 512 generated tokens after the stated prompt, `llama-server`, same arguments.

## Decode speed

| context (prompt tokens) | unpatched b13045 | QF V7 | worst 64-token window | peak VRAM |
|---|---|---|---|---|
| 2K | 26.94 t/s (prebuilt CUDA) / 34.8-37.6 t/s (same compiler flags) | **42.54 t/s** | 38.1 | 4778 MiB |
| 122K (122,355) | 17.06 t/s | **41.13 t/s** | 37.4 | 5392 MiB |

V7 at 122K = 24.31 ms/token, i.e. decode speed is almost flat from 2K to 122K.
Prefill: ~375 t/s at 122K (TTFT 327 s cold), ~218 t/s at 2K. `--load-mode none` doubled 2K prefill (217 -> 431 t/s)
at the cost of ~19 GB private memory; not used by default.

The 41.13 t/s run used the benchmark profile (`run_server.ps1 -RequestSwitch`). With the interactive profile
(static 760 MiB expert bank, `-ctxcp 4`) a long agent session (40-100K context, many short tool turns) runs at
~31-36 t/s on the same laptop; the gap is mostly the smaller resident bank plus GPU thermal throttling (87 C)
and page-cache pressure when free RAM gets low.

## Quality gate

`tools/tf_gate` teacher-forces 2048 single-token decodes after a 30K-token prefix and compares the full logits
against a reference recorded with f16 K/V cache on the same weights. Gate: top-1 agreement >= 95.166 %, PPL <= 1.90807.

| build | same top-1 | PPL | mean KLD | p99 KLD |
|---|---|---|---|---|
| QF V7 (all V7 flags on) | 95.654 % | 1.87121 | 0.0402 | 0.524 |

The V7 logits file is byte-identical to the previous stage (V6), i.e. the new V7 fusions do not change arithmetic.

## Unit / device probes (V7 build, Windows, RTX 3060 Laptop)

- CUDA device smoke: OK
- `tests/v7/test_qf_request_bank.cpp`, `tests/v4/qf_v4_transition_host_test.cpp`: PASS
- `tests/v7/test_v7_conv_state_match.cpp`: exit 0 (eligible graphs 0, 1, 7)
- `tests/v7/test_v7_conv_state_sm86.cu`: bit-exact, disjoint and in-place
- `tests/v7/replay_event_sm86.cu`: OK
- `tools/verify_switch.py` (request switch on a live server): long bank 568 ms, short bank 210 ms, greedy token IDs
  identical before/after the round trip, no fallback, no shared GPU memory.
- `tests/v7/test_iq_prefetch.cpp` + `run_iq_prefetch_ab.py`: bitwise parity; prefetch slower on this CPU, so it stays off.
