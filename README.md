# Qwen4-35B-A3B at 41 t/s with 128K context on a 6 GB laptop GPU

A patch for [llama.cpp](https://github.com/ggml-org/llama.cpp) **b13045** that runs
Qwen4-35B-A3B (IQ3_XXS GGUF) on an **RTX 3060 Laptop 6 GB + 32 GB RAM** at

| context | unpatched b13045 | this patch |
|---|---|---|
| 2K | 26.9 t/s (prebuilt) | **42.5 t/s** |
| 122K | 17.1 t/s | **41.1 t/s** |

with the full **128K context**, q4_0 K/V cache, no lower quantization, and a logits-level quality gate
against an f16-K/V reference (95.65 % same top-1, PPL 1.871). Details: [RESULTS.md](RESULTS.md).

Every new code path is gated by a `QF_*` environment variable (off by default); `run/run_server.ps1` sets the tested combination.

## What the patch does

Decode on this setup is bound by (a) the CPU streaming the routed experts from RAM, (b) a very large number of
small GPU kernels and (c) at long context, attention: Qwen4's attention layers have a built-in indexer that selects
at most ~2K K/V rows per token, but stock b13045 applies that selection as a mask and still scans the whole
128K-row cache. The patch attacks these costs:

- **Sparse decode attention over the indexer's own selection** (`QF_SPARSE_DECODE`, `QF_QSA_GATHER_SCORE`,
  `QF_V5_FA_COMPACT`) - the selected rows are compacted on the GPU and flash attention runs only over them
  (same rows, same scores; the model's top-k selection itself is unchanged). This keeps 122K almost as fast as 2K.
- **Resident "hot" expert bank on the GPU** (`QF_FIXED_HOT_PLAN`, `hot/*.txt`) - the most frequently routed experts
  per layer live in a fixed VRAM bank (760 MiB default, optional 1400 MiB bank for long prompts via a per-request
  switch); the rest stay on the CPU.
- **Fewer, fused kernels and CUDA graph replay** (`QF_V3_FUSIONS`, `QF_CUDA_GRAPH_REPLAY`, `QF_V5_GDN_POST`,
  `QF_V7_GDN_CONV_STATE`) - fusions around the Gated-DeltaNet (linear attention) layers; the V7 GDN fusions give
  byte-identical gate logits with and without them.
- **CPU side** (`QF_CPU_IQ3S_PAIR`, `QF_SHARED_EXPERT_OVERLAP`) - an AVX-512 IQ3_S kernel with adjacent-row pairing
  (same summation order per output) and overlap of GPU work with the routed CPU experts.

Design notes per component are in [docs/](docs/).

## Requirements

- Windows 10/11 x64, NVIDIA Ampere GPU (SM86 build target), 6 GB VRAM or more, 32 GB RAM
- CPU with AVX-512 incl. VBMI and VNNI (Intel Ice Lake / Tiger Lake / Rocket Lake, AMD Zen 4+). The build enables
  these ISA flags (`GGML_NATIVE=OFF`); on AVX2-only CPUs edit the `GGML_AVX512*` settings and `/DQF_IQ512` in `qf_build.py`.
- Visual Studio 2022 Build Tools with MSVC 14.44 + Windows SDK, LLVM clang-cl (OpenMP), Ninja, CMake
- CUDA Toolkit 12.9, Python 3.10+, Git
- Model: [SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF),
  file `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-*.gguf` (based on
  [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)).
  The hot-expert plans in `hot/` were measured on this exact file.

## Build

```bat
git clone https://github.com/ggml-org/llama.cpp llama-b13045
git -C llama-b13045 checkout 330e9e8999127091dbaf64e88a8831b853c6ae54

build.bat --source llama-b13045 --dry-run      :: checks that the patch applies (PATCH_CHECK_OK)
build.bat --source llama-b13045                :: full build into builds\v7-<date>-<id>\
```

`qf_build.py` never touches your checkout: it makes a private shared clone, checks the patch SHA-256, applies
`qf-v7-b13045.patch`, configures CMake/Ninja (CUDA 12.9, SM86, clang-cl OpenMP CPU backend) and writes
`build_manifest.json` with hashes of every produced binary. Run `build.bat --help` for toolchain overrides
(`--vs`, `--cuda`, `--clang-cl`, `--jobs`, ...).

## Run

```powershell
.\run\run_server.ps1 -Bin builds\v7-...\bin -Model D:\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf -Port 8080
```

This starts an OpenAI-compatible `llama-server` with all V7 flags, 128K context and a static 760 MiB hot bank.

- **Chat / agents (default):** static bank + `-ctxcp 4` (context checkpoints), so multi-turn conversations reuse the
  prompt cache of this hybrid (recurrent + attention) model and only prefill the new tokens.
  Add `-ReasoningBudget 6000` to cap thinking per turn for tool-calling agents.
- **Benchmark / single long prompts:** `-RequestSwitch` swaps in the 1400 MiB bank for prompts > 4096 tokens
  (the 41.1 t/s @ 122K number). A swap that cannot get the VRAM is declined and drops the prompt cache, so do not use
  this mode for multi-turn agents.

Thread count: physical cores (or slightly fewer) is best; we use 12 threads on an 8-core/16-thread i7.

## Tests

```bat
:: device smoke + V7 host tests (no model needed)
test.bat --build builds\v7-... --smoke-only
test.bat --build builds\v7-... --host-test tests\v7\test_qf_request_bank.cpp --host-test tests\v4\qf_v4_transition_host_test.cpp
:: GGML module test linked against the exact built ggml libraries
test.bat --build builds\v7-... --module-test tests\v7\test_v7_conv_state_match.cpp
:: CUDA probes compiled against the patched headers
test.bat --build builds\v7-... --cuda-test tests\v7\test_v7_conv_state_sm86.cu --cuda-test tests\v7\replay_event_sm86.cu
```

`tests/v4`-`v6` contain the probes of the earlier components that V7 builds on (fixed-hot plan/graph/bucket,
transition, GDN post fusion, FA compact, top-k contract); they use the same runner.

Live checks against a running server:

- `tools/verify_switch.py --url http://127.0.0.1:8080` - request-bank round trip, greedy token IDs must match.
- `tools/run_pairs.py` - A/B speed pairs with fixed prompts.
- `tools/tf_gate/` - the teacher-forced quality gate (build with `build_tf_gate.bat <build-dir>`):
  record a reference with `-ctk f16 -ctv f16`, then compare the patched run
  (`TF_MODE=record|compare|cmpfiles`, `TF_FILE`, `TF_FILE2`, `TF_PREFIX=30000`, `TF_N=2048`, any long text via `-f`).

## Limits

- Built and measured on one machine (RTX 3060 Laptop 6 GB, i7-11800H, Windows). Other GPUs need their own SM target,
  and the VRAM reserve values may need tuning; watch VRAM and temperature.
- Hot plans are model-file specific.
- Speculative decoding (the model's MTP head) is not used: on 6 GB its draft context costs ~735 MiB of VRAM and was
  slower than plain decode.

## Credits

- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) - the engine this patch modifies (MIT)
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) - GSQ-RCO quantization of Qwen4-35B-A3B
- [SC117](https://huggingface.co/SC117) - the abliterated GGUF used here
- Qwen team - the base model

License: MIT, see [LICENSE](LICENSE).
