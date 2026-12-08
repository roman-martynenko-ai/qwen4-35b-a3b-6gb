# V5 CPU: optional AVX-512 IQ3_S row pairing

Apply v5_iq3s_pair.diff to integrated b13045/V4 and rebuild ggml-cpu. Exact V4 apply-check passed. Enable QF_CPU_IQ3S_PAIR=1 on a fresh process; default off. QF_CPU_IQ3S_PAIR_TRACE=1 reports eligible operators, not executed row pairs or speed. Pair path requires the existing QF_IQ512/AVX512BW/AVX512VNNI custom IQ3_S kernel at build time. AVX2 remains stock; no new ISA-selection logic.

Only one-token, non-reference, unscaled IQ3_S MUL_MAT_ID can pair. Each adjacent output-weight row has separate integer and floating sums; both reuse the same already-quantized activation vector loaded once per 64 bytes. Order of sums, saturation, scales, FMA and scalar reduction remain identical per output. Odd chunk tail uses stock dot. No external barrier changes, weight repack or workspace. V4's separate experimental no-prepare-barrier path returns earlier when enabled, so keep it off for pair A/B. Forced tiled mode remains stock.

IQ3_XXS, IQ2_S and other quant types do not change. Do not enable QF_IQ512_ALL: previous stream experiments found AVX-512 faster on IQ3_S but slower on those other types. The latest V4 CPU fixture itself reports avx512=1 for the loaded module; it does not mean the other IQ formats default to AVX512.

## Evidence and target gate

Built real production ggml-cpu objects/libraries on Linux for AVX2 and AVX512BW/VNNI. Real linked GGML MUL_MAT_ID fixture compared 999,488 raw output bytes OFF/ON at each of 1, 4 and 8 threads, all identical. Includes altered routes on the same graph, negative masks, duplicates, odd output size, prefill/ref/scale and non-IQ3_S. Dedicated traces fired on IQ3_S odd case; prefill/ref/scale/IQ3_XXS/IQ2_S and AVX2 did not arm. No target Windows runtime or uplift claimed.

Linux: c++ -std=c++17 -O2 -I<repo>/ggml/include test_mmid_iq3s_pair.cpp -L<build>/bin -Wl,-rpath,<build>/bin -lggml-cpu -lggml-base -o qf-iq3s-pair
Windows: compile /std:c++17 /EHsc /DGGML_SHARED and link ggml-base.lib only. Fixture resolves CPU DLL symbols at runtime; set QF_CPU_FIXTURE_DLL to the variant if not ggml-cpu.dll. Args: threads, iterations, optional quick (only up/down shapes). Env QF_CPU_FIXTURE_CASE chooses an isolated case; QF_CPU_FIXTURE_DUMP writes raw outputs to compare binary equality.

Run with the same 12-thread V4 target build, model, args, hotcache and attention settings. Pair-only OFF/ON, profiling/trace off for timings, at least 3 alternating pairs at 12K and 122K with matched warmup/load and temperature. Report CPU expert spans, decode wall median/P95 and teacher-forced output comparison; leave it off unless clear target improvement. Many weights are not IQ3_S and their work cannot benefit from this switch.

Cloud exploratory timing (5 alternating pairs × 80 repetitions per shape, same AVX512 library; OFF→ON medians in µs): 1T up 2984→3556, down 3219→3477; 4T up 1394→1261, down 1181→814; 8T up 1263→1090, down 1185→829. Shared-host jitter and interleaved validation load were large (some repetitions varied several-fold), so these are directional only. Do not extrapolate to the owner's laptop or enable by default.
