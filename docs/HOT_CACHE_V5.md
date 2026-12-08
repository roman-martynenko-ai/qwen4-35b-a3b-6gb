# Larger fixed expert banks (experimental)
Apply `v5_hot_limits.patch` **after** V4. With no plan or no opt-in, the bank remains disabled. A plan with omitted `QF_FIXED_HOT_MIB` keeps the 128 MiB default. Existing 768 MiB V4 runs keep their default 1280 MiB startup reserve. The accepted bank cap is now 16–1434 integer MiB. 1400 MiB is 1.3672 GiB; 1.4 GiB is 1433.6 MiB, so 1433 is the largest integer ceiling that does not exceed it. These are caps on actual GPU bank+map allocations, not the raw expert payload.

## Measured V4 traces; offline estimate only
Each plan is fit to V4's `route_train.log` (six prompts, up to ~27K). No tuning on `route_heldout.log` (four different prompts, max ~11.9K, 490,288 route slots). The 768 plan reproduces V4 reported coverage. Slot and byte coverage are modeled by replaying cache-off IDs; no claim of realized hit rates, fit, speed, or 122K generalization. Each estimated payload cap is runtime cap minus 8 MiB for map/pad reserve, independent of startup device reserve.

| Runtime cap | Raw payload MiB | experts | train slots | held-out slots | held-out raw bytes |
|---:|---:|---:|---:|---:|---:|
| 768 MiB (V4) | 759.48 | 702 | 31.58% | 23.08% | 22.36% |
| 1024 MiB | 1015.84 | 938 | 38.08% | 28.65% | 27.83% |
| 1228 MiB | 1219.93 | 1125 | 42.69% | 32.21% | 31.35% |
| 1400 MiB | 1391.85 | 1283 | 46.26% | 35.42% | 34.50% |
| 1433 MiB | 1424.67 | 1312 | 46.91% | 36.12% | 35.22% |

`python plan_hotroute.py route_train.log --fixed --budget-mib 1400 --reserve-mib 8 --payload-cap-mib 1392 --config hot_1400mib.txt` then `python plan_hotroute.py route_heldout.log --eval-config hot_1400mib.txt`. Each requires the exact same model and placement; config creation refuses overwrite.

## VRAM guard and safe promotion
- Baseline V4 had 4794/6144 MiB measured peak at 122K with 759.48 MiB estimated payload; extrapolate ~718 MiB free at 1400 MiB and ~685 MiB free at 1433 MiB **if the rest stays unchanged**. Not an allocation or safety guarantee; other processes, WDDM paging/shared GPU and graph scratch matter. 1400→1433 buys only ~0.7 points offline and is last priority.
- In a fresh process, try 1024 first, 1228 next, then 1400. Observe matching OFF peak, startup `QF_FIXED_HOT: startup free=...`, positive allocated bytes and experts, plus monitored VRAM/shared VRAM, temperatures, RAM, and CUDA/driver errors during a short and a long run. A cache decline is stock execution, never a measured ON arm.
- Runtime cap = min(requested budget, startup-device-free minus startup reserve), after KV/model allocation and before graph reserve. Keep 1280 MiB reserve first. Only after inspecting matched measurements can an experiment explicitly reduce `QF_FIXED_HOT_RESERVE_MIB` (minimum 640, maximum 6144); a startup value is not a promise about peak headroom. For example, full 1400 with reserve 640 requires at least 2040 MiB available at the startup check. Prefer reverting to tested V4 sizing if evidence is ambiguous.
- Require >640 MiB sampled dedicated VRAM headroom, no new shared-GPU usage or sustained paging, stable thermal/RAM guards, and repeat long/short clean pairs plus c512 and 30K teacher-forced model gates before recommending a larger default. These are conservative test criteria, not automatic runtime monitors; if missed, keep stock or the last validated smaller plan. Set `QF_FIXED_HOT_PLAN` to nothing in a fresh process for the cache-off fallback.
