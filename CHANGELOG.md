# Changelog

Each version of the RTX 4070 Laptop config fixes the largest error left by the previous one. Each version is a git tag, so `git checkout v1.2` gives that version's config and scripts.

All errors compare simulated cycles against Nsight Compute hardware cycles for the same window, at the Nsight Compute base clocks (1283 MHz core, 1092 MHz L2) unless stated otherwise.

- **Total error:** (sum of simulated cycles) / (sum of hardware cycles) − 1.
- **MAPE:** the mean absolute per-kernel error.
- **r:** the Pearson correlation of per-kernel cycles.

Only v1.0 and v1.4 commit a full set of simulator logs and results (`validation/results`). The numbers for v1.1–v1.3 are recorded in this file.
## v1.1: Same measurement setup on both sides

**Problem.** By default Nsight Compute flushes every cache before each kernel, so every kernel starts cold. The simulator keeps L1/L2 contents from one kernel to the next, so the two sides were measuring different things.

**Fix.** [validation/profile_hw.sh](validation/profile_hw.sh) profiles with `--cache-control none`, so caches stay warm on hardware too. The clock lock stays at `--clock-control base`, and the hardware profiles were re-measured.

**Result.** Hardware cycles per window dropped by 5–11%:

| Model | v1.0 | v1.1 |
|---|---|---|
| ACT | 955,757 | 908,009 |
| TD-MPC | 748,925 | 665,418 |
| SmolVLA | 564,431 | 502,620 |

Against the same simulation the error therefore grew. At 1605 MHz it is +437% (ACT), +291% (TD-MPC) and +52% (SmolVLA); at base clocks it is +447% / +298% / +52%. The simulator did not change, but from here on both sides measure the same thing. The committed simulator logs and `summary.md` are still v1.0's.

## v1.0: Initial RTX 4070 Laptop config

- Structural parameters come from the GPU itself: 36 SMs, 32 MB L2, 128-bit GDDR6, 1536 threads / 24 CTAs / 64K registers / 100 KB shared per SM.
- Latencies, DRAM timings and ALU timings are copied from Accel-Sim's RTX 3070 (Ampere) config.
- Includes the validation pipeline (NVBit tracing, Accel-Sim + AccelWattch, Nsight Compute, board power) and the tracer patch for sm_89.

**Result.**

| Model | Total error | MAPE | r |
|---|---|---|---|
| ACT | +419% | 254% | 0.84 |
| TD-MPC | +253% | 87% | 0.98 |
| SmolVLA | +35% | 32% | 0.84 |
