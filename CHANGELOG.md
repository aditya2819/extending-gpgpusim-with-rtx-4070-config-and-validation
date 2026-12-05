# Changelog

Each version of the RTX 4070 Laptop config fixes the largest error left by the previous one. Each version is a git tag, so `git checkout v1.2` gives that version's config and scripts.

All errors compare simulated cycles against Nsight Compute hardware cycles for the same window, at the Nsight Compute base clocks (1283 MHz core, 1092 MHz L2) unless stated otherwise.

- **Total error:** (sum of simulated cycles) / (sum of hardware cycles) − 1.
- **MAPE:** the mean absolute per-kernel error.
- **r:** the Pearson correlation of per-kernel cycles.

Only v1.0 and v1.4 commit a full set of simulator logs and results (`validation/results`). The numbers for v1.1–v1.3 are recorded in this file.
## v1.2: Microbenchmark calibration

**Problem.** Pipeline, cache and DRAM latencies, the L2 organisation and the ALU latencies were all copied from the RTX 3070 (Ampere) config and never checked against Ada.

**Fix.**
- [validation/ubench/](validation/ubench) runs small kernels on both the GPU (Nsight Compute, base clocks) and the simulator:
  - single-thread pointer chases for L1, shared memory, L2 and DRAM latency;
  - L2 and shared-memory bandwidth kernels and FMA throughput;
  - Accel-Sim's `config_int/fpu/dpu/sfu` latency tests.
- [ubench.sh](validation/ubench/ubench.sh) runs the sweeps and [compare_ubench.py](validation/ubench/compare_ubench.py) tabulates them.
- [profile_detail.sh](validation/profile_detail.sh) collects detailed Nsight Compute counters for the SGEMMs to compare against the simulator. That comparison is what pointed at the spin loops fixed in v1.3.

| Parameter | 3070 value | v1.2 | Microbenchmark: sim vs HW |
|---|---|---|---|
| `-gpgpu_kernel_launch_latency` | 5000 | 2500 | short kernels within 2%. 5000 doubled the fixed overhead, 0 made them 20–35% too fast |
| `-gpgpu_l1_latency` | 39 | 27 | L1 chase 41.3 vs 41.2 cycles/load. The simulator adds ~7 cycles of address arithmetic per hop that the hardware hides |
| `-gpgpu_smem_latency` | 29 | 17 | shared chase 30.4 vs 30.4 cycles/load |
| `-gpgpu_l2_rop_latency` | 187 | 254 | L2 chase 274.2 vs 278.0 cycles/load |
| `-dram_latency` | 254 | 230 | DRAM chase 515.9 vs 514.9 cycles/load |
| L2 slices (`-gpgpu_n_sub_partition_per_mchannel`) | 16 (2 per channel) | 32 (4 per channel, 1 MB each) | 8 MB L2-resident read within 6% of ~650 GB/s. With 16 slices it was 50% too slow |
| `trace.config` INT / FP32 / DP / SFU latency | 2 / 2 / 64 / 21 | 4 / 4 / 54 / 23 | Accel-Sim latency microbenchmarks; FMA throughput +1.5% |

Shared-memory bandwidth is within +0.4%.

**Result.**

| Model | Total error | MAPE | r |
|---|---|---|---|
| ACT | +437% → +494% | 275% → 287% | 0.851 |
| TD-MPC | +291% → +323% | 108% → 91% | 0.977 |
| SmolVLA | +52% → **+16.1%** | 48% → **17.7%** | 0.818 |

(The "before" values are v1.1's, which were measured at 1605 MHz.)
- SmolVLA, which is mostly small elementwise kernels, improved the most.
- Non-GEMM kernel families in all models are now mostly within ±13%.
- ACT and TD-MPC got worse: with memory timing now correct, the SGEMM spin traffic dominated even more (fixed in v1.3).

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
