# Changelog

Each version of the RTX 4070 Laptop config fixes the largest error left by the previous one. Each version is a git tag, so `git checkout v1.2` gives that version's config and scripts.

All errors compare simulated cycles against Nsight Compute hardware cycles for the same window, at the Nsight Compute base clocks (1283 MHz core, 1092 MHz L2) unless stated otherwise.

- **Total error:** (sum of simulated cycles) / (sum of hardware cycles) − 1.
- **MAPE:** the mean absolute per-kernel error.
- **r:** the Pearson correlation of per-kernel cycles.

Only v1.0 and v1.4 commit a full set of simulator logs and results (`validation/results`). The numbers for v1.1–v1.3 are recorded in this file.
## v1.4: SmolVLA spin loops

**Problem.** SmolVLA was still +20.9%. Almost all of that came from one kernel, `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn`, at 127,464 simulated vs 27,851 hardware cycles (+358%). It is a bf16 split-K GEMM with the same semaphore spin as the SGEMMs fixed in v1.3, but v1.3's spin list only covered kernels found in ACT.

**Fix.**
- Ran [spinlock/detect.sh](validation/spinlock/detect.sh) on SmolVLA over its first inference step (launches 0–3000, two passes of ~65 min each).
- The tracer and the spinlock tool number kernel launches differently. A first attempt using the traced window's launch IDs therefore matched no kernels.
- Two new spin loops were found:

| Kernel | Spin instructions |
|---|---|
| `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 551–553 |
| `ampere_bf16_s1688gemm_bf16_128x128_ldg8_relu_f2f_stages_32x1_tn` | 649–651 |

They were merged into [spinlock_instructions.txt](validation/spinlock/spinlock_instructions.txt), and SmolVLA was re-traced. All three models were then re-simulated at both clock settings, which regenerated every log and [summary.md](validation/results/summary.md).

**Result.** The bf16 GEMM family is now −2.2%.

| Model | Total error | MAPE | r | At 1605 MHz |
|---|---|---|---|---|
| ACT | +7.8% | 10.2% | 0.995 | +5.2% |
| TD-MPC | +6.7% | 7.4% | 0.991 | +5.8% |
| SmolVLA | +20.9% → **+0.9%** | 19.2% → **14.3%** | 0.764 → **0.925** | +2.5% |

**Still open.**
- SmolVLA's CUTLASS `Kernel2` (wmma) kernels are +51%. No spin loop was found in them, so tensor-core timing in `trace.config` is the likely cause.
- `reduce_kernel` is 25–30% too fast.
- AccelWattch power is not calibrated for this GPU: the only calibrated model is for Volta.

## v1.3: Spin-wait loops in split-K GEMMs, L1 livelock fix

**Problem.** After v1.2 almost all of the remaining error was in narrow-tile cuBLAS SGEMMs: ACT `sgemm_128x32_tn` +990% and `128x64_tn` +420%, TD-MPC `128x64_tn` +597%.

These are split-K GEMMs: the K dimension is split across thread blocks, and one group of blocks spins on a global-memory semaphore until the others have written their partial sums.
- Traces are recorded with NVBit, which slows the GPU about 1000×, so every wait runs for hundreds of thousands of iterations and all of them are written to the trace.
- The simulator replays each iteration as a load to the same L2 line. That saturates one L2 bank and makes these kernels 4–10× too slow.

**Fix 1: spin-loop handling.**
- [validation/spinlock/detect.sh](validation/spinlock/detect.sh) runs Accel-Sim's NVBit spinlock tool in two passes over the first inference step, restricted to GEMM kernels. For ACT that is launches 0–340, about 75 min. The tool reports the instructions that repeat with identical results, which are the poll loops.
- [merge.py](validation/spinlock/merge.py) unites the per-model lists into [spinlock_instructions.txt](validation/spinlock/spinlock_instructions.txt).
- [trace_model.sh](validation/trace_model.sh) copies that list into each trace folder and traces with `SPINLOCK_HANDLING_MODE=1 SPINLOCK_ITER_TO_KEEP=1`, so one iteration of each wait is kept. `SPIN=0` turns this off.
- The tracer segfaulted on any kernel missing from the spin list because it dereferenced an empty map entry. This is fixed in [patches/accel-sim-tracer-and-ada.patch](patches/accel-sim-tracer-and-ada.patch).

| Kernel | Spin instructions |
|---|---|
| `ampere_sgemm_128x32_tn` | 498–500 |
| `ampere_sgemm_128x64_tn` | 1016–1018 |
| `ampere_sgemm_64x32_sliced1x4_tn` | 694–696 |

**Fix 2: L1 replacement livelock.** With the spin loops removed, ACT deadlocked in kernel 9, the attention output projection (`sgemm_128x32_tn`). One SM stopped issuing for good. This is also why v1.0–v1.2 had the deadlock watchdog turned off.
- The L1 is write-through (`L:T` in `-gpgpu_cache:dl1`), but GPGPU-Sim still marks lines written by stores as MODIFIED, and nothing ever cleans them.
- The replacement logic evicts a modified line only once at least `-gpgpu_l1_cache_write_ratio` % of the whole L1 is dirty. The value was 25, inherited from the 3070 config.
- When one set of the 4-way L1 filled with such lines while the cache as a whole stayed below 25% dirty, every miss to that set got `RESERVATION_FAIL`. The L1 latency queue stayed full, the memory stage reported a bank conflict every cycle, and the SM deadlocked.
- `-gpgpu_l1_cache_write_ratio 0` lets any line that is not reserved be evicted. A write-through L1 never holds dirty data, so nothing is lost.
- The deadlock watchdog is back on (`-gpgpu_deadlock_detect 1`). The microbenchmarks are unchanged by this fix.

**Result.** All three models now run to completion at both clock settings with the watchdog on. ACT's 1605 MHz run no longer needs to be split and merged. Per-kernel SGEMM errors went from 4–10× down to −8% … +27%.

| Model | Total error | MAPE | r |
|---|---|---|---|
| ACT | +494% → **+7.8%** | 287% → **10.2%** | 0.851 → **0.995** |
| TD-MPC | +323% → **+6.7%** | 91% → **7.4%** | 0.977 → **0.991** |
| SmolVLA | +16.1% → +20.9% | 17.7% → 19.2% | 0.818 → 0.764 |

SmolVLA got slightly worse. Its main error source, a bf16 split-K GEMM, was not in ACT's spin list yet (fixed in v1.4).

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
