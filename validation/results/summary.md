# Accel-Sim (RTX 4070 Laptop config) vs real RTX 4070 Laptop GPU

| Model window | Sim clocks | Kernels | Sim cycles | HW cycles | Total error | Per-kernel MAPE | Pearson r |
|---|---|---|---|---|---|---|---|
| act | config clocks 1605 MHz core/L2 | 17 | 4,880,024 | 955,757 | +410.6% | 254.2% | 0.837 |
| tdmpc | config clocks 1605 MHz core/L2 | 35 | 2,602,570 | 748,925 | +247.5% | 84.9% | 0.980 |
| smolvla | config clocks 1605 MHz core/L2 | 75 | 765,279 | 564,431 | +35.6% | 31.6% | 0.849 |
| act | clocks matched to ncu base lock: 1283 MHz core, 1092 MHz L2 | 17 | 4,962,857 | 955,757 | +419.3% | 254.3% | 0.840 |
| tdmpc | clocks matched to ncu base lock: 1283 MHz core, 1092 MHz L2 | 35 | 2,646,247 | 748,925 | +253.3% | 86.9% | 0.980 |
| smolvla | clocks matched to ncu base lock: 1283 MHz core, 1092 MHz L2 | 75 | 761,564 | 564,431 | +34.9% | 31.6% | 0.843 |

Cycles: simulator `gpu_sim_cycle` per kernel vs Nsight Compute `gpc__cycles_elapsed.max` (mean of 3 repetitions, ncu clock-control base: SM 1.28 GHz, L2 1.09 GHz). Kernels paired in launch order.
Excluded from both sides: kernels matching `softmax_warp_forward` (deadlock under NVBit tracing).

## By kernel family (base-clock simulation)

| Model | Kernel | Count | Sim cycles | HW cycles | Error |
|---|---|---|---|---|---|
| act | `ampere_sgemm_128x64_tn` | 2 | 2,186,537 | 454,922 | +380.6% |
| act | `ampere_sgemm_128x32_tn` | 4 | 2,547,972 | 263,136 | +868.3% |
| act | `ampere_sgemm_128x128_nn` | 1 | 67,330 | 74,050 | -9.1% |
| act | `vectorized_elementwise_kernel` | 5 | 67,431 | 64,765 | +4.1% |
| act | `ampere_sgemm_128x128_tn` | 1 | 42,346 | 41,936 | +1.0% |
| act | `reduce_kernel` | 1 | 16,901 | 25,525 | -33.8% |
| act | `vectorized_layer_norm_kernel` | 2 | 24,284 | 23,078 | +5.2% |
| act | `elementwise_kernel` | 1 | 10,056 | 8,345 | +20.5% |
| smolvla | `vectorized_elementwise_kernel` | 34 | 215,375 | 163,225 | +31.9% |
| smolvla | `elementwise_kernel` | 24 | 163,796 | 145,627 | +12.5% |
| smolvla | `Kernel2` | 5 | 156,492 | 92,533 | +69.1% |
| smolvla | `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 3 | 141,612 | 79,423 | +78.3% |
| smolvla | `ampere_sgemm_128x128_tn` | 1 | 21,803 | 26,661 | -18.2% |
| smolvla | `reduce_kernel` | 2 | 17,059 | 20,586 | -17.1% |
| smolvla | `CatArrayBatchedCopy` | 2 | 23,315 | 20,019 | +16.5% |
| smolvla | `unrolled_elementwise_kernel` | 2 | 11,546 | 10,027 | +15.2% |
| smolvla | `elementwise_kernel_with_index` | 2 | 10,566 | 6,330 | +66.9% |
| tdmpc | `ampere_sgemm_128x64_tn` | 5 | 2,223,723 | 363,042 | +512.5% |
| tdmpc | `ampere_sgemm_32x128_tn` | 5 | 142,315 | 111,991 | +27.1% |
| tdmpc | `vectorized_elementwise_kernel` | 10 | 111,150 | 108,848 | +2.1% |
| tdmpc | `vectorized_layer_norm_kernel` | 5 | 86,845 | 80,261 | +8.2% |
| tdmpc | `gemv2T_kernel_val` | 5 | 52,399 | 62,799 | -16.6% |
| tdmpc | `elementwise_kernel` | 5 | 29,815 | 21,983 | +35.6% |

## Power and energy per window

| Model | Sim avg power (W) | HW avg power (W) | Sim dynamic (W) | HW dynamic (W) | Sim window time (us) | HW window time (us) | Sim energy (uJ) | Sim power x HW time (uJ) | HW energy (uJ) | HW idle (W) | HW SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| act | 67.2 | 120.5 | 10.0 | 111.9 | 3868 | 412 | 259,881 | 55,669 | 49,650 | 8.6 | 2458 |
| tdmpc | 66.3 | 117.0 | 11.5 | 107.9 | 2063 | 284 | 136,802 | 42,148 | 33,282 | 9.1 | 2542 |
| smolvla | 60.2 | 53.6 | 9.0 | 43.2 | 594 | 192 | 35,763 | 26,388 | 10,297 | 10.4 | 2595 |

- Simulated: AccelWattch (SASS-sim mode) on the base-clock run (1283 MHz core). Energy = sum over kernels of kernel average power x simulated kernel time. *Sim power x HW time* re-weights the same per-kernel power by the real kernel durations (Nsight Compute cycles at 1283 MHz), separating power-model error from timing error. Dynamic = total minus AccelWattch constant, static and idle-SM power.
- Hardware: board power from nvidia-smi while the captured window is replayed back to back as a CUDA graph for 15 s (power_hw.py); dynamic = active minus idle board power. Clocks are not locked (boost), so the hardware window runs faster and at higher voltage than the 1283 MHz simulation.
- The replayed graph has the same kernels as the Nsight Compute window plus the softmax kernel the simulator skips; in SmolVLA the 4 device-to-device copies appear as `memcpy32_post` kernels inside a graph.
- AccelWattch has a single calibrated model (Volta V100, 12 nm, 80 SMs); Accel-Sim's Turing/Pascal XMLs are identical copies. Absolute watts are therefore not calibrated for the RTX 4070 Laptop (TSMC 4N, 36 SMs); relative trends and the component breakdown are the meaningful outputs.

### Simulated energy breakdown by component (% of window energy)

| Component | act | tdmpc | smolvla |
|---|---|---|---|
| Constant | 48.1% | 48.7% | 53.7% |
| Static (leakage) | 30.2% | 25.9% | 20.0% |
| Idle SMs | 6.8% | 8.1% | 11.4% |
| Register file | 7.2% | 8.1% | 3.6% |
| Memory controller + DRAM | 1.6% | 1.4% | 3.9% |
| Compute units (INT/FP/SFU/tensor) | 2.9% | 3.7% | 2.8% |
| L1 / shared / caches | 1.3% | 1.9% | 2.8% |
| L2 + interconnect | 1.0% | 1.1% | 1.3% |
| Scheduler + pipeline | 0.9% | 1.0% | 0.6% |

### Reading the power results

- Simulated dynamic power is about 10 W against about 40-110 W measured. Two causes compound: (1) the simulator stretches the same work over 3-9x more time (the SGEMM timing error), which dilutes activity per second; (2) the real GPU ran at ~2.5 GHz boost, where dynamic power is far higher than at 1283 MHz.
- Constant + static + idle-SM power is 75-85% of simulated energy. These are fixed V100 values (~57 W), which is why simulated average power is nearly the same for all three models while the hardware separates SmolVLA (~54 W) clearly from ACT/TD-MPC (~118 W).
- Re-weighting simulated power by the real kernel durations brings ACT and TD-MPC energy within +12% and +27% of the measurement, but this agreement is partly coincidental (high fixed V100 power x low-clock durations vs high dynamic power at boost). SmolVLA stays ~2.6x too high because its window is dominated by short, low-power kernels where the fixed power dominates.
- Among dynamic components the simulator attributes most energy to the register file, then compute units, then memory (DRAM matters most for SmolVLA, whose kernels are small and memory-bound).

## Notes

- Windows: ACT encoder layer 1; TD-MPC one Q-ensemble evaluation (CEM iteration 2, call 7 of `_Qs`); SmolVLA action-expert layer 8, first denoising step (see windows.sh).
- Config: SM89_RTX4070_Laptop (36 SMs, 32 MB L2, 8x16-bit GDDR6 channels); latencies/DRAM timings are Ampere (RTX 3070) values, not calibrated for Ada.
- Simulator deadlock watchdog disabled (-gpgpu_deadlock_detect 0); it does not affect timing.
- ACT at config clocks: the full-window run livelocked in kernel 1323 (FFN sgemm); kernels 1323-1327 were simulated in a separate run (cold L2) and appended. The base-clock ACT run is a single uninterrupted run.
- Narrow-tile cuBLAS SGEMMs (ampere_sgemm_128x32/128x64, few CTAs per SM) are overestimated 2.6-9.8x; the same kernel gives the same cycles on the stock RTX 3070 and A100 configs, so this is an Accel-Sim modelling limit, not the 4070 config. Large-tile sgemm_128x128 is within 10%.
