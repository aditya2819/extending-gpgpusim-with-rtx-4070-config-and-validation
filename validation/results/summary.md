# Accel-Sim (RTX 4070 Laptop config) vs real RTX 4070 Laptop GPU

| Model window | Sim clocks | Kernels | Sim cycles | HW cycles | Total error | Per-kernel MAPE | Pearson r |
|---|---|---|---|---|---|---|---|
| act | config clocks 1605 MHz core/L2 | 17 | 955,658 | 908,009 | +5.2% | 8.6% | 0.997 |
| tdmpc | config clocks 1605 MHz core/L2 | 35 | 703,775 | 665,418 | +5.8% | 7.5% | 0.993 |
| smolvla | config clocks 1605 MHz core/L2 | 75 | 515,045 | 502,620 | +2.5% | 15.1% | 0.933 |
| act | clocks matched to ncu base lock: 1283 MHz core, 1092 MHz L2 | 17 | 978,579 | 908,009 | +7.8% | 10.2% | 0.995 |
| tdmpc | clocks matched to ncu base lock: 1283 MHz core, 1092 MHz L2 | 35 | 710,249 | 665,418 | +6.7% | 7.4% | 0.991 |
| smolvla | clocks matched to ncu base lock: 1283 MHz core, 1092 MHz L2 | 75 | 506,974 | 502,620 | +0.9% | 14.3% | 0.925 |

Cycles: simulator `gpu_sim_cycle` per kernel vs Nsight Compute `gpc__cycles_elapsed.max` (mean of 3 repetitions, ncu clock-control base: SM 1.28 GHz, L2 1.09 GHz). Kernels paired in launch order.
Excluded from both sides: kernels matching `softmax_warp_forward` (deadlock under NVBit tracing).

## By kernel family (base-clock simulation)

| Model | Kernel | Count | Sim cycles | HW cycles | Error |
|---|---|---|---|---|---|
| act | `ampere_sgemm_128x64_tn` | 2 | 503,933 | 453,443 | +11.1% |
| act | `ampere_sgemm_128x32_tn` | 4 | 290,317 | 262,105 | +10.8% |
| act | `ampere_sgemm_128x128_nn` | 1 | 65,979 | 71,900 | -8.2% |
| act | `ampere_sgemm_128x128_tn` | 1 | 38,875 | 39,936 | -2.7% |
| act | `vectorized_elementwise_kernel` | 5 | 42,708 | 38,935 | +9.7% |
| act | `vectorized_layer_norm_kernel` | 2 | 19,369 | 19,666 | -1.5% |
| act | `reduce_kernel` | 1 | 10,495 | 14,665 | -28.4% |
| act | `elementwise_kernel` | 1 | 6,903 | 7,359 | -6.2% |
| smolvla | `vectorized_elementwise_kernel` | 34 | 128,829 | 137,372 | -6.2% |
| smolvla | `elementwise_kernel` | 24 | 107,704 | 126,907 | -15.1% |
| smolvla | `Kernel2` | 5 | 131,302 | 86,940 | +51.0% |
| smolvla | `ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_stages_64x5_tn` | 3 | 75,572 | 77,251 | -2.2% |
| smolvla | `ampere_sgemm_128x128_tn` | 1 | 19,880 | 22,626 | -12.1% |
| smolvla | `CatArrayBatchedCopy` | 2 | 18,689 | 19,641 | -4.8% |
| smolvla | `reduce_kernel` | 2 | 12,540 | 17,056 | -26.5% |
| smolvla | `unrolled_elementwise_kernel` | 2 | 6,773 | 8,962 | -24.4% |
| smolvla | `elementwise_kernel_with_index` | 2 | 5,685 | 5,865 | -3.1% |
| tdmpc | `ampere_sgemm_128x64_tn` | 5 | 387,610 | 357,505 | +8.4% |
| tdmpc | `ampere_sgemm_32x128_tn` | 5 | 118,389 | 107,925 | +9.7% |
| tdmpc | `vectorized_elementwise_kernel` | 10 | 70,722 | 70,568 | +0.2% |
| tdmpc | `vectorized_layer_norm_kernel` | 5 | 78,124 | 69,821 | +11.9% |
| tdmpc | `gemv2T_kernel_val` | 5 | 37,631 | 39,578 | -4.9% |
| tdmpc | `elementwise_kernel` | 5 | 17,773 | 20,022 | -11.2% |

## Power and energy per window

| Model | Sim avg power (W) | HW avg power (W) | Sim dynamic (W) | HW dynamic (W) | Sim window time (us) | HW window time (us) | Sim energy (uJ) | Sim power x HW time (uJ) | HW energy (uJ) | HW idle (W) | HW SM clock (MHz) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| act | 112.6 | 120.5 | 46.8 | 111.9 | 763 | 412 | 85,871 | 79,570 | 49,650 | 8.6 | 2458 |
| tdmpc | 105.4 | 117.0 | 40.6 | 107.9 | 554 | 284 | 58,342 | 54,425 | 33,282 | 9.1 | 2542 |
| smolvla | 67.7 | 53.6 | 13.2 | 43.2 | 395 | 192 | 26,748 | 25,539 | 10,297 | 10.4 | 2595 |

- Simulated: AccelWattch (SASS-sim mode) on the base-clock run (1283 MHz core). Energy = sum over kernels of kernel average power x simulated kernel time. *Sim power x HW time* re-weights the same per-kernel power by the real kernel durations (Nsight Compute cycles at 1283 MHz), separating power-model error from timing error. Dynamic = total minus AccelWattch constant, static and idle-SM power.
- Hardware: board power from nvidia-smi while the captured window is replayed back to back as a CUDA graph for 15 s (power_hw.py); dynamic = active minus idle board power. Clocks are not locked (boost), so the hardware window runs faster and at higher voltage than the 1283 MHz simulation.
- The replayed graph has the same kernels as the Nsight Compute window plus the softmax kernel the simulator skips; in SmolVLA the 4 device-to-device copies appear as `memcpy32_post` kernels inside a graph.
- AccelWattch has a single calibrated model (Volta V100, 12 nm, 80 SMs); Accel-Sim's Turing/Pascal XMLs are identical copies. Absolute watts are therefore not calibrated for the RTX 4070 Laptop (TSMC 4N, 36 SMs); relative trends and the component breakdown are the meaningful outputs.

### Simulated energy breakdown by component (% of window energy)

| Component | act | tdmpc | smolvla |
|---|---|---|---|
| Constant | 28.7% | 30.7% | 47.8% |
| Static (leakage) | 28.3% | 29.1% | 24.5% |
| Register file | 21.5% | 19.0% | 4.8% |
| Compute units (INT/FP/SFU/tensor) | 8.4% | 8.5% | 3.7% |
| Idle SMs | 1.4% | 1.7% | 8.3% |
| Memory controller + DRAM | 2.9% | 1.9% | 4.8% |
| L1 / shared / caches | 3.9% | 4.4% | 3.8% |
| Scheduler + pipeline | 2.5% | 2.4% | 0.8% |
| L2 + interconnect | 2.5% | 2.4% | 1.7% |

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
