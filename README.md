# Extending GPGPU-Sim with an RTX 4070 Laptop config and validation

A GPGPU-Sim 4 / Accel-Sim configuration for the **NVIDIA GeForce RTX 4070 Laptop GPU** (AD106, Ada Lovelace, sm_89), validated against the real GPU on robot-learning policy workloads from [LeRobot](https://github.com/huggingface/lerobot). Both timing (cycles per kernel) and power/energy (AccelWattch vs. board power) are compared.

## Repository layout

```
configs/SM89_RTX4070_Laptop/   the simulator config (the main contribution)
  gpgpusim.config              GPU model: 36 SMs, 32 MB L2, 128-bit GDDR6, AccelWattch on
  trace.config                 Accel-Sim trace-mode latencies / functional units
  config_ada_islip.icnt        interconnect
  clocks_ncu_base.config       clock overlay matching Nsight Compute's base-clock lock (1283/1092 MHz)
  accelwattch_sass_sim.xml     AccelWattch power model (Volta-calibrated; see notes)
validation/                    tracing, simulation, profiling and comparison pipeline
  results/                     simulator logs, Nsight Compute CSVs, power measurements, summary.md
lerobot/                       LeRobot evaluation / TD-MPC training scripts and their results
models/                        where the policy checkpoints go (weights are not committed)
patches/                       local patches to Accel-Sim and GPGPU-Sim
gpgpu-sim_distribution/        GPGPU-Sim 4 (git submodule, upstream)
```

## Workloads

One layer ("window") of each policy's inference step is traced and simulated:

| Model | Checkpoint | Window |
|---|---|---|
| ACT | [`lerobot/act_aloha_sim_transfer_cube_human`](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) | `model.encoder.layers.1` |
| TD-MPC | trained here on PushT keypoints, 100k steps (`lerobot/train_tdmpc_pusht.sh`) | one Q-ensemble evaluation during CEM planning |
| SmolVLA | [`Sa74ll/smolvla_so101_pickandplace`](https://huggingface.co/Sa74ll/smolvla_so101_pickandplace) | action-expert layer 8, first denoising step |

Window definitions are in [validation/windows.sh](validation/windows.sh).

## Results (simulated at the Nsight Compute base clocks)

| Model | Kernels | Sim cycles | HW cycles | Total error | Per-kernel MAPE | Pearson r |
|---|---|---|---|---|---|---|
| ACT | 17 | 4,962,857 | 955,757 | +419% | 254% | 0.84 |
| TD-MPC | 35 | 2,646,247 | 748,925 | +253% | 87% | 0.98 |
| SmolVLA | 75 | 761,564 | 564,431 | +35% | 32% | 0.84 |

- Most of the error comes from the narrow-tile cuBLAS SGEMMs (`ampere_sgemm_128x64` / `128x32`), which are overestimated 4-10x. `sgemm_128x128` is within 10%, and elementwise / layer-norm kernels are mostly within ±35%.
- Power: AccelWattch reports 60-67 W per window against 54-120 W measured on the board. 75-85% of the simulated energy is constant, static and idle power. The only calibrated AccelWattch model is for Volta, so absolute watts are not calibrated for this GPU.

Full tables, per-kernel-family breakdown and power components: [validation/results/summary.md](validation/results/summary.md). Plot: [validation/results/correlation.png](validation/results/correlation.png).

## Reproducing

Environment used: Windows 11 + WSL2 Ubuntu 24.04, CUDA 12.8, RTX 4070 Laptop (55 W), LeRobot in `~/lerobot-env`, Accel-Sim in `~/tools/accel-sim-framework`.

1. **Simulator.** Clone with submodules (`git clone --recursive`). Build [Accel-Sim](https://github.com/accel-sim/accel-sim-framework) after applying [patches/accel-sim-tracer-and-ada.patch](patches/accel-sim-tracer-and-ada.patch). The patch maps sm_89 binaries onto the Ampere opcode table and adds two NVBit tracer options: region-based tracing, and `TRACE_SKIP_REGEX`, which runs matching kernels uninstrumented.
2. **Models.** See [models/README.md](models/README.md).
3. **Pipeline** (from WSL, in `validation/`):
   ```bash
   bash trace_all.sh                 # NVBit traces of each window -> ~/gpusim-work/traces
   bash profile_hw.sh                # Nsight Compute, 3 repetitions, base clocks (needs GPU counter access)
   CLOCKS=base bash simulate.sh      # Accel-Sim + AccelWattch at the ncu base clocks
   bash simulate.sh                  # ... or at the config clocks (1605 MHz)
   bash power_hw.sh                  # real board power while replaying each window as a CUDA graph
   python compare.py                 # writes results/summary.md, compare_*.csv, correlation.png
   ```

## Notes and limitations

- Pipeline, cache and DRAM latencies are the RTX 3070 (Ampere) values and have not been calibrated for Ada. That includes `-gpgpu_kernel_launch_latency 5000`, which sets a ~5K-cycle minimum on tiny kernels, and `-gpgpu_l2_rop_latency`.
- `softmax_warp_forward` deadlocks under NVBit, so it is skipped on both the simulator side and the Nsight Compute side.
- Hardware power was measured at boost clocks (~2.5 GHz) because locking clocks needs driver-level changes.
- The ACT run at the 1605 MHz config clocks livelocked at kernel 1323. Those kernels were simulated separately and merged; the base-clock run completed in one piece.
