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
  ubench/                      latency / bandwidth microbenchmarks used to calibrate the config
  spinlock/                    spin-wait loop detection for split-K GEMMs (list used by the tracer)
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
| ACT | 17 | 978,579 | 908,009 | +7.8% | 10.2% | 0.995 |
| TD-MPC | 35 | 710,249 | 665,418 | +6.7% | 7.4% | 0.991 |
| SmolVLA | 75 | 506,974 | 502,620 | +0.9% | 14.3% | 0.925 |

At the config clocks (1605 MHz) the totals are +5.2%, +5.8% and +2.5%.

- cuBLAS SGEMMs are within about ±12% per kernel family, and the bf16 tensor-core GEMM in SmolVLA is within 3%. Elementwise and layer-norm kernels are mostly within ±15%. Reductions run 25-30% too fast.
- The largest remaining per-kernel error is SmolVLA's CUTLASS `Kernel2` (wmma) at +51%, which is why SmolVLA's MAPE is higher than its total error.
- Power: AccelWattch reports 68-113 W per window against 54-120 W measured on the board. The only calibrated AccelWattch model is for Volta, so absolute watts are not calibrated for this GPU.

### Versions

Each version fixes the largest error left by the previous one. They are tagged in git; [CHANGELOG.md](CHANGELOG.md) describes each version's problem, fix and measured effect.

| Version | Fix | ACT | TD-MPC | SmolVLA |
|---|---|---|---|---|
| v1.0 | Initial config (RTX 3070 latencies) | +419% | +253% | +35% |
| v1.1 | Same measurement setup: Nsight Compute keeps caches warm (`--cache-control none`) like the simulator | +447% | +298% | +52% |
| v1.2 | Microbenchmark calibration ([validation/ubench](validation/ubench)): launch overhead, L1 / shared / L2 / DRAM latency, 32 L2 slices, ALU latencies | +494% | +323% | +16.1% |
| v1.3 | Spin-wait loops in split-K GEMMs kept to one iteration in traces ([validation/spinlock](validation/spinlock)), and an L1 replacement livelock fixed (`-gpgpu_l1_cache_write_ratio 0`) | +7.8% | +6.7% | +20.9% |
| v1.4 | Spin loops in SmolVLA's bf16 GEMMs added to the list | +7.8% | +6.7% | **+0.9%** |

v1.1 and v1.2 made ACT and TD-MPC look worse. Once measurements matched and memory timing was correct, nearly all the remaining error was in split-K SGEMMs, which is what led to the spin-loop fix in v1.3.

## Reproducing

Environment used: Windows 11 + WSL2 Ubuntu 24.04, CUDA 12.8, RTX 4070 Laptop (55 W), LeRobot in `~/lerobot-env`, Accel-Sim in `~/tools/accel-sim-framework`.

1. **Simulator.** Clone with submodules (`git clone --recursive`). Build [Accel-Sim](https://github.com/accel-sim/accel-sim-framework) after applying [patches/accel-sim-tracer-and-ada.patch](patches/accel-sim-tracer-and-ada.patch). The patch maps sm_89 binaries onto the Ampere opcode table and adds two NVBit tracer options: region-based tracing, and `TRACE_SKIP_REGEX`, which runs matching kernels uninstrumented. It also fixes a tracer crash when spin-loop handling is on and a kernel is missing from the spin list.
2. **Models.** See [models/README.md](models/README.md).
3. **Pipeline** (from WSL, in `validation/`):
   ```bash
   bash spinlock/detect.sh act       # optional: re-detect spin loops (~1 h per model; list is committed)
   bash trace_all.sh                 # NVBit traces of each window -> ~/gpusim-work/traces
   bash profile_hw.sh                # Nsight Compute, 3 repetitions, base clocks (needs GPU counter access)
   CLOCKS=base bash simulate.sh      # Accel-Sim + AccelWattch at the ncu base clocks
   bash simulate.sh                  # ... or at the config clocks (1605 MHz)
   bash power_hw.sh                  # real board power while replaying each window as a CUDA graph
   python compare.py                 # writes results/summary.md, compare_*.csv, correlation.png
   ```
4. **Microbenchmarks** (optional, in `validation/ubench/`): `bash ubench.sh trace|profile|sim [bench]`, then `python compare_ubench.py`.

## Notes and limitations

- Memory latencies and kernel launch overhead are calibrated with microbenchmarks. Pipeline and functional-unit latencies (`trace.config`) are still the RTX 3070 (Ampere) values; FMA throughput matches hardware within 2%.
- Spin-loop handling keeps one iteration of each wait, so GEMMs whose blocks wait much longer on real hardware can come out slightly too fast.
- `softmax_warp_forward` deadlocks under NVBit, so it is skipped on both the simulator side and the Nsight Compute side.
- Hardware power was measured at boost clocks (~2.5 GHz) because locking clocks needs driver-level changes.
