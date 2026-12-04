#!/bin/bash
# Simulate traced windows on the RTX 4070 Laptop config with Accel-Sim (GPGPU-Sim 4.x core).
#   wsl -d Ubuntu -- bash simulate.sh [act tdmpc smolvla]              # config clocks (1605 MHz)
#   CLOCKS=base wsl -d Ubuntu -- bash simulate.sh [models]             # ncu base clocks (1283 MHz)
# Reads  ~/gpusim-work/traces/<model>_layer/traces/kernelslist.g
# Writes ~/gpusim-work/sim/<model>_layer<tag>/  and copies into validation/results/:
#   accelsim_<model>_layer<tag>.log, accelwattch_<model>_layer<tag>.log   (tag "" or "_base")
#
# Everything about the simulated GPU lives in the config folder
#   configs/SM89_RTX4070_Laptop/
#     gpgpusim.config         GPU model (+ AccelWattch power on, deadlock watchdog off)
#     config_ada_islip.icnt   interconnect
#     trace.config            Accel-Sim trace-mode latencies / units
#     accelwattch_sass_sim.xml power model (Volta-calibrated, see gpgpusim.config)
#     clocks_ncu_base.config  clock overlay matching Nsight Compute's base-clock lock
HERE="$(cd "$(dirname "$0")" && pwd)"
A=~/tools/accel-sim-framework
SRC="$HERE/../configs/SM89_RTX4070_Laptop"
CFG=$A/gpu-simulator/gpgpu-sim/configs/custom-cfgs/SM89_RTX4070_Laptop   # Accel-Sim's copy
CFG_T=$A/gpu-simulator/configs/custom-cfgs/SM89_RTX4070_Laptop/trace.config
mkdir -p "$CFG" "$(dirname "$CFG_T")"
cp "$SRC"/{gpgpusim.config,config_ada_islip.icnt,accelwattch_sass_sim.xml,clocks_ncu_base.config} "$CFG/"
cp "$SRC/trace.config" "$CFG_T"

CONFIGS=(-config "$CFG/gpgpusim.config" -config "$CFG_T")
case "${CLOCKS:-}" in
  "")   SIM_TAG="" ;;
  base) SIM_TAG="_base"; CONFIGS+=(-config "$CFG/clocks_ncu_base.config") ;;
  *)    echo "CLOCKS must be empty or 'base'"; exit 1 ;;
esac

mkdir -p "$HERE/results"
pids=()
for m in ${@:-act tdmpc smolvla}; do
  T=~/gpusim-work/traces/${m}_layer/traces/kernelslist.g
  [ -f "$T" ] || { echo "[$m] no traces at $T"; continue; }
  OUT=~/gpusim-work/sim/${m}_layer$SIM_TAG; rm -rf "$OUT"; mkdir -p "$OUT"
  cp "$CFG/accelwattch_sass_sim.xml" "$OUT/"      # -accelwattch_xml_file is relative to the run dir
  ( cd "$OUT" && start=$(date +%s) &&
    $A/gpu-simulator/bin/release/accel-sim.out -trace "$T" "${CONFIGS[@]}" > accelsim.log 2>&1;
    echo "[$m$SIM_TAG] simulation exit $? after $(( $(date +%s) - start )) s, kernels simulated: $(grep -c '^kernel_name' accelsim.log)";
    cp accelsim.log "$HERE/results/accelsim_${m}_layer${SIM_TAG}.log"
    [ -f accelwattch_power_report.log ] && cp accelwattch_power_report.log "$HERE/results/accelwattch_${m}_layer${SIM_TAG}.log" ) &
  pids+=($!)
done
wait "${pids[@]}"
