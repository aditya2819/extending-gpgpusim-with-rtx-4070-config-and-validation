#!/bin/bash
# Microbenchmark calibration loop for the SM89_RTX4070_Laptop config.
# Uses Accel-Sim's GPU_Microbenchmark suite (util/tuner, fetched with get_ubench.sh and built for sm_89
# with hw_def/ada_RTX4070_Laptop_hw_def.h, copied from this folder).
#
#   wsl -d Ubuntu -- bash ubench.sh trace   [bench ...]   # NVBit traces -> ~/gpusim-work/ubench/traces/<bench>
#   wsl -d Ubuntu -- bash ubench.sh profile [bench ...]   # Nsight Compute cycles at base clocks -> results/ncu_<bench>.csv
#   wsl -d Ubuntu -- bash ubench.sh sim     [bench ...]   # Accel-Sim at base clocks -> results/sim_<bench>.log
#     OVERLAY="-opt v ..." TAG=_x  ... sim                  # extra options (sweeps) -> results/sim_<bench>_x.log
#   python compare_ubench.py                              # per-kernel sim vs HW table
#
# The latency benchmarks are timed dependent-load chains, so kernel cycles track the latency under test.
# ncu runs with --cache-control none because these benchmarks warm the caches in an earlier kernel.
HERE="$(cd "$(dirname "$0")" && pwd)"
A=~/tools/accel-sim-framework
B=$A/util/tuner/gpu-app-collection-partial/src/cuda/GPU_Microbenchmark/bin
W=~/gpusim-work/ubench
CFG_SRC="$HERE/../../configs/SM89_RTX4070_Laptop"
export CUDA_INSTALL_PATH=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
declare -A ARGS=([l1_lat]="--blocks 1" [shared_lat]="--blocks 1")
# chase, bw = this folder's chase.cu / bw.cu (clean latency / throughput kernels), built next to the
# suite's binaries. The suite's own *_bw benchmarks are far too long to trace, so they are not used.
for k in chase bw; do
  [ "$HERE/$k.cu" -nt "$B/$k" ] && nvcc -O3 -arch=sm_89 -o "$B/$k" "$HERE/$k.cu"
done
DEFAULT="chase bw l1_lat shared_lat l2_lat mem_lat"
stage=$1; shift
mkdir -p "$HERE/results" "$W"

case $stage in
trace)
  for b in ${@:-$DEFAULT}; do
    OUT=$W/traces/$b; rm -rf "$OUT"; mkdir -p "$OUT"
    ( cd "$OUT" && CUDA_INJECTION64_PATH=$A/util/tracer_nvbit/tracer_tool/tracer_tool.so TRACES_FOLDER=$OUT \
        ACTIVE_FROM_START=1 TOOL_VERBOSE=0 "$B/$b" ${ARGS[$b]} > run.log 2>&1 )
    $A/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing "$OUT/traces" -j 8 > "$OUT/postprocess.log" 2>&1
    rm -f "$OUT"/traces/*.trace.xz
    echo "[$b] kernels traced: $(grep -c '\.tracez' "$OUT/traces/kernelslist.g"), size $(du -sh "$OUT" | cut -f1)"
  done ;;
profile)
  for b in ${@:-$DEFAULT}; do
    ( cd "$B" && ncu --clock-control base --cache-control none --csv --page raw \
        --metrics gpc__cycles_elapsed.max,sm__cycles_elapsed.avg.per_second,smsp__inst_executed.sum \
        "./$b" ${ARGS[$b]} 2>/dev/null | grep '^"' > "$HERE/results/ncu_$b.csv" )
    echo "[$b] kernels profiled: $(( $(wc -l < "$HERE/results/ncu_$b.csv") - 2 ))"
  done ;;
sim)
  CFG=$W/cfg; mkdir -p "$CFG"; cp "$CFG_SRC"/* "$CFG/"
  pids=()
  for b in ${@:-$DEFAULT}; do
    T=$W/traces/$b/traces/kernelslist.g; [ -f "$T" ] || { echo "[$b] not traced"; continue; }
    OUT=$W/sim/$b${TAG:-}; rm -rf "$OUT"; mkdir -p "$OUT"; cp "$CFG/accelwattch_sass_sim.xml" "$OUT/"
    ( cd "$OUT" && $A/gpu-simulator/bin/release/accel-sim.out -trace "$T" \
        -config "$CFG/gpgpusim.config" -config "$CFG/trace.config" -config "$CFG/clocks_ncu_base.config" \
        -power_simulation_enabled 0 ${OVERLAY:-} > sim.log 2>&1
      cp sim.log "$HERE/results/sim_$b${TAG:-}.log"; echo "[$b] simulated: $(grep -c '^kernel_name' sim.log) kernels" ) &
    pids+=($!)
  done
  wait "${pids[@]}" ;;
*) echo "usage: ubench.sh trace|profile|sim [bench ...]"; exit 1 ;;
esac
