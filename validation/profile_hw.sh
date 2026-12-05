#!/bin/bash
# Measure the same one-layer windows on the real RTX 4070 Laptop GPU with Nsight Compute.
#   wsl -d Ubuntu -- bash profile_hw.sh [act tdmpc smolvla]
# Needs GPU performance-counter access (NVIDIA Control Panel > Developer > Manage GPU
# Performance Counters > "Allow access ... to all users"), otherwise ncu fails with ERR_NVGPUCTRPERM.
#
# --profile-from-start off  : only kernels inside cuProfilerStart/Stop (same window as the traces)
# --clock-control base      : ncu's default; locks GPU clocks to base so runs are repeatable.
#                             Cycle counts (gpc__cycles_elapsed.max) are what gets compared, and
#                             the actual SM clock is recorded so times can be related to cycles.
# --cache-control none      : keep caches warm between kernels, as in the simulator (which runs the
#                             window's kernels back to back and never flushes L2). ncu's default
#                             (all) flushes every cache before each kernel.
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/windows.sh"
source ~/lerobot-env/bin/activate
export PATH=/usr/local/cuda/bin:$PATH
METRICS=gpc__cycles_elapsed.max,sm__cycles_elapsed.avg.per_second,gpu__time_duration.sum,smsp__inst_executed.sum,dram__bytes.sum,lts__t_sector_hit_rate.pct
mkdir -p "$HERE/results"
for m in ${@:-act tdmpc smolvla}; do
  for rep in 1 2 3; do
    out="$HERE/results/ncu_${m}_layer_rep${rep}.csv"
    ncu --profile-from-start off --clock-control base --cache-control none --metrics $METRICS --csv --page raw \
        python "$HERE/workload.py" --model "$m" --mark "${WINDOW[$m]}" > "$out.tmp" 2> "$HERE/results/ncu_${m}_layer_rep${rep}.err"
    if grep -q ERR_NVGPUCTRPERM "$out.tmp" "$HERE/results/ncu_${m}_layer_rep${rep}.err"; then
      echo "[$m] ERR_NVGPUCTRPERM: enable GPU performance counter access in the NVIDIA Control Panel"; rm -f "$out.tmp"; exit 1
    fi
    # keep only the CSV part (ncu prints the app's stdout too)
    grep '^"' "$out.tmp" > "$out"; rm -f "$out.tmp"
    echo "[$m] rep $rep: $(( $(wc -l < "$out") - 2 )) kernels profiled -> $(basename "$out")"
  done
done
