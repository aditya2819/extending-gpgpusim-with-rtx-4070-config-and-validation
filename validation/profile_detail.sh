#!/bin/bash
# Detailed Nsight Compute counters for the kernels that dominate the timing error (cuBLAS SGEMMs),
# to compare metric by metric with the simulator (occupancy, stalls, caches, instruction mix).
#   wsl -d Ubuntu -- bash profile_detail.sh [act tdmpc smolvla]      KERNELS=<regex> to change the filter
# Writes results/ncu_detail_<model>.csv (one row per kernel and metric, ncu --page details).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/windows.sh"
source ~/lerobot-env/bin/activate
export PATH=/usr/local/cuda/bin:$PATH
KERNELS=${KERNELS:-regex:sgemm}
for m in ${@:-act tdmpc}; do
  out="$HERE/results/ncu_detail_${m}.csv"
  ncu --profile-from-start off --clock-control base --cache-control none --kernel-name "$KERNELS" \
      --section LaunchStats --section Occupancy --section WarpStateStats --section SchedulerStats \
      --section MemoryWorkloadAnalysis_Tables --section ComputeWorkloadAnalysis --section SpeedOfLight \
      --metrics smsp__inst_executed.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,dram__bytes_read.sum,dram__bytes_write.sum,sm__warps_active.avg.per_cycle_active,gpc__cycles_elapsed.max \
      --csv --page details \
      python "$HERE/workload.py" --model "$m" --mark "${WINDOW[$m]}" 2>/dev/null | grep '^"' > "$out"
  echo "[$m] $(cut -d, -f5 "$out" | sort -u | wc -l) kernels with detailed counters -> $(basename "$out")"
done
