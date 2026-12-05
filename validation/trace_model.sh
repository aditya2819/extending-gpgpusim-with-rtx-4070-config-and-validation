#!/bin/bash
# Record Accel-Sim SASS traces of one marked inference step on the real GPU.
#   wsl -d Ubuntu -- bash trace_model.sh <act|smolvla|tdmpc> [extra workload.py args]
# Output: ~/gpusim-work/traces/<model><tag>/traces/{kernelslist.g, kernel-*.tracez}
# Only kernels between cudaProfilerStart/Stop (see workload.py) are traced (ACTIVE_FROM_START=0).
set -e
MODEL=$1; shift
TAG=${TAG:-}
HERE="$(cd "$(dirname "$0")" && pwd)"
A=~/tools/accel-sim-framework
OUT=~/gpusim-work/traces/$MODEL$TAG
rm -rf "$OUT"; mkdir -p "$OUT"
source ~/lerobot-env/bin/activate
export CUDA_INSTALL_PATH=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH

export CUDA_INJECTION64_PATH=$A/util/tracer_nvbit/tracer_tool/tracer_tool.so
export TRACES_FOLDER=$OUT
export ACTIVE_FROM_START=0          # trace only inside cudaProfilerStart/Stop
export NVBIT_INSTRUMENTATION_ENABLED=1
export TOOL_VERBOSE=0
# Spin-wait loops (split-K SGEMM semaphores, found by spinlock/detect.sh): keep 1 iteration per wait
# instead of the hundreds of thousands NVBit's slowdown produces. SPIN=0 disables it.
if [ "${SPIN:-1}" = 1 ]; then
  mkdir -p "$OUT/spinlock_detection"
  cp "$HERE/spinlock/spinlock_instructions.txt" "$OUT/spinlock_detection/"
  export SPINLOCK_HANDLING_MODE=1 SPINLOCK_ITER_TO_KEEP=1
fi
start=$(date +%s)
python "$HERE/workload.py" --model "$MODEL" "$@" 2>&1 | grep -vE "^\s*$|Warning|warn\(" | grep -E "marked step|rror|Traceback|Exception" || true
echo "[$MODEL] tracing took $(( $(date +%s) - start )) s"

unset CUDA_INJECTION64_PATH
$A/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing "$OUT/traces" -j 8 > "$OUT/postprocess.log" 2>&1
rm -f "$OUT"/traces/*.trace.xz     # raw traces; the .tracez files are what Accel-Sim reads
n=$(grep -c "\.tracez" "$OUT/traces/kernelslist.g" || true)
echo "[$MODEL] kernels traced: $n, trace size: $(du -sh "$OUT" | cut -f1)"
