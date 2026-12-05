#!/bin/bash
# Find spin-wait loops in GEMM kernels with Accel-Sim's NVBit spinlock tool (two passes).
#   wsl -d Ubuntu -- bash spinlock/detect.sh [model] [kernel-launch range]
# Writes spinlock_instructions_<model>.txt and merges all models into spinlock_instructions.txt;
# trace_model.sh copies that into each trace
# folder so the tracer keeps only one iteration of each wait loop (SPINLOCK_HANDLING_MODE=1).
#
# Why: cuBLAS split-K SGEMMs (ampere_sgemm_128x32_tn, 128x64_tn, 64x32_sliced1x4_tn) make one half of
# the CTAs poll a semaphore until the other half finishes. Under NVBit the GPU runs ~1000x slower,
# so the polls are recorded hundreds of thousands of times and the simulator replays all of them as
# L2 traffic to a single line (one hot L2 bank, kernels 4-10x too slow).
# The first inference step contains every kernel, so launches 0-340 are enough (~75 min for ACT).
HERE="$(cd "$(dirname "$0")" && pwd)"
V="$(dirname "$HERE")"
MODEL=${1:-act}; RANGE=${2:-0-340}
source "$V/windows.sh"; source ~/lerobot-env/bin/activate
A=~/tools/accel-sim-framework; OUT=~/gpusim-work/spindetect_$MODEL
rm -rf "$OUT"; mkdir -p "$OUT"
export CUDA_INSTALL_PATH=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
for p in 0 1; do
  start=$(date +%s)
  SPINLOCK_PHASE=$p CUDA_INJECTION64_PATH=$A/util/tracer_nvbit/others/spinlock_tool/spinlock_tool.so \
    TRACES_FOLDER="$OUT" DYNAMIC_KERNEL_RANGE="$RANGE@.*gemm.*" \
    python "$V/workload.py" --model "$MODEL" --mark "${WINDOW[$MODEL]}" > "$OUT/phase$p.log" 2>&1
  echo "[$MODEL] spinlock phase $p exit $? in $(( $(date +%s) - start )) s"
done
cp "$OUT/spinlock_detection/spinlock_instructions.txt" "$HERE/spinlock_instructions_$MODEL.txt"
python3 "$HERE/merge.py"     # union of all models -> spinlock_instructions.txt (what trace_model.sh uses)
