#!/bin/bash
# Real-GPU board power for each one-layer window (CUDA-graph replay, see power_hw.py).
#   wsl -d Ubuntu -- bash power_hw.sh [act tdmpc smolvla]
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/windows.sh"
source ~/lerobot-env/bin/activate
cd /tmp
for m in ${@:-act tdmpc smolvla}; do
  python "$HERE/power_hw.py" --model "$m" --mark "${WINDOW[$m]}" 2>&1 | grep -vE "Warning|warn\(|^\s*$|USDT"
done
