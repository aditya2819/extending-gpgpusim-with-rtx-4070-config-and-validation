#!/bin/bash
# Trace the one-layer window of every model (or the models given as arguments).
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/windows.sh"
for m in ${@:-act tdmpc smolvla}; do
  TAG=_layer bash "$HERE/trace_model.sh" "$m" --mark "${WINDOW[$m]}"
done
