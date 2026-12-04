#!/bin/bash
# The one-layer windows traced/profiled for each model (see workload.py --mark).
#   act    : ACT transformer encoder layer 1                         (~18 kernels, ~0.5 ms)
#   tdmpc  : TD-MPC CEM planning iteration 2 - one Q-ensemble evaluation
#            (call 7 of model._Qs)                                    (~68 kernels, ~0.4 ms)
#            (calls 7..12 = 405 kernels / 2.4 ms was ~3 h to trace, so cut to one call)
#   smolvla: SmolVLA action-expert layer 8, first denoising step      (~76 kernels, ~0.2 ms)
E=model.vlm_with_expert.lm_expert.layers.8
# Kernels left out of the trace AND the hardware comparison: PyTorch's softmax_warp_forward
# deadlocks under NVBit instrumentation (GPU spins, no trace records arrive), so it runs
# uninstrumented (tracer patch TRACE_SKIP_REGEX) and compare.py drops it from the ncu side.
export TRACE_SKIP_REGEX="softmax_warp_forward"
declare -A WINDOW=(
  [act]="model.encoder.layers.1"
  [tdmpc]="model._Qs.0:model._Qs.4:7:7"
  [smolvla]="$E.input_layernorm:$E.mlp:1"
)
