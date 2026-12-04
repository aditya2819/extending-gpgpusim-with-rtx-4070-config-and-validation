#!/bin/bash
# Run from Windows:  wsl -d Ubuntu -- bash "<this file>"
source ~/lerobot-env/bin/activate
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
python eval_smolvla_offline.py \
  --policy "$HERE/../models/smolvla_so101_pickandplace" \
  --episodes val --batch-size 16 \
  --out "$HERE/results/smolvla_offline_val.json" "$@"
