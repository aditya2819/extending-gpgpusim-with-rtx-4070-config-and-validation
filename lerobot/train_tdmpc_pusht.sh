#!/bin/bash
# Train LeRobot's TD-MPC (latent world model + MPC planning) offline on PushT keypoints,
# then evaluate every saved checkpoint in the PushT simulator.
# Run from Windows:  wsl -d Ubuntu -- bash "<this file>"
# Env overrides: JOB, STEPS, SAVE_FREQ, EVAL_EPISODES, EVAL_BATCH
# Checkpoints go to ~/lerobot-outputs/$JOB (Linux disk, fast); eval summaries are copied to
# lerobot/results/$JOB/. Re-running resumes training and skips evaluated checkpoints.
#
# Memory note: WSL has ~7 GB RAM. Training is run WITHOUT --env so lerobot-train does not do
# its own in-loop eval (it spawns ~20 async simulator workers and gets OOM-killed). Evaluation
# is done afterwards with synchronous envs in a single process.
set -e
source ~/lerobot-env/bin/activate
export MUJOCO_GL=egl
HERE="$(cd "$(dirname "$0")" && pwd)"
JOB=${JOB:-tdmpc_pusht_keypoints}
STEPS=${STEPS:-100000}
SAVE_FREQ=${SAVE_FREQ:-20000}
EVAL_EPISODES=${EVAL_EPISODES:-50}
# All episodes in one round: with --eval.recording, lerobot-eval 0.7.0 crashes on the second
# round (FileExistsError re-creating recordings/<task>/env_0), so keep EVAL_BATCH == EVAL_EPISODES.
EVAL_BATCH=${EVAL_BATCH:-$EVAL_EPISODES}
OUT="$HOME/lerobot-outputs/$JOB"
FINAL=$(printf "%06d" "$STEPS")

if [ ! -d "$OUT/checkpoints" ]; then
  lerobot-train \
    --policy.type=tdmpc \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --dataset.repo_id=lerobot/pusht_keypoints \
    --batch_size=256 \
    --steps="$STEPS" \
    --save_freq="$SAVE_FREQ" \
    --log_freq=500 \
    --output_dir="$OUT" \
    --job_name="$JOB"
elif [ ! -d "$OUT/checkpoints/$FINAL" ]; then
  CFG="$OUT/checkpoints/last/pretrained_model/train_config.json"
  echo "=== resuming from $(readlink -f "$OUT/checkpoints/last")"
  # Strip any env from the saved config so the resumed run does no in-loop eval.
  python - "$CFG" <<'EOF'
import json, sys
p = sys.argv[1]; c = json.load(open(p))
if c.get("env") is not None:
    c["env"] = None; json.dump(c, open(p, "w"), indent=2); print("removed env from", p)
EOF
  lerobot-train --config_path="$CFG" --resume=true
fi

mkdir -p "$HERE/results/$JOB"
for ck in $(ls -d "$OUT"/checkpoints/[0-9]* | sort); do
  step=$(basename "$ck")
  [ -f "$HERE/results/$JOB/eval_$step.json" ] && continue
  echo "=== evaluating checkpoint $step"
  rm -rf "$OUT/eval_$step"
  # recording=true: keypoint observations have no images, so lerobot-eval's video
  # rendering would fail; recording saves the rollouts as a LeRobot dataset instead.
  lerobot-eval \
    --policy.path="$ck/pretrained_model" \
    --policy.device=cuda \
    --env.type=pusht \
    --env.obs_type=environment_state_agent_pos \
    --eval.n_episodes="$EVAL_EPISODES" \
    --eval.batch_size="$EVAL_BATCH" \
    --eval.use_async_envs=false \
    --eval.recording=true \
    --output_dir="$OUT/eval_$step"
  cp "$OUT/eval_$step/eval_info.json" "$HERE/results/$JOB/eval_$step.json"
done
python - "$HERE/results/$JOB" <<'EOF'
import json, sys, glob, os
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "eval_*.json"))):
    d = json.load(open(f)); o = d.get("overall") or d["per_task"][0]
    if "pc_success" not in o: o = {**o, **o.get("metrics", {})}
    rows.append((os.path.basename(f)[5:-5], o.get("pc_success"), o.get("avg_sum_reward")))
print(f"{'checkpoint':>12} {'success %':>10} {'avg reward':>11}")
for r in rows: print(f"{r[0]:>12} {r[1]!s:>10} {r[2]!s:>11}")
EOF
