# Placeholder: TD-MPC (PushT keypoints)

This policy was trained locally and is not stored in the repository. Recreate it with
`lerobot/train_tdmpc_pusht.sh` (100k steps on `lerobot/pusht_keypoints`). The checkpoint is written to
`~/lerobot-outputs/tdmpc_pusht_keypoints/checkpoints/100000/pretrained_model`, which is where
`validation/workload.py` loads it from.
