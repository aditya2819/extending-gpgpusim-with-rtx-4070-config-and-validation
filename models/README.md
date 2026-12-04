# Models

Weights are not committed. Download them into this folder (paths used by `validation/workload.py` and `lerobot/run_smolvla_eval.sh`):

```bash
huggingface-cli download lerobot/act_aloha_sim_transfer_cube_human --local-dir models/act_aloha_sim_transfer_cube_human
huggingface-cli download Sa74ll/smolvla_so101_pickandplace       --local-dir models/smolvla_so101_pickandplace
```

TD-MPC is trained locally with `lerobot/train_tdmpc_pusht.sh` (100k steps on `lerobot/pusht_keypoints`). The checkpoint is read from `~/lerobot-outputs/tdmpc_pusht_keypoints/checkpoints/100000/pretrained_model`.
