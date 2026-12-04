# Models

Each folder holds a placeholder (`*PLACEHOLDER.md`) where the weights go, plus the small config and
normalizer files from the original checkpoint. Download the weights before running anything:

```bash
huggingface-cli download lerobot/act_aloha_sim_transfer_cube_human model.safetensors --local-dir models/act_aloha_sim_transfer_cube_human
huggingface-cli download Sa74ll/smolvla_so101_pickandplace       model.safetensors --local-dir models/smolvla_so101_pickandplace
```

TD-MPC is trained locally, see [tdmpc_pusht_keypoints/PLACEHOLDER.md](tdmpc_pusht_keypoints/PLACEHOLDER.md).
