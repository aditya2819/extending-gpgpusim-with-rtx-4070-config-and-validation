"""Offline evaluation of a SmolVLA SO-101 policy on lerobot/svla_so101_pickplace.

No robot or simulator is needed: for every frame of the held-out episodes the policy
predicts an action chunk from the recorded cameras + joint state, and the prediction is
compared with the actions the human demonstrator actually sent.

Metrics
  * step0 within-5%  : first predicted action within 5% of each joint's range of the
                       recorded action (the metric reported on the model card)
  * step0 MAE        : mean absolute error of the first action, in joint units
  * chunk MAE        : MAE over the whole predicted chunk (padding past episode end ignored)
  * latency          : GPU inference time per batch / per sample, peak VRAM

The held-out split reproduces the model author's stratified split
(seed 42, 2 of 10 episodes per cube position).
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

DATASET = "lerobot/svla_so101_pickplace"
RENAME = {
    "observation.images.up": "observation.images.camera1",
    "observation.images.side": "observation.images.camera2",
}
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def stratified_split(seed=42):
    np.random.seed(seed)
    train, val = [], []
    for pos in range(5):
        perm = np.random.permutation(list(range(pos * 10, (pos + 1) * 10)))
        train += perm[:8].tolist()
        val += perm[8:].tolist()
    return sorted(train), sorted(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="local dir or hub id of the SmolVLA checkpoint")
    ap.add_argument("--episodes", default="val", help="'val', 'train', 'all' or comma list")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--frame-stride", type=int, default=1, help="evaluate every Nth frame")
    ap.add_argument("--out", default="results/smolvla_offline.json")
    args = ap.parse_args()

    train_eps, val_eps = stratified_split()
    eps = {"val": val_eps, "train": train_eps, "all": list(range(50))}.get(
        args.episodes, [int(e) for e in args.episodes.split(",")] if args.episodes not in ("val", "train", "all") else None)
    print("episodes:", eps)

    device = "cuda"
    policy = SmolVLAPolicy.from_pretrained(args.policy).to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=args.policy,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": RENAME},
        },
    )

    meta = LeRobotDatasetMetadata(DATASET)
    chunk = policy.config.chunk_size
    ds = LeRobotDataset(
        DATASET,
        episodes=eps,
        delta_timestamps={"action": [i / meta.fps for i in range(chunk)]},
    )
    idx = list(range(0, len(ds), args.frame_stride))
    loader = DataLoader(torch.utils.data.Subset(ds, idx), batch_size=args.batch_size, num_workers=4)

    a_min = torch.tensor(meta.stats["action"]["min"]).float()
    a_max = torch.tensor(meta.stats["action"]["max"]).float()
    tol = (a_max - a_min) * 0.05

    within, err0, chunk_err, chunk_cnt, times = [], [], torch.zeros(6), torch.zeros(6), []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for i, raw in enumerate(loader):
            gt = raw["action"].float()                      # (B, T, 6) raw joint units
            pad = raw["action_is_pad"].bool()                # (B, T)
            batch = pre({k: v for k, v in raw.items() if k not in ("action", "action_is_pad")})
            torch.cuda.synchronize(); t0 = time.perf_counter()
            pred = policy.predict_action_chunk(batch)       # (B, T, 6) normalized
            torch.cuda.synchronize(); times.append((time.perf_counter() - t0, gt.shape[0]))
            pred = post(pred).float().cpu()                  # unnormalize -> raw units
            e = (pred - gt).abs()
            within.append(e[:, 0] <= tol)
            err0.append(e[:, 0])
            valid = (~pad).unsqueeze(-1).float()
            chunk_err += (e * valid).sum((0, 1)); chunk_cnt += valid.sum((0, 1))
            if i % 20 == 0:
                print(f"batch {i+1}/{len(loader)}")

    within = torch.cat(within).float().mean(0) * 100
    err0 = torch.cat(err0).mean(0)
    chunk_mae = chunk_err / chunk_cnt
    steady = times[1:] or times
    bt = sum(t for t, _ in steady) / len(steady)
    per_sample = sum(t for t, _ in steady) / sum(n for _, n in steady)

    res = {
        "policy": args.policy, "dataset": DATASET, "episodes": eps, "frames": len(idx),
        "within5pct_per_joint": dict(zip(JOINTS, within.tolist())),
        "within5pct_mean": within.mean().item(),
        "step0_mae_per_joint": dict(zip(JOINTS, err0.tolist())),
        "chunk_mae_per_joint": dict(zip(JOINTS, chunk_mae.tolist())),
        "latency_ms_per_batch": bt * 1000, "latency_ms_per_sample": per_sample * 1000,
        "batch_size": args.batch_size, "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "gpu": torch.cuda.get_device_name(0),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
