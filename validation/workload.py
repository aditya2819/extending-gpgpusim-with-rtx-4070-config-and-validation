"""One marked inference step of a LeRobot policy, for GPU tracing / profiling.

The step to study is wrapped in cudaProfilerStart/Stop, so that
  * the Accel-Sim NVBit tracer (ACTIVE_FROM_START=0) traces exactly those kernels, and
  * Nsight Compute (--profile-from-start off) measures exactly the same kernels,
which gives a 1:1 kernel list for simulator-vs-hardware correlation.

Untraced warm-up steps run first so one-time work (cuBLAS/cuDNN handle creation, lazy
module init, caching-allocator growth) is not part of the measured step. Inputs are
fixed-seed synthetic tensors with the shapes each policy expects; the kernel sequence
does not depend on input values for these models.

Usage: python workload.py --model {act,smolvla,tdmpc} [--warmup 3] [--count-kernels]
"""
import argparse, os, sys, time
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
MODELS = {
    "act": PROJECT / "models" / "act_aloha_sim_transfer_cube_human",
    "smolvla": PROJECT / "models" / "smolvla_so101_pickandplace",
    "tdmpc": Path.home() / "lerobot-outputs" / "tdmpc_pusht_keypoints" / "checkpoints" / "100000" / "pretrained_model",
}
# SmolVLA: dataset cameras 'up'/'side' map to the policy's camera1/camera2; camera3 is left
# out (SmolVLA pads missing cameras), matching how the model was trained and evaluated.
SMOLVLA_CAMERAS = {"observation.images.camera1", "observation.images.camera2"}
SMOLVLA_IMAGE_HW = (480, 640)  # native resolution of lerobot/svla_so101_pickplace
SMOLVLA_TASK = "Pick up the cube and place it in the box."


def load_policy(name, device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    path = str(MODELS[name])
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=path,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


def make_observation(name, policy, gen):
    obs = {}
    for key, feat in policy.config.input_features.items():
        shape = tuple(feat.shape)
        if "image" in key:
            if name == "smolvla":
                if key not in SMOLVLA_CAMERAS:
                    continue
                shape = (shape[0], *SMOLVLA_IMAGE_HW)
            obs[key] = torch.rand((1, *shape), generator=gen)          # images in [0, 1]
        else:
            obs[key] = torch.randn((1, *shape), generator=gen) * 0.1   # states / env state
    if name == "smolvla":
        obs["task"] = [SMOLVLA_TASK]
    return obs


_LIBCUDA = None


def profiler(on: bool):
    """cuProfilerStart/Stop called directly in the CUDA driver.

    torch.cuda.profiler.start() goes through PyTorch's bundled CUDA runtime, which the NVBit
    tracer did not see; the driver-API call is what both NVBit and Nsight Compute key on.
    """
    global _LIBCUDA
    if _LIBCUDA is None:
        import ctypes
        _LIBCUDA = ctypes.CDLL("libcuda.so.1")
    torch.cuda.synchronize()
    rc = (_LIBCUDA.cuProfilerStart if on else _LIBCUDA.cuProfilerStop)()
    if rc != 0:
        raise RuntimeError(f"cuProfiler{'Start' if on else 'Stop'} returned CUDA error {rc}")


def step(policy, batch):
    policy.reset()                  # empty the action queue -> select_action runs the model
    return policy.select_action(batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--count-kernels", action="store_true",
                    help="untraced dry run: list kernels of the marked step with torch.profiler")
    ap.add_argument("--mark", action="append", default=[], metavar="START[:STOP[:CALL[:STOP_CALL]]]",
                    help="instead of the whole step, mark only from START module's CALL-th "
                         "forward-pre to STOP module's STOP_CALL-th forward (defaults: STOP=START, "
                         "CALL=1, STOP_CALL=CALL), counted within the step; repeatable")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda"

    policy, pre, _ = load_policy(args.model, device)
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        batch = pre(make_observation(args.model, policy, gen))
        for _ in range(args.warmup):
            step(policy, batch)
        torch.cuda.synchronize()

        if args.count_kernels:
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                step(policy, batch); torch.cuda.synchronize()
            ev = [e for e in prof.events() if e.device_type.name == "CUDA" and "Memcpy" not in e.name and "Memset" not in e.name]
            tot = sum(e.device_time for e in ev)
            print(f"[{args.model}] kernels in one step: {len(ev)}, total GPU kernel time {tot/1000:.2f} ms")
            names = {}
            for e in ev:
                n, t = names.get(e.name, (0, 0.0)); names[e.name] = (n + 1, t + e.device_time)
            for n, (c, t) in sorted(names.items(), key=lambda x: -x[1][1])[:12]:
                print(f"  {c:5d} x {t/1000:8.3f} ms  {n[:110]}")
            return

        t0 = time.perf_counter()
        if not args.mark:
            profiler(True)                 # tracer / ncu begin here
            action = step(policy, batch)
            profiler(False)                # ... and end here
        else:
            modules = dict(policy.named_modules())
            counts, opened = {}, []

            def arm(start, stop, call, stop_call):
                for n in (start, stop):
                    if n not in modules:
                        sys.exit(f"--mark: no module named {n!r}")

                def pre(mod, inp, key=("pre", start)):
                    counts[key] = counts.get(key, 0) + 1
                    if counts[key] == call:
                        profiler(True); opened.append(start)

                def post(mod, inp, out, key=("post", stop)):
                    counts[key] = counts.get(key, 0) + 1
                    if counts[key] == stop_call:
                        profiler(False)

                return [modules[start].register_forward_pre_hook(pre),
                        modules[stop].register_forward_hook(post)]

            hooks = []
            for spec in args.mark:
                parts = spec.split(":")
                start = parts[0]; stop = parts[1] if len(parts) > 1 and parts[1] else start
                call = int(parts[2]) if len(parts) > 2 and parts[2] else 1
                stop_call = int(parts[3]) if len(parts) > 3 else call
                hooks += arm(start, stop, call, stop_call)
            action = step(policy, batch)
            torch.cuda.synchronize()
            for h in hooks:
                h.remove()
            if len(opened) != len(args.mark):
                sys.exit(f"--mark: only {len(opened)} of {len(args.mark)} windows were reached")
        print(f"[{args.model}] marked step done in {(time.perf_counter()-t0)*1000:.1f} ms, action shape {tuple(action.shape)}")


if __name__ == "__main__":
    main()
