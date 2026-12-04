"""Measure real RTX 4070 Laptop board power for the same one-layer windows that were simulated.

A window lasts well under 1 ms, far shorter than the GPU power sensor's update interval, so it
can't be measured from one inference. Instead:
  1. Run warm-up steps exactly as workload.py does.
  2. Capture the marked window (same --mark spec as tracing / ncu, see windows.sh) as a CUDA
     Graph: capture begins at the START module's forward-pre hook and ends at the STOP module's
     forward hook. The step runs on a side stream, which graph capture requires.
  3. Replay the graph back to back for --seconds while nvidia-smi samples board power and clocks.
     The idle baseline is sampled for the same duration beforehand.
Reports (results/power_hw_<model>.json): idle W, active W, dynamic W (active minus idle),
window time per replay, energy per window (total and dynamic), and mean SM/memory clocks.

Clocks are NOT locked (that needs admin rights to change driver state), so the GPU boosts
during replay; the measured SM clock is recorded so it can be set against the simulated clock.
The replay includes softmax_warp_forward, which the simulator skips (~2% of ACT/SmolVLA time).

  python power_hw.py --model act --mark model.encoder.layers.1 [--seconds 15]
"""
import argparse, json, subprocess, sys, threading, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import workload as W  # noqa: E402

RES = Path(__file__).resolve().parent / "results"


class PowerSampler:
    """Polls nvidia-smi every ~100 ms in a background process; returns per-sample rows."""
    def __init__(self, period_ms=100):
        self.cmd = ["nvidia-smi", "--query-gpu=power.draw,clocks.sm,clocks.mem,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits", f"-lms={period_ms}"]

    def __enter__(self):
        self.rows, self.t0 = [], time.time()
        self.p = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, text=True)
        self.th = threading.Thread(target=self._read, daemon=True); self.th.start()
        return self

    def _read(self):
        for line in self.p.stdout:
            try:
                v = [float(x) for x in line.strip().split(",")]
                self.rows.append((time.time() - self.t0, *v))
            except ValueError:
                pass

    def __exit__(self, *a):
        self.p.terminate(); self.p.wait(); self.th.join(timeout=2)

    def summary(self, skip_s=0.0):
        r = [x for x in self.rows if x[0] >= skip_s]
        if not r:
            return {}
        mean = lambda i: sum(x[i] for x in r) / len(r)
        return {"samples": len(r), "power_W": mean(1), "sm_clock_MHz": mean(2), "mem_clock_MHz": mean(3),
                "util_pct": mean(4), "temp_C": mean(5)}


def capture_window(policy, batch, spec):
    parts = spec.split(":")
    start = parts[0]; stop = parts[1] if len(parts) > 1 and parts[1] else start
    call = int(parts[2]) if len(parts) > 2 and parts[2] else 1
    stop_call = int(parts[3]) if len(parts) > 3 else call
    mods = dict(policy.named_modules())
    g, cnt, state = torch.cuda.CUDAGraph(), {"a": 0, "b": 0}, {"open": False, "done": False}

    def pre(m, i):
        cnt["a"] += 1
        if cnt["a"] == call:
            g.capture_begin(); state["open"] = True

    def post(m, i, o):
        cnt["b"] += 1
        if cnt["b"] == stop_call and state["open"]:
            g.capture_end(); state["open"] = False; state["done"] = True

    hooks = [mods[start].register_forward_pre_hook(pre), mods[stop].register_forward_hook(post)]
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(s):
            W.step(policy, batch)      # work after the window runs on stale buffers; result unused
    except Exception as e:             # tolerated only if the window was already captured
        if not state["done"]:
            raise
        print(f"(step after the captured window raised {type(e).__name__}; ignored)")
    finally:
        for h in hooks: h.remove()
    torch.cuda.synchronize()
    if not state["done"]:
        sys.exit("window was not reached")
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(W.MODELS))
    ap.add_argument("--mark", required=True)
    ap.add_argument("--seconds", type=float, default=15.0)
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    policy, pre, _ = W.load_policy(args.model, "cuda")
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        batch = pre(W.make_observation(args.model, policy, gen))
        for _ in range(3):
            W.step(policy, batch)
        torch.cuda.synchronize()
        g = capture_window(policy, batch, args.mark)

    # kernels in one replay (sanity check against the ncu window)
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        g.replay(); torch.cuda.synchronize()
    kernels = [e for e in prof.events() if e.device_type.name == "CUDA" and "Memset" not in e.name and "Memcpy" not in e.name]

    # time per replay
    for _ in range(200): g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    n = 2000; e0.record()
    for _ in range(n): g.replay()
    e1.record(); torch.cuda.synchronize()
    t_window_s = e0.elapsed_time(e1) / 1000 / n

    time.sleep(3)                                   # let the GPU settle to idle
    with PowerSampler() as idle:
        time.sleep(args.seconds)
    reps = 0
    with PowerSampler() as act:
        t_end = time.time() + args.seconds
        while time.time() < t_end:
            for _ in range(200): g.replay()
            reps += 200
            torch.cuda.synchronize()
    i, a = idle.summary(skip_s=1.0), act.summary(skip_s=2.0)   # skip ramp-up samples
    dyn = a["power_W"] - i["power_W"]
    out = {
        "model": args.model, "mark": args.mark, "kernels_per_window": len(kernels),
        "kernel_names": [e.name for e in kernels],
        "window_time_us": t_window_s * 1e6, "replays": reps, "seconds": args.seconds,
        "idle": i, "active": a,
        "dynamic_power_W": dyn,
        "energy_per_window_uJ": a["power_W"] * t_window_s * 1e6,
        "dynamic_energy_per_window_uJ": dyn * t_window_s * 1e6,
        "note": "board power (nvidia-smi power.draw); clocks unlocked (boost); includes softmax kernel",
    }
    RES.mkdir(exist_ok=True)
    (RES / f"power_hw_{args.model}.json").write_text(json.dumps(out, indent=2))
    print(f"[{args.model}] {len(kernels)} kernels/window, {t_window_s*1e6:.1f} us/window | idle {i['power_W']:.1f} W, "
          f"active {a['power_W']:.1f} W (dyn {dyn:.1f} W) @ {a['sm_clock_MHz']:.0f} MHz SM, util {a['util_pct']:.0f}% | "
          f"{out['energy_per_window_uJ']:.1f} uJ/window ({out['dynamic_energy_per_window_uJ']:.1f} dynamic)")


if __name__ == "__main__":
    main()
