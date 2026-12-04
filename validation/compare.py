"""Compare Accel-Sim (RTX 4070 Laptop config) against Nsight Compute on the real GPU.

Kernels are paired in launch order (both come from the same cuProfilerStart/Stop window of a
deterministic run); kernel names are checked to confirm the pairing. Hardware cycles are the
mean of the ncu repetitions (gpc__cycles_elapsed.max, the metric Accel-Sim correlates against).

  python compare.py [act tdmpc smolvla]
Writes results/compare_<model>.csv, results/summary.md and (if matplotlib exists) results/correlation.png
"""
import csv, glob, json, math, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
# Kernels excluded from tracing (must match TRACE_SKIP_REGEX in windows.sh)
SKIP = (re.search(r'TRACE_SKIP_REGEX="([^"]*)"', (HERE / "windows.sh").read_text()) or [None, ""])[1]


def demangle(names):
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout
        return out.splitlines()
    except FileNotFoundError:
        return names


def short(name):
    """Comparable kernel identity: function name without template args / parameters."""
    name = name.strip().replace("(anonymous namespace)", "anon").replace("<unnamed>", "anon")
    name = re.sub(r"\(.*$", "", name)
    depth, out = 0, []
    for ch in name:
        if ch == "<": depth += 1
        elif ch == ">": depth -= 1
        elif depth == 0: out.append(ch)
    return "".join(out).replace("void ", "").strip().split("::")[-1]


# Simulation variants: log suffix -> description (simulate.sh; CLOCKS=base adds clocks_ncu_base.config)
VARIANTS = {"": "config clocks 1605 MHz core/L2",
            "_base": "clocks matched to ncu base lock: 1283 MHz core, 1092 MHz L2"}


def read_sim(model, tag=""):
    log = RES / f"accelsim_{model}_layer{tag}.log"
    if not log.exists():
        return None
    kernels, cur = [], None
    for line in log.read_text(errors="ignore").splitlines():
        if line.startswith("kernel_name = "):
            cur = {"name": line.split("=", 1)[1].strip()}
        elif cur is not None and line.startswith("gpu_sim_cycle = "):
            cur["cycles"] = int(line.split("=")[1])
        elif cur is not None and line.startswith("gpu_sim_insn = "):
            cur["insn"] = int(line.split("=")[1]); kernels.append(cur); cur = None
    names = demangle([k["name"] for k in kernels])
    for k, n in zip(kernels, names):
        k["name"] = n
    return kernels


def read_hw(model):
    reps = []
    for f in sorted(RES.glob(f"ncu_{model}_layer_rep*.csv")):
        rows = list(csv.reader(open(f)))
        if len(rows) < 3: continue
        hdr, units, data = rows[0], rows[1], rows[2:]
        col = {h: i for i, h in enumerate(hdr)}
        ks = []
        for r in data:
            if SKIP and re.search(SKIP, r[col["Kernel Name"]]):
                continue                     # not traced (see windows.sh TRACE_SKIP_REGEX)
            ks.append({
                "name": r[col["Kernel Name"]],
                "cycles": float(r[col["gpc__cycles_elapsed.max"]].replace(",", "")),
                "time_ns": float(r[col["gpu__time_duration.sum"]].replace(",", "")),
                "clock_hz": float(r[col["sm__cycles_elapsed.avg.per_second"]].replace(",", "")),
                "unit_time": units[col["gpu__time_duration.sum"]],
                "unit_clock": units[col["sm__cycles_elapsed.avg.per_second"]],
            })
        reps.append(ks)
    if not reps:
        return None
    n = min(len(r) for r in reps)
    out = []
    for i in range(n):
        cyc = [r[i]["cycles"] for r in reps]
        mean = sum(cyc) / len(cyc)
        sd = math.sqrt(sum((c - mean) ** 2 for c in cyc) / len(cyc))
        out.append({**reps[0][i], "cycles": mean, "cycles_sd": sd, "reps": len(reps)})
    return out


def pearson(x, y):
    n = len(x)
    if n < 2: return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x)); sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


# ---------------------------------------------------------------- power (AccelWattch vs board power)
SIM_CORE_HZ = 1283e6          # base-clock simulation (the run with AccelWattch enabled)
STATIC_COMPONENTS = {"CONSTP", "STATICP", "IDLE_COREP"}
GROUPS = {   # AccelWattch component -> reported group
    "RFP": "Register file",
    "IBP": "L1 / shared / caches", "ICP": "L1 / shared / caches", "DCP": "L1 / shared / caches",
    "TCP": "L1 / shared / caches", "CCP": "L1 / shared / caches", "SHRDP": "L1 / shared / caches",
    "SCHEDP": "Scheduler + pipeline", "PIPEP": "Scheduler + pipeline",
    "L2CP": "L2 + interconnect", "NOCP": "L2 + interconnect",
    "MCP": "Memory controller + DRAM", "DRAMP": "Memory controller + DRAM",
    "IDLE_COREP": "Idle SMs", "CONSTP": "Constant", "STATICP": "Static (leakage)",
}
COMPUTE = {"INTP", "FPUP", "DPUP", "INT_MUL24P", "INT_MUL32P", "INT_MULP", "INT_DIVP", "FP_MULP", "FP_DIVP",
           "FP_SQRTP", "FP_LGP", "FP_SINP", "FP_EXP", "DP_MULP", "DP_DIVP", "TENSORP", "TEXP"}


def read_power(model, tag="_base"):
    """Per-kernel AccelWattch average power and its components, in launch order."""
    f = RES / f"accelwattch_{model}_layer{tag}.log"
    if not f.exists():
        return None
    out, cur, in_avg = [], None, False
    for line in f.read_text(errors="ignore").splitlines():
        line = line.strip()
        if line.startswith("kernel_name ="):
            cur = {"comps": {}}; out.append(cur); in_avg = False
        elif line.startswith("kernel_avg_power ="):
            cur["power"] = float(line.split("=")[1]); in_avg = True
        elif line.startswith("kernel_max_power"):
            in_avg = False
        elif in_avg and line.startswith("gpu_avg_"):
            key = line[len("gpu_avg_"):].split("=")[0].strip().rstrip(",").strip()
            if key in GROUPS or key in COMPUTE:
                cur["comps"][key] = float(line.split("=")[1])
    return out


def power_section(models):
    rows, comp_rows = [], []
    for m in models:
        pw, sim, hw = read_power(m), read_sim(m, "_base"), read_hw(m)
        hwp = RES / f"power_hw_{m}.json"
        if not pw or sim is None or not hwp.exists():
            print(f"[{m}] power: missing {'simulated' if not pw else 'hardware'} power results"); continue
        hp = json.loads(hwp.read_text())
        n = min(len(pw), len(sim), len(hw))
        t_sim = [sim[i]["cycles"] / SIM_CORE_HZ for i in range(n)]
        t_hwc = [hw[i]["cycles"] / SIM_CORE_HZ for i in range(n)]       # real durations at the same clock
        e_sim = sum(pw[i]["power"] * t_sim[i] for i in range(n))
        e_sim_hwtime = sum(pw[i]["power"] * t_hwc[i] for i in range(n))
        stat = sum(sum(v for k, v in pw[i]["comps"].items() if k in STATIC_COMPONENTS) * t_sim[i] for i in range(n))
        T = sum(t_sim)
        p_avg, p_dyn = e_sim / T, (e_sim - stat) / T
        rows.append(f"| {m} | {p_avg:.1f} | {hp['active']['power_W']:.1f} | {p_dyn:.1f} | {hp['dynamic_power_W']:.1f} "
                    f"| {T*1e6:.0f} | {hp['window_time_us']:.0f} | {e_sim*1e6:,.0f} | {e_sim_hwtime*1e6:,.0f} "
                    f"| {hp['energy_per_window_uJ']:,.0f} | {hp['idle']['power_W']:.1f} | {hp['active']['sm_clock_MHz']:.0f} |")
        print(f"[{m}] power: sim avg {p_avg:.1f} W (dyn {p_dyn:.1f}) vs hw {hp['active']['power_W']:.1f} W "
              f"(dyn {hp['dynamic_power_W']:.1f}) | energy sim {e_sim*1e6:,.0f} uJ, sim@hw-time {e_sim_hwtime*1e6:,.0f} uJ, "
              f"hw {hp['energy_per_window_uJ']:,.0f} uJ")
        groups = {}
        for i in range(n):
            for k, v in pw[i]["comps"].items():
                g = "Compute units (INT/FP/SFU/tensor)" if k in COMPUTE else GROUPS[k]
                groups[g] = groups.get(g, 0) + v * t_sim[i]
        tot = sum(groups.values())
        comp_rows.append((m, {g: e / tot * 100 for g, e in groups.items()}))
    if not rows:
        return []
    out = ["", "## Power and energy per window", "",
           "| Model | Sim avg power (W) | HW avg power (W) | Sim dynamic (W) | HW dynamic (W) | Sim window time (us) "
           "| HW window time (us) | Sim energy (uJ) | Sim power x HW time (uJ) | HW energy (uJ) | HW idle (W) | HW SM clock (MHz) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|", *rows, "",
           "- Simulated: AccelWattch (SASS-sim mode) on the base-clock run (1283 MHz core). Energy = sum over kernels of "
           "kernel average power x simulated kernel time. *Sim power x HW time* re-weights the same per-kernel power "
           "by the real kernel durations (Nsight Compute cycles at 1283 MHz), separating power-model error from timing error. "
           "Dynamic = total minus AccelWattch constant, static and idle-SM power.",
           "- Hardware: board power from nvidia-smi while the captured window is replayed back to back as a CUDA graph "
           "for 15 s (power_hw.py); dynamic = active minus idle board power. Clocks are not locked (boost), so the "
           "hardware window runs faster and at higher voltage than the 1283 MHz simulation.",
           "- The replayed graph has the same kernels as the Nsight Compute window plus the softmax kernel the "
           "simulator skips; in SmolVLA the 4 device-to-device copies appear as `memcpy32_post` kernels inside a graph.",
           "- AccelWattch has a single calibrated model (Volta V100, 12 nm, 80 SMs); Accel-Sim's Turing/Pascal XMLs are "
           "identical copies. Absolute watts are therefore not calibrated for the RTX 4070 Laptop (TSMC 4N, 36 SMs); "
           "relative trends and the component breakdown are the meaningful outputs.",
           "", "### Simulated energy breakdown by component (% of window energy)", ""]
    allg = sorted({g for _, d in comp_rows for g in d}, key=lambda g: -max(d.get(g, 0) for _, d in comp_rows))
    out += ["| Component | " + " | ".join(m for m, _ in comp_rows) + " |", "|---|" + "---|" * len(comp_rows)]
    for g in allg:
        out.append(f"| {g} | " + " | ".join(f"{d.get(g, 0):.1f}%" for _, d in comp_rows) + " |")
    out += ["", "### Reading the power results", "",
            "- Simulated dynamic power is about 10 W against about 40-110 W measured. Two causes compound: (1) the "
            "simulator stretches the same work over 3-9x more time (the SGEMM timing error), which dilutes activity per "
            "second; (2) the real GPU ran at ~2.5 GHz boost, where dynamic power is far higher than at 1283 MHz.",
            "- Constant + static + idle-SM power is 75-85% of simulated energy. These are fixed V100 values (~57 W), "
            "which is why simulated average power is nearly the same for all three models while the hardware separates "
            "SmolVLA (~54 W) clearly from ACT/TD-MPC (~118 W).",
            "- Re-weighting simulated power by the real kernel durations brings ACT and TD-MPC energy within +12% and "
            "+27% of the measurement, but this agreement is partly coincidental (high fixed V100 power x low-clock "
            "durations vs high dynamic power at boost). SmolVLA stays ~2.6x too high because its window is dominated "
            "by short, low-power kernels where the fixed power dominates.",
            "- Among dynamic components the simulator attributes most energy to the register file, then compute units, "
            "then memory (DRAM matters most for SmolVLA, whose kernels are small and memory-bound)."]
    return out


def main():
    models = sys.argv[1:] or ["act", "tdmpc", "smolvla"]
    lines = ["# Accel-Sim (RTX 4070 Laptop config) vs real RTX 4070 Laptop GPU", "",
             "| Model window | Sim clocks | Kernels | Sim cycles | HW cycles | Total error | Per-kernel MAPE | Pearson r |",
             "|---|---|---|---|---|---|---|---|"]
    plot, families = {}, {}
    for m, tag in [(m, t) for t in VARIANTS for m in models]:
        sim, hw = read_sim(m, tag), read_hw(m)
        if hw is None or sim is None:
            print(f"[{m}{tag}] missing {'ncu' if hw is None else 'simulation'} results"); continue
        if len(sim) != len(hw):
            print(f"[{m}] WARNING kernel count differs: sim {len(sim)} vs hw {len(hw)}; comparing first {min(len(sim), len(hw))}")
        n = min(len(sim), len(hw)); mism = 0
        with open(RES / f"compare_{m}{tag}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "kernel", "sim_cycles", "hw_cycles", "hw_cycles_sd", "error_pct", "names_match"])
            for i in range(n):
                s, h = sim[i], hw[i]
                ok = short(s["name"]) == short(h["name"])
                mism += not ok
                err = (s["cycles"] - h["cycles"]) / h["cycles"] * 100
                w.writerow([i, short(h["name"]), s["cycles"], round(h["cycles"]), round(h["cycles_sd"]), round(err, 1), ok])
        sc = [sim[i]["cycles"] for i in range(n)]; hc = [hw[i]["cycles"] for i in range(n)]
        tot_err = (sum(sc) - sum(hc)) / sum(hc) * 100
        mape = sum(abs(a - b) / b for a, b in zip(sc, hc)) / n * 100
        r = pearson(sc, hc)
        clk = sum(h["clock_hz"] for h in hw[:n]) / n
        print(f"[{m}{tag}] {n} kernels | sim {sum(sc):,.0f} cyc | hw {sum(hc):,.0f} cyc | total err {tot_err:+.1f}% "
              f"| MAPE {mape:.1f}% | r {r:.3f} | name mismatches {mism} | hw SM clock {clk} {hw[0]['unit_clock']}")
        lines.append(f"| {m} | {VARIANTS[tag]} | {n} | {sum(sc):,.0f} | {sum(hc):,.0f} | {tot_err:+.1f}% | {mape:.1f}% | {r:.3f} |")
        plot[(m, tag)] = (hc, sc)
        if tag == "_base":
            for i in range(n):
                k = (m, short(hw[i]["name"]))
                a = families.setdefault(k, [0, 0, 0]); a[0] += 1; a[1] += sim[i]["cycles"]; a[2] += hw[i]["cycles"]
    lines += ["", "Cycles: simulator `gpu_sim_cycle` per kernel vs Nsight Compute `gpc__cycles_elapsed.max` "
              "(mean of 3 repetitions, ncu clock-control base: SM 1.28 GHz, L2 1.09 GHz). Kernels paired in launch order.",
              f"Excluded from both sides: kernels matching `{SKIP}` (deadlock under NVBit tracing)."]
    if families:
        lines += ["", "## By kernel family (base-clock simulation)", "",
                  "| Model | Kernel | Count | Sim cycles | HW cycles | Error |", "|---|---|---|---|---|---|"]
        for (m, k), (c, s, h) in sorted(families.items(), key=lambda x: (x[0][0], -x[1][2])):
            lines.append(f"| {m} | `{k}` | {c} | {s:,.0f} | {h:,.0f} | {(s - h) / h * 100:+.1f}% |")
    lines += power_section(models)
    lines += ["", "## Notes", "",
              "- Windows: ACT encoder layer 1; TD-MPC one Q-ensemble evaluation (CEM iteration 2, call 7 of `_Qs`); "
              "SmolVLA action-expert layer 8, first denoising step (see windows.sh).",
              "- Config: SM89_RTX4070_Laptop (36 SMs, 32 MB L2, 8x16-bit GDDR6 channels); latencies/DRAM timings are "
              "Ampere (RTX 3070) values, not calibrated for Ada.",
              "- Simulator deadlock watchdog disabled (-gpgpu_deadlock_detect 0); it does not affect timing.",
              "- ACT at config clocks: the full-window run livelocked in kernel 1323 (FFN sgemm); kernels 1323-1327 "
              "were simulated in a separate run (cold L2) and appended. The base-clock ACT run is a single uninterrupted run.",
              "- Narrow-tile cuBLAS SGEMMs (ampere_sgemm_128x32/128x64, few CTAs per SM) are overestimated 2.6-9.8x; the same "
              "kernel gives the same cycles on the stock RTX 3070 and A100 configs, so this is an Accel-Sim modelling "
              "limit, not the 4070 config. Large-tile sgemm_128x128 is within 10%."]
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        tag = "_base" if any(t == "_base" for _, t in plot) else ""
        fig, ax = plt.subplots(figsize=(6, 6))
        for (m, t), (hc, sc) in plot.items():
            if t == tag:
                ax.scatter(hc, sc, s=14, label=m, alpha=0.75)
        allv = [v for (m, t), (hc, sc) in plot.items() if t == tag for v in hc + sc]
        if allv:
            lo, hi = min(allv) * 0.8, max(allv) * 1.25
            ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="sim = hw")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("Real RTX 4070 Laptop cycles (Nsight Compute)"); ax.set_ylabel("Accel-Sim cycles (SM89 config)")
        ax.set_title("Per-kernel cycles: simulation vs hardware\n(" + VARIANTS[tag] + ")", fontsize=10); ax.legend()
        fig.tight_layout(); fig.savefig(RES / "correlation.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
