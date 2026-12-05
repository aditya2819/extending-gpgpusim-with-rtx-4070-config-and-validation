"""Per-kernel simulated vs measured cycles for the microbenchmarks (see ubench.sh).

  python compare_ubench.py [--tag TAG]     # reads results/ncu_<b>.csv and results/sim_<b>[TAG].log
Prints a table and writes results/ubench_compare[TAG].csv.
"""
import argparse, csv, re
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
CHASE_ITERS = 8192  # ITERS in chase.cu


def hw(b):
    rows = list(csv.reader(open(RES / f"ncu_{b}.csv")))
    head, data = rows[0], rows[2:]
    i, n = head.index("gpc__cycles_elapsed.max"), head.index("Kernel Name")
    return [(r[n], float(r[i].replace(",", ""))) for r in data]


def sim(b, tag):
    txt = (RES / f"sim_{b}{tag}.log").read_text(errors="replace")
    names = re.findall(r"^kernel_name = (\S+)", txt, re.M)
    cyc = [int(x) for x in re.findall(r"^gpu_sim_cycle = (\d+)", txt, re.M)]
    return list(zip(names, cyc))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default=""); a = ap.parse_args()
    benches = sorted(p.stem[4:] for p in RES.glob("ncu_*.csv"))
    out = []
    print(f"{'bench':16} {'kernel':28} {'sim':>12} {'hw':>12} {'error':>8}")
    for b in benches:
        if not (RES / f"sim_{b}{a.tag}.log").exists():
            continue
        for (hn, hc), (sn, sc) in zip(hw(b), sim(b, a.tag)):
            err = (sc - hc) / hc * 100
            out.append([b, hn, sc, hc, f"{err:.1f}"])
            # chase kernels: one thread, CHASE_ITERS dependent loads -> cycles per load = latency
            per = f"   {sc / CHASE_ITERS:7.1f} vs {hc / CHASE_ITERS:7.1f} cyc/load" if hn.startswith("chase_") else ""
            print(f"{b:16} {hn[:28]:28} {sc:12,} {hc:12,.0f} {err:+7.1f}%{per}")
    with open(RES / f"ubench_compare{a.tag}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["bench", "kernel", "sim_cycles", "hw_cycles", "error_pct"], *out])


if __name__ == "__main__":
    main()
