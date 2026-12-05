"""Merge spinlock_instructions_<model>.txt (spinlock tool output) into spinlock_instructions.txt.
Kernels are keyed by name; spin-instruction indices are united across models."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
merged = {}
for f in sorted(HERE.glob("spinlock_instructions_*.txt")):
    for line in f.read_text().splitlines():
        if not line.strip() or line.startswith("#") or ":" not in line:
            continue
        name = line[line.index(",") + 2 : line.index(":")]
        idx = {int(x) for x in line[line.index(":") + 1 :].split()}
        merged.setdefault(name, set()).update(idx)
out = [f"{i}, {n}: {' '.join(map(str, sorted(v)))}" for i, (n, v) in enumerate(sorted(merged.items()))]
(HERE / "spinlock_instructions.txt").write_bytes(("\n".join(out) + "\n").encode())  # LF for the tracer
print("\n".join(l for l in out if l.split(":")[1].strip()))
