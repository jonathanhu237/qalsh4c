"""Choice of the stopping-ratio exponent: gamma = c^x at c = 2 for x in {1, 1.25, 1.5, 1.75, 2} (rules cont2, g125,
main, g175 and cont4 of ablation.txt, 20 paired seeds per cell). For every (dataset, norm) cell, the regret of x is its
mean time over the smallest mean time of any x in the cell. Prints the regret table, the worst and geometric-mean
regret of each x, the minimax choice, and a leave-one-dataset-out check: choose x by minimax regret on the other six
datasets (both norms) and report the regret of that choice on the held-out dataset.
Usage: python3 gamma_regret.py ablation.txt"""
import statistics as st
import sys
from collections import defaultdict

RULES = {"cont2": 1.0, "g125": 1.25, "main": 1.5, "g175": 1.75, "cont4": 2.0}
ORDER = ["p53", "trevi", "notredame", "enron", "flickr2coco", "coco2flickr", "dbpedia1m"]

times = defaultdict(list)  # (dataset, norm, x) -> total seconds of every run
share = defaultdict(list)  # (dataset, norm, x) -> share of the time after the crude search (sampling stage)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    f = line.split()
    if f[2] not in RULES or f[5].startswith(">"):
        continue
    key = (f[0], int(f[1]), RULES[f[2]])
    t, w = float(f[5]) / 1000, float(f[8]) / 1000
    times[key].append(t)
    share[key].append((t - w) / t)

xs = sorted(RULES.values())
cells = [(ds, p) for ds in ORDER for p in (1, 2) if all((ds, p, x) in times for x in xs)]
mean = {(ds, p, x): st.mean(times[(ds, p, x)]) for ds, p in cells for x in xs}
regret = {}
for ds, p in cells:
    best = min(mean[(ds, p, x)] for x in xs)
    for x in xs:
        regret[(ds, p, x)] = mean[(ds, p, x)] / best

print("cell             runs  " + "  ".join(f"x={x:<4}" for x in xs) + "   best  sampling share at x=1.5")
for ds, p in cells:
    runs = min(len(times[(ds, p, x)]) for x in xs)
    best = min(xs, key=lambda x: mean[(ds, p, x)])
    print(f"{ds:11s} l{p}   {runs:4d}  " + "  ".join(f"{regret[(ds, p, x)]:6.3f}" for x in xs)
          + f"   {best:<4}  {st.mean(share[(ds, p, 1.5)]):.2f}")


def minimax(subset):
    return min(xs, key=lambda x: (max(regret[(ds, p, x)] for ds, p in subset), x))


print("\nx      worst  geo-mean  cells where best")
for x in xs:
    worst = max(regret[(ds, p, x)] for ds, p in cells)
    geo = st.geometric_mean([regret[(ds, p, x)] for ds, p in cells])
    wins = sum(min(xs, key=lambda y: mean[(ds, p, y)]) == x for ds, p in cells)
    print(f"{x:<5}  {worst:5.3f}  {geo:8.3f}  {wins}")
print(f"minimax choice over all {len(cells)} cells: x = {minimax(cells)}")

print("\nleave one dataset out: x chosen on the other datasets, its regret on the held-out one (l1, l2)")
for held in ORDER:
    rest = [c for c in cells if c[0] != held]
    out = [c for c in cells if c[0] == held]
    if not out or not rest:
        continue
    x = minimax(rest)
    print(f"{held:11s} x = {x:<4}  " + "  ".join(f"l{p} {regret[(ds, p, x)]:.3f}" for ds, p in out))
