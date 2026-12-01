"""Print the LaTeX rows of the speed-parameter table from the merged ablation.txt, csweep.txt and betaabl.txt.

For every parameter of QALSH4C, the stopping ratio gamma (ablation.txt, rules cont2, g125, main, g175 and cont4, i.e.
gamma = c, c^1.25, c^1.5, c^1.75 and c^2), the approximation ratio c (csweep.txt) and the budget fraction beta
(betaabl.txt, QALSH's own beta = 100/|B| and beta = 0.5, 1, 1.5, 2), and for every dataset and norm, the slowdown of a
value is its mean end-to-end time divided by the smallest such mean over the values of the parameter. The table gives
the median and the largest slowdown of each value over the 16 combinations of dataset and norm. A run that hit the time
limit counts as at least limit / fastest, and the median and largest slowdown of a value with such a run are printed
as lower bounds.
The value that QALSH4C uses is printed in bold.

Usage: python3 make_param_table.py MERGED_DIR
"""

from __future__ import annotations

import os
import statistics
import sys
from collections import defaultdict

ORDER = ["p53", "trevi", "coco2flickr", "cifar10-stylegan2", "cifar10-iddpm", "cifar10-wgangp", "dbpedia1m", "enron"]
# (file, column of the setting, column of the total time in ms, settings, labels, default index, row label)
PARAMS = [
    ("ablation.txt", 2, 5, ["cont2", "g125", "main", "g175", "cont4"],
     [r"$c$", r"$c^{5/4}$", r"$c^{3/2}$", r"$c^{7/4}$", r"$c^2$"], 2, r"$\gamma$"),
    ("csweep.txt", 2, 5, ["1.5", "2", "3"], ["1.5", "2", "3"], 1, r"$c$"),
    ("betaabl.txt", 2, 7, ["qalsh", "b05", "b1", "b15", "b2"], [r"$100/|B|$", "0.5", "1", "1.5", "2"], 2,
     r"$\beta$"),
]


def read(path: str, col_setting: int, col_total: int):
    """Mean total time in seconds per (dataset, norm, setting), and the time limit of capped runs."""
    times, capped = defaultdict(list), {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        key = (f[0], int(f[1]), f[col_setting])
        if f[col_total].startswith(">"):
            capped[key] = float(f[col_total][1:]) / 1000
        else:
            times[key].append(float(f[col_total]) / 1000)
    return {k: statistics.mean(v) for k, v in times.items()}, capped


def fmt(x: float) -> str:
    return f"{x:.2f}" if x < 10 else f"{x:.0f}"


def main() -> None:
    merged = sys.argv[1]
    width = max(len(p[3]) for p in PARAMS)
    for fname, cs, ct, settings, labels, default, name in PARAMS:
        mean, capped = read(os.path.join(merged, fname), cs, ct)
        ratios = defaultdict(list)
        bound = defaultdict(bool)
        for d in ORDER:
            for p in (1, 2):
                vals = [float("inf") if (d, p, s) in capped else mean[(d, p, s)] for s in settings]
                best = min(vals)
                for s in settings:
                    if (d, p, s) in capped:
                        ratios[s].append(capped[(d, p, s)] / best)
                        bound[s] = True
                    else:
                        ratios[s].append(mean[(d, p, s)] / best)
        def bold(i: int, t: str) -> str:
            if i != default:
                return t
            return r"$\boldsymbol{%s}$" % t.strip("$") if t.startswith("$") else r"\textbf{%s}" % t
        pad = [""] * (width - len(settings))
        cells = [bold(i, lab) for i, lab in enumerate(labels)] + pad
        print(r"        %s & %s \\" % (name, " & ".join(cells)))
        # A stopped run is only a lower bound, so the median of a value with one is a lower bound too.
        med = [bold(i, (r"$\ge$" if bound[s] else "") + fmt(statistics.median(ratios[s])))
               for i, s in enumerate(settings)] + pad
        print(r"        Median & %s \\" % " & ".join(med))
        top = [bold(i, (r"$\ge$" if bound[s] else "") + fmt(max(ratios[s]))) for i, s in enumerate(settings)] + pad
        print(r"        Largest & %s \\" % " & ".join(top))
        print(r"        \midrule")


if __name__ == "__main__":
    main()
