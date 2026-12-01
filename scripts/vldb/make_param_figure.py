"""Write the pgfplots source of the speed-parameter figure from the merged ablation.txt, csweep.txt and betaabl.txt.

Three panels, one per parameter of QALSH4C: the stopping ratio gamma (ablation.txt, rules cont2, g125, main, g175 and
cont4, i.e. gamma = c, c^1.25, c^1.5, c^1.75 and c^2), the approximation ratio c (csweep.txt) and the budget fraction
beta (betaabl.txt, QALSH's own beta = 100/|B| and beta = 0.5, 1, 1.5, 2). For every dataset and norm, the y value is
the mean end-to-end time at a parameter value divided by the smallest such mean over the values of the panel. Solid
lines are l1 and dashed lines l2. The black line is the largest ratio over the 16 combinations of dataset and norm. Runs
that hit the time limit are drawn at their lower bound (limit / fastest) with an upward arrow. A gray band marks the
value that QALSH4C uses.

Usage: python3 make_param_figure.py MERGED_DIR OUT.tex
"""

from __future__ import annotations

import os
import statistics
import sys
from collections import defaultdict

from make_epsweep_figure import CNAME, COLOR, MARK, NAME

ORDER = ["p53", "trevi", "coco2flickr", "cifar10-stylegan2", "cifar10-iddpm", "cifar10-wgangp", "dbpedia1m", "enron"]
# (file, column of the setting, column of the total time in ms, settings in x order, tick labels, default index,
#  x label, y max, y ticks)
PANELS = [
    ("ablation.txt", 2, 5, ["cont2", "g125", "main", "g175", "cont4"],
     [r"$c$", r"$c^{5/4}$", r"$c^{3/2}$", r"$c^{7/4}$", r"$c^{2}$"], 2, r"Stopping ratio $\gamma$", 6, [1, 2, 4]),
    ("csweep.txt", 2, 5, ["1.5", "2", "3"], ["1.5", "2", "3"], 1, r"Approximation ratio $c$", 6, [1, 2, 4]),
    ("betaabl.txt", 2, 7, ["qalsh", "b05", "b1", "b15", "b2"], [r"$100/|B|$", "0.5", "1", "1.5", "2"], 2,
     r"Budget fraction $\beta$", 80, [1, 4, 16, 64]),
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


def main() -> None:
    merged, out_path = sys.argv[1], sys.argv[2]
    out = [r"""\documentclass[border=2pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc,plotmarks,arrows.meta}
% Legends stored by name expand their text, so the arrow must not expand.
\protected\def\arrowto{\ensuremath{\to}}
"""]
    for d in ORDER:
        out.append(r"\definecolor{%s}{HTML}{%s}" % (CNAME[d], COLOR[d]) + "\n")
    out.append(r"""\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
    group style={group size=1 by 3, vertical sep=0.95cm},
    width=8.6cm, height=2.75cm,
    ymode=log, log basis y=2,
    ymajorgrids, grid style={black!10},
    axis x line*=bottom, axis y line*=left,
    tick label style={font=\footnotesize}, label style={font=\small},
    every axis plot/.append style={line width=0.7pt, mark size=1.4pt},
    xlabel style={yshift=3pt},
    yticklabel={\pgfmathparse{2^\tick}\pgfmathprintnumber[fixed,precision=0]{\pgfmathresult}},
]
""")
    for k, (fname, cs, ct, settings, labels, default, xlabel, ymax, yticks) in enumerate(PANELS):
        mean, capped = read(os.path.join(merged, fname), cs, ct)
        n = len(settings)
        opts = [f"xmin=0.6, xmax={n + 0.4}", "xtick={%s}" % ",".join(str(i + 1) for i in range(n)),
                "xticklabels={%s}" % ",".join("{%s}" % s for s in labels), f"xlabel={{{xlabel}}}",
                f"ymin=0.9, ymax={ymax}", "ytick={%s}" % ",".join(str(y) for y in yticks)]
        if k == 1:
            # One y label for the three panels, centered on the middle one.
            opts.append(r"ylabel={Time / time of the fastest value}")
        if k == 0:
            opts.append(r"legend to name=paramlegend, legend columns=4, legend cell align=left, legend style={draw=none,"
                        r" font=\footnotesize, /tikz/every even column/.append style={column sep=5pt}}")
        out.append(r"\nextgroupplot[" + ", ".join(opts) + "]\n")
        # The value that QALSH4C uses.
        out.append(r"\fill[black!8] (axis cs:%g,0.9) rectangle (axis cs:%g,%g);" % (default + 0.7, default + 1.3, ymax)
                   + "\n")
        worst = [0.0] * n
        arrows = []
        for p, style in ((1, "solid"), (2, "dashed")):
            for d in ORDER:
                vals = []
                for s in settings:
                    key = (d, p, s)
                    vals.append(mean.get(key, float("inf")) if key not in capped else float("inf"))
                best = min(vals)
                pts = []
                for i, (s, v) in enumerate(zip(settings, vals)):
                    if (d, p, s) in capped:
                        lo = capped[(d, p, s)] / best
                        arrows.append((i + 1, lo, d))
                        pts.append((i + 1, lo))
                        worst[i] = max(worst[i], lo)
                    else:
                        pts.append((i + 1, v / best))
                        worst[i] = max(worst[i], v / best)
                out.append(r"\addplot[forget plot, %s, %s, mark=%s, mark options={solid}] coordinates {%s};" % (
                    CNAME[d], style, MARK[d], " ".join(f"({x},{y:.4f})" for x, y in pts)) + "\n")
        out.append(r"\addplot[forget plot, black, line width=1.4pt, mark=-, mark size=3pt] coordinates {%s};" % (
            " ".join(f"({i + 1},{w:.4f})" for i, w in enumerate(worst))) + "\n")
        for x, y, d in arrows:
            out.append(r"\draw[%s, -{Stealth[length=3pt]}, line width=0.7pt] (axis cs:%g,%g) -- (axis cs:%g,%g);" % (
                CNAME[d], x, y, x, y * 1.8) + "\n")
        if k == 0:
            for d in ORDER:
                out.append(r"\addlegendimage{%s, mark=%s}\addlegendentry{%s}" % (CNAME[d], MARK[d], NAME[d]) + "\n")
            out.append(r"\addlegendimage{black}\addlegendentry{$\ell_1$}" + "\n")
            out.append(r"\addlegendimage{black, dashed}\addlegendentry{$\ell_2$}" + "\n")
            out.append(r"\addlegendimage{black, line width=1.4pt}\addlegendentry{Worst case}" + "\n")
    out.append("\\end{groupplot}\n")
    out.append(r"\node[anchor=south] at ($(group c1r1.north)+(0,4pt)$) {\pgfplotslegendfromname{paramlegend}};" + "\n")
    out.append("\\end{tikzpicture}\n\\end{document}\n")
    with open(out_path, "w") as f:
        f.write("".join(out))


if __name__ == "__main__":
    main()
