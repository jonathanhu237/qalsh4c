"""Write the pgfplots source of the equal-time figure from time_accuracy_timed.json files (runs/final/recalib.py).

For every dataset and norm: the mean relative error of QALSH4C, and of uniform and quadtree sampling with as many
samples as fit in QALSH4C's mean end-to-end time, on a log axis so that ratios read the same on every dataset; a
cross marks a quadtree whose crude distances alone take longer than QALSH4C.

Usage: python3 make_equal_time_figure.py OUT.tex JSON [JSON ...] [--column] [--datasets p53 trevi ...] [--placeholder]
  --column  one column wide: an l1 panel above an l2 panel, one group of three bars per dataset
"""

from __future__ import annotations

import json
import sys

NAME = {"p53": "P53", "trevi": "Trevi", "notredame": "Notre Dame", "flickr2coco": r"Flickr$\to$COCO",
        "coco2flickr": r"COCO$\to$Flickr", "dbpedia1m": "DBpedia", "dbpedia": "DBpedia", "enron": "Enron",
        "gist": "GIST", "cifar10-stylegan2": "StyleGAN2", "cifar10-iddpm": "iDDPM", "cifar10-wgangp": "WGAN-GP"}
YMIN, YMAX = 0.05, 10.0


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--placeholder"]
    placeholder = "--placeholder" in sys.argv
    column = "--column" in args
    args = [a for a in args if a != "--column"]
    datasets = ["p53", "trevi", "coco2flickr", "cifar10-stylegan2", "cifar10-iddpm", "cifar10-wgangp", "dbpedia1m",
                "enron"]
    if "--datasets" in args:
        i = args.index("--datasets")
        datasets = args[i + 1:]
        args = args[:i]
    out_path, *paths = args
    rows = {}
    for path in paths:
        rows.update(json.load(open(path)))
    datasets = [d for d in datasets if f"{d}_l1" in rows]
    if column:
        write_column(out_path, rows, datasets, placeholder)
        return
    bars = {"qalsh4c": [], "uniform": [], "quadtree": []}
    crosses, labels, ticks = [], [], []
    for k, ds in enumerate(datasets):
        for p in (1, 2):
            x = 3 * k + (p - 1)
            ticks.append(x)
            r = rows[f"{ds}_l{p}"]
            for method, shift in (("qalsh4c", -0.27), ("uniform", 0.0), ("quadtree", 0.27)):
                if method not in r:
                    if method == "quadtree":
                        crosses.append(x + shift)
                    continue
                bars[method].append((x, 100 * r[method]["mean"]))
        labels.append((3 * k + 0.5, NAME.get(ds, ds)))
    n = len(datasets)
    out = [r"""\documentclass[border=4pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{cq}{HTML}{2A78D6}
\definecolor{cu}{HTML}{EB6834}
\definecolor{ct}{HTML}{1BAF7A}
\begin{document}
\begin{tikzpicture}
\begin{axis}[
    width=%.1fcm, height=3.5cm,
    ybar=0pt, bar width=0.27,
    ymode=log, log origin=infty, ymin=%g, ymax=%g,
    xmin=-0.8, xmax=%g,
    xtick={%s},
    xticklabels={%s},
    xticklabel style={font=\footnotesize},
    major x tick style={draw=none},
    ytick={0.1,1,10}, yticklabels={0.1,1,10},
    ylabel={Mean error (\%%)},
    ymajorgrids, grid style={black!12},
    axis x line*=bottom, axis y line*=left,
    legend style={draw=none, fill=none, font=\small, at={(0.5,1.06)}, anchor=south, legend columns=3, /tikz/every even column/.append style={column sep=6pt}},
    legend image code/.code={\draw[#1, draw=none] (0cm,-0.1cm) rectangle (0.3cm,0.12cm);},
    clip=false,
]
""" % (2.4 * n + 0.8, YMIN, YMAX, 3 * n - 1.2, ",".join(str(t) for t in ticks),
       ",".join([r"$\ell_1$", r"$\ell_2$"] * n))]
    for method, color, label in (("qalsh4c", "cq", "QALSH4C"), ("uniform", "cu", "Uniform"),
                                 ("quadtree", "ct", "Quadtree")):
        coords = " ".join(f"({x},{v:.3f})" for x, v in bars[method])
        out.append(r"\addplot[fill=%s, draw=white, line width=0.3pt] coordinates {%s};" % (color, coords) + "\n")
        out.append(r"\addlegendentry{%s}" % label + "\n")
    for x in crosses:
        out.append(r"\node[ct, font=\scriptsize, inner sep=0pt] at (axis cs:%.2f,%g) {$\times$};" % (x, YMIN * 1.6) + "\n")
    for x, name in labels:
        out.append(r"\node[font=\small, anchor=north] at (axis cs:%.1f,%g) [yshift=-16pt] {%s};" % (x, YMIN, name) + "\n")
    out.append("\\end{axis}\n")
    if placeholder:
        out.append(r"\node[red, opacity=0.45, font=\Huge\bfseries] at (current bounding box.center) {PLACEHOLDER};"
                   + "\n")
    out.append("\\end{tikzpicture}\n\\end{document}\n")
    with open(out_path, "w") as f:
        f.write("".join(out))


def write_column(out_path: str, rows: dict, datasets: list[str], placeholder: bool) -> None:
    """One column wide: an l1 panel above an l2 panel, datasets along x, three bars per dataset.

    Bars are mean errors, a whisker from each bar reaches the largest error of that method, and a dashed line marks
    eps = 10%.
    """
    n = len(datasets)
    ymax = 60.0
    out = [r"""\documentclass[border=3pt]{standalone}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepgfplotslibrary{groupplots}
\definecolor{cq}{HTML}{2A78D6}
\definecolor{cu}{HTML}{EB6834}
\definecolor{ct}{HTML}{1BAF7A}
%% Tick labels are expanded, so the arrow must not expand.
\protected\def\arrowto{\ensuremath{\to}}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
    group style={group size=1 by 2, vertical sep=0.35cm, x descriptions at=edge bottom},
    width=8.6cm, height=3.6cm,
    ymode=log, log origin=infty, ymin=%g, ymax=%g,
    xmin=-0.6, xmax=%g,
    xtick={%s},
    major x tick style={draw=none},
    ytick={0.1,1,10}, yticklabels={0.1,1,10}, tick label style={font=\footnotesize},
    ylabel style={font=\small}, ymajorgrids, grid style={black!12},
    axis x line*=bottom, axis y line*=left, clip=false,
]
""" % (YMIN, ymax, n - 0.4, ",".join(str(k) for k in range(n)))]
    for p in (1, 2):
        opts = [r"ylabel={Error, $\ell_%d$ (\%%)}" % p, "ybar=0pt", "bar width=0.24"]
        if p == 2:
            # Dataset names only under the bottom panel (set here: math in the group options is expanded early).
            opts.append("xticklabels={%s}" % ",".join(NAME.get(d, d).replace(r"$\to$", r"\arrowto{}")
                                                       for d in datasets))
            opts.append(r"xticklabel style={font=\footnotesize, rotate=30, anchor=north east, inner sep=1pt}")
        else:
            opts.append("xticklabels={}")
        if p == 1:
            opts.append(r"legend style={draw=none, fill=none, font=\small, at={(0.5,1.04)}, anchor=south,"
                        r" legend columns=4, /tikz/every even column/.append style={column sep=5pt}}")
        out.append(r"\nextgroupplot[" + ", ".join(opts) + "]\n")
        crosses = []
        largest = []
        for i, (method, color, label) in enumerate((("qalsh4c", "cq", "QALSH4C"), ("uniform", "cu", "Uniform"),
                                                    ("quadtree", "ct", "Quadtree"))):
            pts = []
            for k, ds in enumerate(datasets):
                r = rows[f"{ds}_l{p}"]
                if method in r:
                    pts.append((k, 100 * r[method]["mean"]))
                    # Bars of one group sit at -w, 0 and +w around the group (bar width w = 0.24, no gap).
                    largest.append((k + (i - 1) * 0.24, 100 * r[method]["mean"], 100 * r[method]["max"]))
                elif method == "quadtree":
                    crosses.append(k + 0.25)
            # area legend: one swatch per entry instead of the two small bars of the ybar legend.
            out.append(r"\addplot[fill=%s, draw=white, line width=0.3pt, area legend] coordinates {%s};" % (
                color, " ".join(f"({x},{v:.3f})" for x, v in pts)) + "\n")
            if p == 1:
                out.append(r"\addlegendentry{%s}" % label + "\n")
        if p == 1:
            out.append(r"\addlegendimage{legend image code/.code={\draw[black!75, line width=0.5pt] (0.15cm,-0.1cm) --"
                       r" (0.15cm,0.12cm) (0.07cm,0.12cm) -- (0.23cm,0.12cm);}}\addlegendentry{Largest}" + "\n")
        # Whiskers from the top of each bar to the largest error, with a cap.
        for x, top, v in largest:
            out.append(r"\draw[black!75, line width=0.5pt] (axis cs:%.2f,%.4f) -- (axis cs:%.2f,%.4f)"
                       r" (axis cs:%.2f,%.4f) -- (axis cs:%.2f,%.4f);" % (x, top, x, v, x - 0.07, v, x + 0.07, v) + "\n")
        out.append(r"\draw[black!60, dashed, line width=0.6pt] (axis cs:-0.6,10) -- (axis cs:%g,10);" % (n - 0.4)
                   + "\n")
        # The bars cover the x axis line, so draw the baseline again on top of them.
        out.append(r"\draw[black] (axis cs:-0.6,%g) -- (axis cs:%g,%g);" % (YMIN, n - 0.4, YMIN) + "\n")
        out.append(r"\node[black!65, font=\scriptsize, anchor=south, inner sep=1.5pt] at (axis cs:2.5,10)"
                   r" {$\epsilon=10\%$};" + "\n")
        for x in crosses:
            out.append(r"\node[ct, font=\scriptsize, inner sep=0pt] at (axis cs:%.2f,%g) {$\times$};" % (x, YMIN * 1.6)
                       + "\n")
    out.append("\\end{groupplot}\n")
    if placeholder:
        out.append(r"\node[red, opacity=0.45, font=\Huge\bfseries] at (current bounding box.center) {PLACEHOLDER};"
                   + "\n")
    out.append("\\end{tikzpicture}\n\\end{document}\n")
    with open(out_path, "w") as f:
        f.write("".join(out))


if __name__ == "__main__":
    main()
