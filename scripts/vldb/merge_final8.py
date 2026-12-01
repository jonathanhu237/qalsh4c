"""Merge the results of the final eight datasets into one run directory for the summaries and figures of the paper.

Old datasets come from the runs the paper already uses: v4 (filter off) for every timed QALSH4C row, the cost, memory,
ablation, c sweep, beta and plain-scan files, and the equal-time budgets; v3 for the randomness runs, the error
tolerance sweep and the ANN comparison (none of them depends on the bfloat16 filter). New datasets come from v5, run
with the same binary and settings.
usage: merge_final8.py OUT_DIR
"""
import json
import os
import sys

OUT = sys.argv[1]
R = "/home/jonathanhu237/qalsh4c-results"
V3, V4, V5 = f"{R}/vldb-v3-20261127", f"{R}/vldb-v4-nofilter-20261130", f"{R}/vldb-v5-cifar-20261201"
OLD = ["p53", "trevi", "coco2flickr", "dbpedia1m", "enron"]
NEW = ["cifar10-stylegan2", "cifar10-iddpm", "cifar10-wgangp"]
os.makedirs(OUT, exist_ok=True)


def rows(path, keep):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        if line.split()[0] in keep:
            out.append(line)
    return out


def header(path):
    if not os.path.exists(path):
        return ""
    first = open(path).readline()
    return first if first.startswith("#") else ""


# Whitespace tables whose first column is the dataset.
for name in ("cost.txt", "memory.txt", "ablation.txt", "csweep.txt", "betaabl.txt", "refscan.txt",
             "equal_time_check.txt"):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(header(os.path.join(V4, name)))
        f.writelines(rows(os.path.join(V4, name), OLD) + rows(os.path.join(V5, name), NEW))

# JSON lines whose "dataset" field names the dataset.
def jl(path, keep):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path):
        # Some lines carry two "dataset" keys (the short name first, then the directory name); use the first.
        if line.strip() and json.loads(line, object_pairs_hook=lambda kv: dict(reversed(kv))).get("dataset") in keep:
            out.append(line if line.endswith("\n") else line + "\n")
    return out


with open(os.path.join(OUT, "faiss.jsonl"), "w") as f:
    f.writelines(jl(os.path.join(V4, "faiss.jsonl"), OLD) + jl(os.path.join(V5, "faiss.jsonl"), NEW))
os.makedirs(os.path.join(OUT, "epsweep"), exist_ok=True)
with open(os.path.join(OUT, "epsweep", "epsweep.jsonl"), "w") as f:
    f.writelines(jl(os.path.join(V3, "epsweep", "epsweep.jsonl"), OLD) + jl(os.path.join(V5, "epsweep", "epsweep.jsonl"), NEW))
os.makedirs(os.path.join(OUT, "ann"), exist_ok=True)
with open(os.path.join(OUT, "ann", "anncmp.jsonl"), "w") as f:
    f.writelines(jl(os.path.join(V3, "ann", "anncmp.jsonl"), OLD) + jl(os.path.join(V5, "ann", "anncmp.jsonl"), NEW))

# Equal-time results, keyed by "<dataset>_l<norm>".
eq = {}
for path, keep in ((os.path.join(V4, "time_accuracy_timed.json"), OLD), (os.path.join(V5, "time_accuracy_timed.json"), NEW)):
    if not os.path.exists(path):
        continue
    for k, v in json.load(open(path)).items():
        if k.rsplit("_l", 1)[0] in keep:
            eq[k] = v
json.dump(eq, open(os.path.join(OUT, "time_accuracy_timed.json"), "w"), indent=1)

# Randomness runs: one JSON-lines file per dataset and norm.
os.makedirs(os.path.join(OUT, "randomness"), exist_ok=True)
for ds in OLD + NEW:
    src = V3 if ds in OLD else V5
    for p in (1, 2):
        dst = os.path.join(OUT, "randomness", f"{ds}_l{p}.jsonl")
        if not os.path.lexists(dst):
            os.symlink(os.path.join(src, "randomness", f"{ds}_l{p}.jsonl"), dst)
for name in ("kappa.txt",):
    dst = os.path.join(OUT, name)
    if not os.path.exists(dst):
        os.symlink(os.path.join(V3, name), dst)

for name in sorted(os.listdir(OUT)):
    p = os.path.join(OUT, name)
    if os.path.isfile(p):
        print(name, sum(1 for _ in open(p)))
print("datasets:", OLD + NEW)
