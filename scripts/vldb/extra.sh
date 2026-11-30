#!/usr/bin/env bash
# VLDB extra phase (2026-11-30), with the frozen v3 binary and the protocol of the cost phase (realcost.sh): the exact
# scan three times at 12 and 24 threads, QALSH4C 20 times cold at 24 threads with the certified T.
#  1. Dimension sweep: DBpedia 20,000 x 200,000 (dbpedia3072-b200k-A20000) truncated to its first d coordinates and
#     renormalized, as text-embedding-3-large allows, for d = 256, 512, 1024, 2048, and the full 3,072.
#  2. A pair of different collections: all 100,801 Trevi patches to all 104,192 Notre Dame patches (4,096-d), plus
#     the 50-rerun randomness test of randomness.sh.
# Usage (from the v3 snapshot $V/code/scripts/vldb): nohup bash extra.sh > /dev/null 2>&1 &
set -u
export VLDB_V=/home/jonathanhu237/qalsh4c-results/vldb-v3-20261127
export VLDB_BIN=$VLDB_V/bin/qalsh4c
export VLDB_KAPPA=$VLDB_V/kappa.txt
source $(dirname $(readlink -f $0))/common.sh
X=$V/extra
mkdir -p $X/data $X/randomness
OUT=$X/cost.txt
[ -s $OUT ] || echo "# dataset norm threads rep method total_ms index_ms queries_ms weights_ms D/C estimate stats" > $OUT
echo "extra start $(date +%H:%M) binary md5 $(md5sum < $BIN | cut -c1-12) load $(uptime | sed 's/.*load average: //')" \
  >> $V/progress.log
est() { grep "Estimated Distance" $1 | sed "s/.*: //"; }

# Truncated DBpedia sets.
BASE=~/datasets/qalsh4c/dbpedia3072-b200k-A20000
for d in 256 512 1024 2048; do
  out=$X/data/dbpedia-d$d
  [ -s $out/metadata.json ] && continue
  mkdir -p $out
  python3 - $BASE $out $d <<'EOF'
import json, sys
import numpy as np
base, out, d = sys.argv[1], sys.argv[2], int(sys.argv[3])
meta = json.load(open(f"{base}/metadata.json"))
dim = meta["num_dimensions"]
for name in ("A", "B"):
    x = np.fromfile(f"{base}/{name}.bin", dtype=np.float32).reshape(-1, dim)[:, :d].astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x.astype(np.float32).tofile(f"{out}/{name}.bin")
meta["num_dimensions"] = d
meta["chamfer_distances"] = {"l1": {"ab": None, "ba": None}, "l2": {"ab": None, "ba": None}}
json.dump(meta, open(f"{out}/metadata.json", "w"), indent=4)
EOF
done
for d in 256 512 1024 2048; do DIR[dbpedia-d$d]=$X/data/dbpedia-d$d; done
DIR[dbpedia-d3072]=$BASE

# The pair: both collections whole (each was shuffled once when its split was built).
P=$X/data/trevi2notredame
if [ ! -s $P/metadata.json ]; then
  mkdir -p $P
  cat ~/datasets/qalsh4c/trevi-a20k/A.bin ~/datasets/qalsh4c/trevi-a20k/B.bin > $P/A.bin
  cat ~/datasets/qalsh4c/notredame-a20k/A.bin ~/datasets/qalsh4c/notredame-a20k/B.bin > $P/B.bin
  python3 -c "
import json
na = sum(json.load(open('/home/jonathanhu237/datasets/qalsh4c/trevi-a20k/metadata.json'))['num_points'].values())
nb = sum(json.load(open('/home/jonathanhu237/datasets/qalsh4c/notredame-a20k/metadata.json'))['num_points'].values())
json.dump({'num_dimensions': 4096, 'num_points': {'a': na, 'b': nb},
           'chamfer_distances': {'l1': {'ab': None, 'ba': None}, 'l2': {'ab': None, 'ba': None}}},
          open('$P/metadata.json', 'w'), indent=4)"
fi
DIR[trevi2notredame]=$P

cost() {  # dataset
  local ds=$1 p ex threads rep log W=$X/work
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  for p in 1 2; do
    ex=$(exact_file $ds $p)
    for threads in 12 24; do
      for rep in 1 2 3; do
        grep -q "^$ds $p $threads $rep exact " $OUT && continue
        log=$X/cost-$ds-$p-$threads-$rep-exact.log
        $BIN -T $threads estimate -p $p -d ${DIR[$ds]} --direction ab ann linear_scan > $log 2>&1
        echo "$ds $p $threads $rep exact $(tc $log) - - - - $(est $log)" >> $OUT
      done
    done
    for rep in $(seq 1 $QALSH_RUNS); do
      grep -q "^$ds $p 24 $rep qalsh4c " $OUT && continue
      fresh $ds $W
      log=$X/cost-$ds-$p-24-$rep-qalsh4c.log
      $BIN -T 24 --initial-radius $R0 estimate -p $p -d $W --direction ab sampling -n $(tval $p) --use-cache qalsh \
        -c 2 > $log 2>&1
      st=$(grep "QALSH stats" $log | sed "s/.*QALSH stats: //")
      echo "$ds $p 24 $rep qalsh4c $(tc $log) $(field index_ms $log) $(field queries_ms $log) $(field weights_ms $log)" \
           "$(dch $W/l${p}_qalsh_weights_A.bin $ex) $(est $log) [$st]" >> $OUT
    done
  done
  rm -rf $W
  echo "extra cost done $ds $(date +%H:%M)" >> $V/progress.log
}

for d in 256 512 1024 2048 3072; do cost dbpedia-d$d; done
cost trevi2notredame
for p in 1 2; do
  [ -s $X/randomness/trevi2notredame_l$p.jsonl ] && continue
  python3 $SCRIPTS/failure_rate.py --binary $BIN --dataset $P --exact $(exact_file trevi2notredame $p) --norm $p \
    --runs 50 --eps 0.3 0.1 --initial-radius $R0 --out $X/randomness/trevi2notredame_l$p.jsonl \
    --weights-dir $X/randomness/weights/trevi2notredame_l$p >> $X/randomness.log 2>&1 \
    || echo "extra randomness failed $p" >> $V/progress.log
done
echo "extra done $(date +%H:%M)" >> $V/progress.log
