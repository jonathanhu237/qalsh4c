#!/usr/bin/env bash
# VLDB phase after v3: Bakshi et al.'s quadtree weights again, now built with all 24 threads like every other method
# (the v3 runs built the quadtree on one thread). The weights are the same as before, which this script checks against
# the v3 files, so only the times change. It reruns the quadtree rows of the cost phase, the quadtree budgets of the
# equal-time phase and the quadtree records of the ANN comparison (now with upper-bound pruning in the sampling stage,
# as in the live runs), and then times every final equal-time T once, to check that it fits in the time of QALSH4C.
# The QALSH4C rows keep the frozen v3 binary; the superseded files stay in superseded-quadtree-1thread.
# Usage: nohup bash quadtree_mt.sh > /dev/null 2>&1 &
set -u
export VLDB_V=/home/jonathanhu237/qalsh4c-results/vldb-v3-20261127
export VLDB_BIN=$VLDB_V/bin/qalsh4c-mt
export VLDB_KAPPA=$VLDB_V/kappa.txt
export VLDB_ROUNDEND_EXTRA="--qalsh-mid-round-ratio 0"
D=$(dirname $(readlink -f $0))
source $D/common.sh
ALL="p53 trevi notredame enron flickr2coco coco2flickr dbpedia1m"
OLD=$V/superseded-quadtree-1thread
echo "quadtree_mt start $(date +%H:%M) binary md5 $(md5sum < $BIN | cut -c1-12) load $(cut -d' ' -f1-3 /proc/loadavg)" \
  >> $V/progress.log
if [ ! -d $OLD ]; then
  mkdir -p $OLD
  cp $V/cost.txt $V/validate.txt $V/time_accuracy_timed.json $V/cost_summary.json $V/ann/anncmp.jsonl $OLD/
  cp -r $V/quadtree $OLD/quadtree
  grep -v " quadtree " $OLD/cost.txt > $V/cost.txt
  grep -v " quadtree " $OLD/validate.txt > $V/validate.txt
  grep -v '"method": "quadtree"' $OLD/anncmp.jsonl > $V/ann/anncmp.jsonl
fi

# Cost phase: one run per dataset and norm at the certified T, as in realcost.sh.
W=$V/work-quadtree
for ds in $ALL; do
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  for p in 1 2; do
    grep -q "^$ds $p 24 1 quadtree " $V/cost.txt && continue
    fresh $ds $W
    log=$V/logs/cost-$ds-$p-quadtree-mt.log
    $BIN -T 24 estimate -p $p -d $W --direction ab sampling -n $(tval $p) --use-cache quadtree --max-levels 3 \
      > $log 2>&1
    echo "$ds $p 24 1 quadtree $(tc $log) - - $(field weights_ms $log)" >> $V/cost.txt
    cmp -s $W/l${p}_quadtree_l3_weights_A.bin $OLD/quadtree/${ds}_l$p.bin \
      || echo "quadtree weights FAILED to match v3 on $ds $p" >> $V/progress.log
  done
done
rm -rf $W
echo "quadtree cost done $(date +%H:%M)" >> $V/progress.log

# Equal time: new quadtree budgets (uniform rows are kept), then recalib.py.
bash $D/equaltime.sh $ALL

# ANN comparison: the quadtree records at every T, with upper-bound pruning.
TS="$(tval 2 main 2 0.2) $(tval 2 main 2 0.1) $(tval 2 main 2 0.05)"
for ds in $ALL; do
  grep -q "\"dataset\": \"$ds\", \"method\": \"quadtree\"" $V/ann/anncmp.jsonl && continue
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  python3 $D/anncmp.py --name $ds --dataset ${DIR[$ds]} --exact $(exact_file $ds 2) --binary $BIN --venv $VENV \
    --out $V/ann --repeats 400 --T $TS --uniform-T 16 64 256 1024 4096 16384 $TS --upper-bounds \
    --quadtree-weights $V/quadtree/${ds}_l2.bin --quadtree-only >> $V/logs/ann-quadtree-$ds.log 2>&1 \
    || echo "ann quadtree FAILED $ds" >> $V/progress.log
done
echo "ann quadtree done $(date +%H:%M)" >> $V/progress.log

# Check of the equal-time protocol: each final T of uniform sampling and quadtree weights, timed once.
OUT=$V/equal_time_check.txt
echo "# dataset norm method threads T time_s budget_s" > $OUT
python3 - $V/time_accuracy_timed.json <<'EOF' | while read -r ds p method threads t budget; do
import json, sys
for key, r in json.load(open(sys.argv[1])).items():
    ds, p = key.rsplit("_l", 1)
    for method in ("uniform", "quadtree"):
        if method in r and r[method].get("T"):
            print(ds, p, method, r[method].get("threads", 24), r[method]["T"], r["budget_s"])
EOF
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  log=$V/logs/eqcheck-$ds-$p-$method.log
  if [ $method = uniform ]; then
    $BIN -T $threads estimate -p $p -d ${DIR[$ds]} --direction ab sampling -n $t uniform < /dev/null > $log 2>&1
  else
    fresh $ds $W
    $BIN -T 24 estimate -p $p -d $W --direction ab sampling -n $t --use-cache quadtree --max-levels 3 \
      < /dev/null > $log 2>&1
  fi
  echo "$ds $p $method $threads $t $(echo "$(tc $log)" | awk '{printf "%.3f", $1 / 1000}') $budget" >> $OUT
done
rm -rf $W
echo "quadtree_mt done $(date +%H:%M)" >> $V/progress.log
