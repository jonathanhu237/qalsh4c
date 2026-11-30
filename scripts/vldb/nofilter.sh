#!/usr/bin/env bash
# VLDB v4: every timed QALSH4C experiment again with the bfloat16 filter off (QALSH4C_COMPRESSED_FILTER=0, so the index
# keeps no bfloat16 copy of B), with the frozen v3 binary. The filter never changes a crude distance (sysabl.sh: the
# same crude distances on 70 paired runs), so the weights, estimates and errors of v3 stay valid and only the times
# are measured again. Rows without the crude search (exact scan, FAISS, uniform and quadtree weights, ANN indexes)
# and the randomness weights are taken from v3. Phases run in the order of their weight in the paper, the ablation
# last. Usage (from the snapshot $V/code/scripts/vldb): nohup bash nofilter.sh > /dev/null 2>&1 &
set -u
V3=/home/jonathanhu237/qalsh4c-results/vldb-v3-20261127
export VLDB_V=/home/jonathanhu237/qalsh4c-results/vldb-v4-nofilter-20261130
export VLDB_BIN=$V3/bin/qalsh4c
export VLDB_KAPPA=$V3/kappa.txt
export VLDB_ROUNDEND_EXTRA="--qalsh-mid-round-ratio 0"
export QALSH4C_COMPRESSED_FILTER=0
MT=$V3/bin/qalsh4c-mt  # the v3 binary with the quadtree built on 24 threads (quadtree_mt.sh)
mkdir -p $VLDB_V
[ -e $VLDB_V/data ] || ln -s /home/jonathanhu237/qalsh4c-results/vldb-20261124/data $VLDB_V/data
D=$(dirname $(readlink -f $0))
source $D/common.sh
ALL="p53 trevi notredame enron flickr2coco coco2flickr dbpedia1m"
load() { echo "  load $(cut -d' ' -f1-3 /proc/loadavg); top: $(ps -eo pcpu,user,comm --sort=-pcpu | sed -n 2,4p \
  | tr -s ' ' | tr '\n' ';')" >> $V/progress.log; }
echo "v4 start $(date +%H:%M) binary md5 $(md5sum < $BIN | cut -c1-12) filter=$QALSH4C_COMPRESSED_FILTER" >> $V/progress.log
load

# Inputs from v3 that do not depend on the filter.
for f in kappa.txt randomness quadtree exact; do [ -e $V/$f ] || ln -s $V3/$f $V/$f; done
[ -s $V/faiss.jsonl ] || cp $V3/faiss.jsonl $V/faiss.jsonl
[ -s $V/cost.txt ] || grep -v " qalsh4c " $V3/cost.txt > $V/cost.txt
for f in dscaling.txt bscaling.txt threads.txt memory.txt; do
  [ -s $V/$f ] || { head -1 $V3/$f; grep " exact " $V3/$f; } > $V/$f
done
mkdir -p $V/extra
[ -s $V/extra/cost.txt ] || { head -1 $V3/extra/cost.txt; grep " exact " $V3/extra/cost.txt; } > $V/extra/cost.txt

# Cost phase: the QALSH4C rows of realcost.sh (20 cold runs at 24 threads per dataset and norm).
W=$V/work-cost
for ds in $ALL; do
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  for p in 1 2; do
    ex=$(exact_file $ds $p)
    for rep in $(seq 1 $QALSH_RUNS); do
      grep -q "^$ds $p 24 $rep qalsh4c " $V/cost.txt && continue
      fresh $ds $W
      log=$V/logs/cost-$ds-$p-24-$rep-qalsh4c.log
      $BIN -T 24 --initial-radius $R0 estimate -p $p -d $W --direction ab sampling -n $(tval $p) --use-cache qalsh \
        -c 2 > $log 2>&1
      st=$(grep "QALSH stats" $log | sed "s/.*QALSH stats: //")
      echo "$ds $p 24 $rep qalsh4c $(tc $log) $(field index_ms $log) $(field queries_ms $log) $(field weights_ms $log)" \
           "$(dch $W/l${p}_qalsh_weights_A.bin $ex) [$st]" >> $V/cost.txt
    done
  done
done
rm -rf $W
python3 $SCRIPTS/summarize_cost.py $V --json $V/cost_summary.json > $V/cost_summary.txt
echo "cost done $(date +%H:%M)" >> $V/progress.log; load

# Memory: QALSH4C without the copy (memory.sh), and uniform and quadtree sampling at the same T for comparison.
bash $D/memory.sh $ALL
for ds in $ALL; do
  for p in 1 2; do
    for method in uniform quadtree; do
      grep -q "^$ds $p $method " $V/memory.txt && continue
      log=$V/logs/memory-$ds-$p-$method.log
      if [ $method = uniform ]; then
        /usr/bin/time -v $MT -T 24 estimate -p $p -d ${DIR[$ds]} --direction ab sampling -n $(tval $p) uniform \
          > $log 2>&1
      else
        W=$V/work-memq; fresh $ds $W
        /usr/bin/time -v $MT -T 24 estimate -p $p -d $W --direction ab sampling -n $(tval $p) --use-cache quadtree \
          --max-levels 3 > $log 2>&1
      fi
      echo "$ds $p $method $(grep 'Maximum resident' $log | awk '{print $NF}') $(tc $log)" >> $V/memory.txt
    done
  done
done
rm -rf $V/work-memq
echo "memory extra done $(date +%H:%M)" >> $V/progress.log

# Dimension sweep and Trevi -> Notre Dame: the QALSH4C rows of extra.sh.
X3=$V3/extra
for d in 256 512 1024 2048; do DIR[dbpedia-d$d]=$X3/data/dbpedia-d$d; done
DIR[dbpedia-d3072]=~/datasets/qalsh4c/dbpedia3072-b200k-A20000
DIR[trevi2notredame]=$X3/data/trevi2notredame
est() { grep "Estimated Distance" $1 | sed "s/.*: //"; }
W=$V/work-extra
for ds in dbpedia-d256 dbpedia-d512 dbpedia-d1024 dbpedia-d2048 dbpedia-d3072 trevi2notredame; do
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  for p in 1 2; do
    ex=$(exact_file $ds $p)
    for rep in $(seq 1 $QALSH_RUNS); do
      grep -q "^$ds $p 24 $rep qalsh4c " $V/extra/cost.txt && continue
      fresh $ds $W
      log=$V/logs/extra-$ds-$p-24-$rep-qalsh4c.log
      $BIN -T 24 --initial-radius $R0 estimate -p $p -d $W --direction ab sampling -n $(tval $p) --use-cache qalsh \
        -c 2 > $log 2>&1
      st=$(grep "QALSH stats" $log | sed "s/.*QALSH stats: //")
      echo "$ds $p 24 $rep qalsh4c $(tc $log) $(field index_ms $log) $(field queries_ms $log) $(field weights_ms $log)" \
           "$(dch $W/l${p}_qalsh_weights_A.bin $ex) $(est $log) [$st]" >> $V/extra/cost.txt
    done
  done
done
rm -rf $W
echo "extra done $(date +%H:%M)" >> $V/progress.log; load

# Equal time: new budgets from the new QALSH4C times; uniform and quadtree with the 24-thread quadtree binary.
VLDB_BIN=$MT bash $D/equaltime.sh $ALL
OUT=$V/equal_time_check.txt
echo "# dataset norm method threads T time_s budget_s" > $OUT
W=$V/work-eqcheck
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
    $MT -T $threads estimate -p $p -d ${DIR[$ds]} --direction ab sampling -n $t uniform < /dev/null > $log 2>&1
  else
    fresh $ds $W
    $MT -T 24 estimate -p $p -d $W --direction ab sampling -n $t --use-cache quadtree --max-levels 3 \
      < /dev/null > $log 2>&1
  fi
  echo "$ds $p $method $threads $t $(echo "$(tc $log)" | awk '{printf "%.3f", $1 / 1000}') $budget" >> $OUT
done
rm -rf $W
echo "equal-time check done $(date +%H:%M)" >> $V/progress.log; load

bash $D/threads.sh trevi flickr2coco; load
bash $D/dscaling.sh; load
bash $D/bscaling.sh; load
bash $D/csweep.sh $ALL; load
ABL_RULES="cont2 main cont4 within roundend g125 g175" bash $D/ablation.sh $ALL
echo "v4 done $(date +%H:%M)" >> $V/progress.log; load
