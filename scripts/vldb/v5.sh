#!/usr/bin/env bash
# VLDB v5: the three real-vs-generated CIFAR-10 datasets (A = 50,000 real training images, B = 100,000 images of one
# generator, FID Inception-v3 pool3 features, 2048-d) through every experiment of v3/v4, with the settings of v4: the
# frozen v3 binary, its certified T, the bfloat16 filter off, 24 threads. Phases run in the order of their weight in
# the paper. Usage (from the snapshot $V/code/scripts/vldb): nohup bash v5.sh < /dev/null > /dev/null 2>&1 &
set -u
V3=/home/jonathanhu237/qalsh4c-results/vldb-v3-20261127
V4=/home/jonathanhu237/qalsh4c-results/vldb-v4-nofilter-20261130
export VLDB_V=/home/jonathanhu237/qalsh4c-results/vldb-v5-cifar-20261201
export VLDB_BIN=$V3/bin/qalsh4c
export VLDB_KAPPA=$V3/kappa.txt
export VLDB_ROUNDEND_EXTRA="--qalsh-mid-round-ratio 0"
export QALSH4C_COMPRESSED_FILTER=0
MT=$V3/bin/qalsh4c-mt   # the v3 binary with the quadtree built on 24 threads, as in v4
ML=$V4/bin/qalsh4c-ml   # the binary with --qalsh-lines/--qalsh-threshold of the beta ablation (built and checked in v4)
D=$(dirname $(readlink -f $0))
source $D/common.sh
NEW="cifar10-stylegan2 cifar10-iddpm cifar10-wgangp"
load() { echo "  load $(cut -d' ' -f1-3 /proc/loadavg)" >> $V/progress.log; }
echo "v5 start $(date +%H:%M) binary md5 $(md5sum < $BIN | cut -c1-12) filter=$QALSH4C_COMPRESSED_FILTER" >> $V/progress.log
load

# (1) Cost: our exact scan and FAISS (l2) at 12 and 24 threads, 20 cold QALSH4C runs, uniform and quadtree at the same T.
bash $D/realcost.sh $NEW
python3 $SCRIPTS/summarize_cost.py $V --json $V/cost_summary.json > $V/cost_summary.txt
# FAISS for l1 (the first 1,000 source points, as faiss_exact.py does for l1), for the l1 comparison of Sect. 5.1.
for ds in $NEW; do
  for threads in 12 24; do
    $VENV $SCRIPTS/faiss_exact.py --dataset ${DIR[$ds]} --norm 1 --threads $threads --repeats 3 \
      | while read -r line; do echo "{\"dataset\": \"$ds\", \"norm\": 1, \"threads\": $threads, ${line#\{}"; done \
      >> $V/faiss.jsonl
  done
done
echo "faiss l1 done $(date +%H:%M)" >> $V/progress.log; load

# (2) Full randomness: 50 reruns per dataset and norm, then the error tolerance sweep from their crude distances.
bash $D/randomness.sh $NEW; load
mkdir -p $V/epsweep
for ds in $NEW; do
  for p in 1 2; do
    cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
    python3 $D/epsweep.py --name $ds --dataset ${DIR[$ds]} --exact $(exact_file $ds $p) --norm $p --binary $BIN \
      --weights-dir $V/randomness/weights/${ds}_l$p --out $V/epsweep/epsweep.jsonl >> $V/logs/epsweep.log 2>&1 \
      || echo "epsweep failed $ds $p" >> $V/progress.log
  done
done
echo "epsweep done $(date +%H:%M)" >> $V/progress.log; load

# (3) ANN indexes (l2).
bash $D/ann.sh $NEW; load

# (4) Equal time: budgets from the QALSH4C times of (1); uniform and quadtree with the 24-thread quadtree binary.
VLDB_BIN=$MT bash $D/equaltime.sh $NEW
OUT=$V/equal_time_check.txt
[ -s $OUT ] || echo "# dataset norm method threads T time_s budget_s" > $OUT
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

# (5) Memory: exact scan and QALSH4C (memory.sh), and uniform and quadtree sampling at the same T.
bash $D/memory.sh $NEW
for ds in $NEW; do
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
echo "memory extra done $(date +%H:%M)" >> $V/progress.log; load

# (6) Approximation ratio c, then the stopping rules and stopping ratios.
bash $D/csweep.sh $NEW; load
ABL_RULES="cont2 main cont4 within roundend g125 g175" bash $D/ablation.sh $NEW
echo "ablation done v5 $(date +%H:%M)" >> $V/progress.log; load

# (7) The batched scan against the plain heap order (refnf.sh), five paired seeds per dataset and norm, capped.
OUT=$V/refscan.txt
CAP=300
[ -s $OUT ] || echo "# dataset norm setting rep T total_ms index_ms queries_ms weights_ms D/C crude_md5 stats" > $OUT
W=$V/work-refnf
for ds in $NEW; do
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  for p in 1 2; do
    ex=$(exact_file $ds $p)
    T=$(tval $p)
    for rep in 1 2 3 4 5; do
      for setting in main reference; do
        grep -q "^$ds $p $setting $rep " $OUT && continue
        opt=""; [ $setting = reference ] && opt="--qalsh-scan-order distance-reference"
        fresh $ds $W
        log=$V/logs/refnf-$ds-$p-$setting-$rep.log
        if timeout $CAP $BIN -T 24 --seed $((1000 + rep)) $opt estimate -p $p -d $W --direction ab sampling -n $T \
             --use-cache qalsh -c 2 > $log 2>&1; then
          st=$(grep "QALSH stats" $log | sed "s/.*QALSH stats: //")
          echo "$ds $p $setting $rep $T $(tc $log) $(field index_ms $log) $(field queries_ms $log)" \
               "$(field weights_ms $log) $(dch $W/l${p}_qalsh_weights_A.bin $ex)" \
               "$(md5sum < $W/l${p}_qalsh_weights_A.bin | cut -c1-12) [$st]" >> $OUT
        else
          echo "$ds $p $setting $rep $T >${CAP}000 - - - - - exit=$?" >> $OUT
        fi
      done
    done
  done
done
rm -rf $W
echo "refnf done $(date +%H:%M)" >> $V/progress.log; load

# (8) The budget fraction beta (betaabl.sh, grid part only), with the v4 binary and its certified T.
OUT=$V/betaabl.txt
KOUT=$V/betaabl_kappa.txt
[ -s $KOUT ] || cp $V4/betaabl_kappa.txt $KOUT
[ -s $OUT ] || echo "# dataset norm setting m l rep T total_ms index_ms queries_ms weights_ms D/C crude_md5 stats" > $OUT
nb() { python3 -c "import json;print(json.load(open('${DIR[$1]}/metadata.json'))['num_points']['b'])"; }
mlof() {  # norm beta -> "m l"
  python3 - $1 $2 <<'EOF'
import math, sys
p, beta = int(sys.argv[1]), float(sys.argv[2])
c = 2.0
w = 2 * math.sqrt(c) if p == 1 else math.sqrt(8 * c * c * math.log(c) / (c * c - 1))
q = (lambda u: 2 / math.pi * math.atan(u)) if p == 1 else (lambda u: math.erf(u / math.sqrt(2)))
p1, p2 = q(w / 2), q(w / (2 * c))
fb = math.sqrt(max(0.0, math.log(2 / beta))); fq = 1.0
m = math.ceil((fb + fq) ** 2 / (2 * (p1 - p2) ** 2))
xi = fb / fq
print(m, math.ceil((xi * p1 + p2) / (1 + xi) * m))
EOF
}
certify() {  # norm m l -> T (and one line in $KOUT)
  local p=$1 m=$2 l=$3 out t k
  t=$(awk -v p=$p -v m=$m -v l=$l '$1 == p && $2 == m && $3 == l {print $4}' $KOUT)
  if [ -z "$t" ]; then
    out=$($ML --qalsh-lines $m --qalsh-threshold $l kappa -p $p -c 2 -e 0.1 2>&1)
    t=$(echo "$out" | grep "^T " | grep -o "T=[0-9]*" | head -1 | cut -d= -f2)
    k=$(echo "$out" | grep -o "kappa_up=[0-9.]*" | head -1 | cut -d= -f2)
    echo "$p $m $l $t $k" >> $KOUT
  fi
  echo $t
}
W=$V/work-betaabl
for ds in $NEW; do
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  n=$(nb $ds)
  for p in 1 2; do
    ex=$(exact_file $ds $p)
    for rep in 1 2 3; do
      for spec in qalsh:$(python3 -c "print(100/$n)") b05:0.5 b1:1 b15:1.5 b2:2; do
        label=${spec%%:*}; beta=${spec#*:}
        set -- $(mlof $p $beta); m=$1; l=$2
        grep -q "^$ds $p $label $m $l $rep " $OUT && continue
        if grep -q "^$ds $p $label $m $l [0-9]* [0-9]* >" $OUT; then
          echo "$ds $p $label $m $l $rep - >${CAP}000 - - - - - skipped" >> $OUT; continue
        fi
        T=$(certify $p $m $l)
        [ -n "$T" ] || { echo "betaabl kappa failed $p $m $l" >> $V/progress.log; continue; }
        fresh $ds $W
        log=$V/logs/betaabl-$ds-$p-$label-$rep.log
        if timeout $CAP $ML -T 24 --seed $((1000 + rep)) --qalsh-lines $m --qalsh-threshold $l estimate -p $p -d $W \
             --direction ab sampling -n $T --use-cache qalsh -c 2 > $log 2>&1; then
          st=$(grep "QALSH stats" $log | sed "s/.*QALSH stats: //")
          echo "$ds $p $label $m $l $rep $T $(tc $log) $(field index_ms $log) $(field queries_ms $log)" \
               "$(field weights_ms $log) $(dch $W/l${p}_qalsh_weights_A.bin $ex)" \
               "$(md5sum < $W/l${p}_qalsh_weights_A.bin | cut -c1-12) [$st]" >> $OUT
        else
          echo "$ds $p $label $m $l $rep $T >${CAP}000 - - - - - exit=$?" >> $OUT
        fi
      done
    done
  done
  echo "betaabl done $ds $(date +%H:%M)" >> $V/progress.log
done
rm -rf $W
echo "v5 done $(date +%H:%M)" >> $V/progress.log; load
