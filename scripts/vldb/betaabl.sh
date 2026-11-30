#!/usr/bin/env bash
# VLDB v4 phase after refnf.sh: ablation of QALSH's budget fraction beta, which sets (m, l) through Eq. (4) and nothing
# else once condition T2 is gone. At fixed c = 2, delta_Q = 1/e and gamma = c^1.5 (so theta = 2 gamma / w is fixed),
# five settings per norm: beta = 100/n_B (QALSH's own, m depends on |B|), 0.5, 1 (the default), 1.5, and the clamp
# phi_beta = 0 ("beta = 2"). Each setting runs with its own certified T. Three paired seeds (1001 to 1003, as the first
# three of ablation.sh) per workload and norm, cold, 24 threads, capped at $CAP s, filter off. It first builds the
# source with the --qalsh-lines/--qalsh-threshold overrides, runs ctest, and checks that the default path returns the
# same crude distances as the frozen v3 binary with the filter off.
# Usage (from the snapshot $V/code/scripts/vldb): nohup bash betaabl.sh > /dev/null 2>&1 &
set -u
V3=/home/jonathanhu237/qalsh4c-results/vldb-v3-20261127
export VLDB_V=/home/jonathanhu237/qalsh4c-results/vldb-v4-nofilter-20261130
export VLDB_BIN=$V3/bin/qalsh4c
export VLDB_KAPPA=$V3/kappa.txt
export QALSH4C_COMPRESSED_FILTER=0
source $(dirname $(readlink -f $0))/common.sh
until grep -q "^refnf done" $V/progress.log; do sleep 60; done
SRC=/home/jonathanhu237/code/qalsh4c
NEW=$V/bin/qalsh4c-ml
OUT=$V/betaabl.txt
KOUT=$V/betaabl_kappa.txt
CAP=300
ALL="p53 trevi notredame enron flickr2coco coco2flickr dbpedia1m"
mkdir -p $V/bin
echo "betaabl start $(date +%H:%M) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $V/progress.log

# (1) Build and test the source with the overrides.
{
  cd $SRC &&
  cmake --preset release -B build/release-ml -DBUILD_TESTING=ON > $V/logs/ml-cmake.log 2>&1 &&
  cmake --build $SRC/build/release-ml -j 24 > $V/logs/ml-build.log 2>&1 &&
  ctest --test-dir $SRC/build/release-ml -j 12 > $V/logs/ml-ctest-release.log 2>&1 &&
  cmake --preset dev -B build/dev-ml > $V/logs/ml-cmake-dev.log 2>&1 &&
  cmake --build $SRC/build/dev-ml -j 24 > $V/logs/ml-build-dev.log 2>&1 &&
  ctest --test-dir $SRC/build/dev-ml -j 12 > $V/logs/ml-ctest-dev.log 2>&1 &&
  cp $SRC/build/release-ml/qalsh4c $NEW
} || { echo "betaabl build or ctest failed" >> $V/progress.log; exit 1; }
cd $(dirname $(readlink -f $0))
echo "betaabl build ok md5 $(md5sum < $NEW | cut -c1-12); $(grep 'tests passed' $V/logs/ml-ctest-release.log);" \
  "dev: $(grep 'tests passed' $V/logs/ml-ctest-dev.log)" >> $V/progress.log

# (2) The default path of the new binary, and the override at the default (m, l), must return the crude distances of
#     the frozen binary with the filter off.
W=$V/work-betaabl
for ds in p53 trevi; do
  for p in 1 2; do
    ml=$([ $p = 1 ] && echo "36 18" || echo "17 12"); set -- $ml
    sums=""
    for run in frozen new override; do
      fresh $ds $W
      case $run in
        frozen) b=$BIN; o="" ;;
        new) b=$NEW; o="" ;;
        override) b=$NEW; o="--qalsh-lines $1 --qalsh-threshold $2" ;;
      esac
      $b -T 24 --seed 1001 $o estimate -p $p -d $W --direction ab sampling -n $(tval $p) --use-cache qalsh -c 2 \
        > $V/logs/betaabl-check-$ds-$p-$run.log 2>&1
      sums="$sums $run=$(md5sum < $W/l${p}_qalsh_weights_A.bin | cut -c1-12)"
    done
    echo "betaabl check $ds l$p$sums" >> $V/progress.log
  done
done

# (3) (m, l) of each setting from Eq. (4) at c = 2, delta_Q = 1/e (QALSH's rule; beta = 100/n_B depends on |B|).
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
[ -s $OUT ] || echo "# dataset norm setting m l rep T total_ms index_ms queries_ms weights_ms D/C crude_md5 stats" > $OUT
[ -s $KOUT ] || echo "# norm m l T kappa_up" > $KOUT
certify() {  # norm m l -> T (and one line in $KOUT)
  local p=$1 m=$2 l=$3 out t k
  t=$(awk -v p=$p -v m=$m -v l=$l '$1 == p && $2 == m && $3 == l {print $4}' $KOUT)
  if [ -z "$t" ]; then
    out=$($NEW --qalsh-lines $m --qalsh-threshold $l kappa -p $p -c 2 -e 0.1 2>&1)
    t=$(echo "$out" | grep "^T " | grep -o "T=[0-9]*" | head -1 | cut -d= -f2)
    k=$(echo "$out" | grep -o "kappa_up=[0-9.]*" | head -1 | cut -d= -f2)
    echo "$p $m $l $t $k" >> $KOUT
  fi
  echo $t
}

# (4) The grid: per workload and norm, the three seeds interleave the five settings.
for ds in $ALL; do
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  n=$(nb $ds)
  for p in 1 2; do
    ex=$(exact_file $ds $p)
    for rep in 1 2 3; do
      for spec in qalsh:$(python3 -c "print(100/$n)") b05:0.5 b1:1 b15:1.5 b2:2; do
        label=${spec%%:*}; beta=${spec#*:}
        set -- $(mlof $p $beta); m=$1; l=$2
        grep -q "^$ds $p $label $m $l $rep " $OUT && continue
        # A setting that hit the cap on an earlier seed of this cell is not run again.
        if grep -q "^$ds $p $label $m $l [0-9]* [0-9]* >" $OUT; then
          echo "$ds $p $label $m $l $rep - >${CAP}000 - - - - - skipped" >> $OUT; continue
        fi
        T=$(certify $p $m $l)
        [ -n "$T" ] || { echo "betaabl kappa failed $p $m $l" >> $V/progress.log; continue; }
        fresh $ds $W
        log=$V/logs/betaabl-$ds-$p-$label-$rep.log
        if timeout $CAP $NEW -T 24 --seed $((1000 + rep)) --qalsh-lines $m --qalsh-threshold $l estimate -p $p -d $W \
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
echo "betaabl done $(date +%H:%M)" >> $V/progress.log
