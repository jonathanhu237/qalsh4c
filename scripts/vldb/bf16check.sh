#!/usr/bin/env bash
# Check of the underflow guard in the bfloat16 filter (2026-11-30). The guard leaves every positive limit below 2^-100
# to the exact kernel; for L2 the limit is a squared distance, so it can fire only while the best distance is below
# 2^-50. Every d(a, B) of the seven workloads is far above that except the sources with d(a, B) = 0, so
# (1) checks that no such source has a target at a distance in (0, 2^-50); then the guard never fires on these
# workloads, for any projections. (2) builds the guarded source and runs ctest (release and dev); (3) runs the frozen
# v3 binary and the guarded one with the same seeds and checks that the crude distances are bit-identical.
# Waits for the extra phase (extra.sh) so its timings are not disturbed.
# Usage (from $V/code/scripts/vldb): nohup bash bf16check.sh > /dev/null 2>&1 &
set -u
export VLDB_V=/home/jonathanhu237/qalsh4c-results/vldb-v3-20261127
export VLDB_BIN=$VLDB_V/bin/qalsh4c
export VLDB_KAPPA=$VLDB_V/kappa.txt
source $(dirname $(readlink -f $0))/common.sh
until grep -q "^extra done" $V/progress.log; do sleep 60; done
OUT=$V/bf16check.txt
SRC=/home/jonathanhu237/code/qalsh4c
echo "bf16check start $(date +%H:%M)" >> $V/progress.log
echo "# bf16check $(date)" > $OUT

# (1) Near duplicates of the sources with d(a, B) = 0.
for ds in notredame flickr2coco coco2flickr; do
  python3 - ${DIR[$ds]} $F/exact/${ds}_l1.bin $ds >> $OUT 2>&1 <<'EOF'
import json, sys
import numpy as np
d, exact, name = sys.argv[1], sys.argv[2], sys.argv[3]
dim = json.load(open(f"{d}/metadata.json"))["num_dimensions"]
a = np.fromfile(f"{d}/A.bin", dtype=np.float32).reshape(-1, dim)
b = np.fromfile(f"{d}/B.bin", dtype=np.float32).reshape(-1, dim)
zero = np.flatnonzero(np.fromfile(exact, dtype=np.float64) == 0)
small = 2.0 ** -50
worst = {1: np.inf, 2: np.inf}
count = {1: 0, 2: 0}
for i in zero:
    for start in range(0, b.shape[0], 20000):
        diff = np.abs(b[start:start + 20000].astype(np.float64) - a[i].astype(np.float64))
        for p, dist in ((1, diff.sum(axis=1)), (2, np.sqrt((diff * diff).sum(axis=1)))):
            pos = dist[dist > 0]
            if pos.size:
                worst[p] = min(worst[p], pos.min())
            count[p] += int(((dist > 0) & (dist < small)).sum())
print(f"neardup {name} sources_with_zero={zero.size} l1_min_positive={worst[1]:.4g} l1_below_2^-50={count[1]} "
      f"l2_min_positive={worst[2]:.4g} l2_below_2^-50={count[2]}")
EOF
done

# (2) Build and test the guarded source.
NEW=$V/bin/qalsh4c-bf16
{
  cd $SRC &&
  cmake --preset release -B build/release-bf16 -DBUILD_TESTING=ON > $V/logs/bf16-cmake.log 2>&1 &&
  cmake --build $SRC/build/release-bf16 -j 24 > $V/logs/bf16-build.log 2>&1 &&
  ctest --test-dir $SRC/build/release-bf16 -j 12 > $V/logs/bf16-ctest-release.log 2>&1 &&
  cmake --preset dev -B build/dev-bf16 > $V/logs/bf16-cmake-dev.log 2>&1 &&
  cmake --build $SRC/build/dev-bf16 -j 24 > $V/logs/bf16-build-dev.log 2>&1 &&
  ctest --test-dir $SRC/build/dev-bf16 -j 12 > $V/logs/bf16-ctest-dev.log 2>&1 &&
  cp $SRC/build/release-bf16/qalsh4c $NEW
} || { echo "bf16check build or ctest failed" >> $V/progress.log; echo "build or ctest failed" >> $OUT; exit 1; }
echo "ctest release: $(grep 'tests passed' $V/logs/bf16-ctest-release.log)" >> $OUT
echo "ctest dev: $(grep 'tests passed' $V/logs/bf16-ctest-dev.log)" >> $OUT
echo "binary md5 $(md5sum < $NEW | cut -c1-12)" >> $OUT

# (3) Paired runs of both binaries.
W=$V/work-bf16
for ds in p53 trevi notredame enron flickr2coco coco2flickr dbpedia1m; do
  for p in 1 2; do
    for seed in 1001 1002; do
      for which in old new; do
        bin=$BIN; [ $which = new ] && bin=$NEW
        fresh $ds $W-$which
        $bin -T 24 --seed $seed --initial-radius $R0 estimate -p $p -d $W-$which --direction ab sampling \
          -n $(tval $p) --use-cache qalsh -c 2 > $V/logs/bf16-$ds-$p-$seed-$which.log 2>&1
      done
      same=no; cmp -s $W-old/l${p}_qalsh_weights_A.bin $W-new/l${p}_qalsh_weights_A.bin && same=yes
      eo=$(grep "Estimated Distance" $V/logs/bf16-$ds-$p-$seed-old.log | sed "s/.*: //")
      en=$(grep "Estimated Distance" $V/logs/bf16-$ds-$p-$seed-new.log | sed "s/.*: //")
      echo "pair $ds l$p seed=$seed crude_identical=$same estimate_old=$eo estimate_new=$en" >> $OUT
    done
  done
done
rm -rf $W-old $W-new
echo "bf16check done $(date +%H:%M) identical $(grep -c 'crude_identical=yes' $OUT)/28" >> $V/progress.log
