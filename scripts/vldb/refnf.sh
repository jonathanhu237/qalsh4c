#!/usr/bin/env bash
# VLDB v4 phase after nofilter.sh: the batched scan of Sect. 4.3 against the plain implementation of the same order,
# one entry at a time from a heap (--qalsh-scan-order distance-reference), both without the bfloat16 filter, as in
# sysabl.sh: five paired seeds (the first five of ablation.sh) per workload and norm, interleaved, capped at $CAP s, with
# the md5 of each run's crude distances. On DBpedia, where every reference run of sysabl.sh hit the cap, one seed.
# Usage (from $V/code/scripts/vldb): nohup bash refnf.sh > /dev/null 2>&1 &
set -u
V3=/home/jonathanhu237/qalsh4c-results/vldb-v3-20261127
export VLDB_V=/home/jonathanhu237/qalsh4c-results/vldb-v4-nofilter-20261130
export VLDB_BIN=$V3/bin/qalsh4c
export VLDB_KAPPA=$V3/kappa.txt
export QALSH4C_COMPRESSED_FILTER=0
source $(dirname $(readlink -f $0))/common.sh
until grep -q "^v4 done" $V/progress.log; do sleep 60; done
OUT=$V/refscan.txt
CAP=300
[ -s $OUT ] || echo "# dataset norm setting rep T total_ms index_ms queries_ms weights_ms D/C crude_md5 stats" > $OUT
echo "refnf start $(date +%H:%M) load $(cut -d' ' -f1-3 /proc/loadavg) filter=$QALSH4C_COMPRESSED_FILTER" >> $V/progress.log
W=$V/work-refnf
for ds in p53 trevi notredame enron flickr2coco coco2flickr dbpedia1m; do
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  reps="1 2 3 4 5"; [ $ds = dbpedia1m ] && reps="1"
  for p in 1 2; do
    ex=$(exact_file $ds $p)
    T=$(tval $p)
    for rep in $reps; do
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
echo "refnf done $(date +%H:%M)" >> $V/progress.log
