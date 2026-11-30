#!/usr/bin/env bash
# VLDB phase (2026-11-30): what the implementation choices of Sect. 4.3 buy, with the frozen v3 binary. On every workload
# and norm, five paired seeds (the first five of ablation.sh) of three settings of the default rule (gamma = c^1.5):
#   main       slabs and the bfloat16 filter (the default),
#   nofilter   slabs without the bfloat16 filter (QALSH4C_COMPRESSED_FILTER=0),
#   reference  the same scan order one entry at a time (--qalsh-scan-order distance-reference), filter as default.
# All three must return the same crude distances; the md5 of each run's crude distances is recorded to check it.
# Runs after bf16check.sh, stopped at $CAP s like the ablation.
# Usage (from $V/code/scripts/vldb): nohup bash sysabl.sh > /dev/null 2>&1 &
set -u
export VLDB_V=/home/jonathanhu237/qalsh4c-results/vldb-v3-20261127
export VLDB_BIN=$VLDB_V/bin/qalsh4c
export VLDB_KAPPA=$VLDB_V/kappa.txt
source $(dirname $(readlink -f $0))/common.sh
until grep -q "^bf16check done\|bf16check build or ctest failed" $V/progress.log; do sleep 60; done
OUT=$V/sysabl.txt
CAP=300
[ -s $OUT ] || echo "# dataset norm setting rep T total_ms index_ms queries_ms weights_ms D/C crude_md5 stats" > $OUT
echo "sysabl start $(date +%H:%M) load $(uptime | sed 's/.*load average: //')" >> $V/progress.log
W=$V/work-sysabl
for ds in p53 trevi notredame enron flickr2coco coco2flickr dbpedia1m; do
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  for p in 1 2; do
    ex=$(exact_file $ds $p)
    T=$(tval $p)
    for rep in 1 2 3 4 5; do
      for setting in main nofilter reference; do
        grep -q "^$ds $p $setting $rep " $OUT && continue
        env=""; opt=""
        [ $setting = nofilter ] && env="QALSH4C_COMPRESSED_FILTER=0"
        [ $setting = reference ] && opt="--qalsh-scan-order distance-reference"
        fresh $ds $W
        log=$V/logs/sysabl-$ds-$p-$setting-$rep.log
        if env $env timeout $CAP $BIN -T 24 --seed $((1000 + rep)) $opt estimate -p $p -d $W --direction ab \
             sampling -n $T --use-cache qalsh -c 2 > $log 2>&1; then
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
echo "sysabl done $(date +%H:%M)" >> $V/progress.log
