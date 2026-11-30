#!/usr/bin/env bash
# Peak resident memory of QALSH4C without the bfloat16 filter (QALSH4C_COMPRESSED_FILTER=0, so the index keeps no
# bfloat16 copy of B), as memory.sh measures it with the filter, once per dataset and norm.
# Usage (from $V/code/scripts/vldb): nohup bash memnf.sh p53 trevi ... > /dev/null 2>&1 &
set -u
export VLDB_V=/home/jonathanhu237/qalsh4c-results/vldb-v3-20261127
export VLDB_BIN=$VLDB_V/bin/qalsh4c
export VLDB_KAPPA=$VLDB_V/kappa.txt
source $(dirname $(readlink -f $0))/common.sh
OUT=$V/memory_nofilter.txt
[ -s $OUT ] || echo "# dataset norm method max_rss_kb wall_s" > $OUT
W=$V/work-memnf
echo "memnf start $(date +%H:%M)" >> $V/progress.log
for ds in "$@"; do
  for p in 1 2; do
    grep -q "^$ds $p qalsh4c-nofilter " $OUT && continue
    fresh $ds $W
    log=$V/logs/memnf-$ds-$p.log
    QALSH4C_COMPRESSED_FILTER=0 /usr/bin/time -v $BIN -T 24 --initial-radius $R0 estimate -p $p -d $W --direction ab \
      sampling -n $(tval $p) --use-cache qalsh -c 2 > $log 2>&1
    echo "$ds $p qalsh4c-nofilter $(grep 'Maximum resident' $log | awk '{print $NF}') $(tc $log)" >> $OUT
  done
done
rm -rf $W
echo "memnf done $(date +%H:%M)" >> $V/progress.log
