#!/usr/bin/env bash
# FAISS exact search (l2) on the workloads of extra.sh, as realcost.sh runs it on the seven workloads: three repeats at
# 12 and 24 threads each, so their speedups use the faster of our scan and FAISS like Table 4. Waits for sysabl.sh.
# Usage (from $V/code/scripts/vldb): nohup bash faissx.sh > /dev/null 2>&1 &
set -u
export VLDB_V=/home/jonathanhu237/qalsh4c-results/vldb-v3-20261127
export VLDB_BIN=$VLDB_V/bin/qalsh4c
export VLDB_KAPPA=$VLDB_V/kappa.txt
source $(dirname $(readlink -f $0))/common.sh
until grep -q "^sysabl done" $V/progress.log; do sleep 60; done
X=$V/extra
for d in 256 512 1024 2048; do DIR[dbpedia-d$d]=$X/data/dbpedia-d$d; done
DIR[dbpedia-d3072]=~/datasets/qalsh4c/dbpedia3072-b200k-A20000
DIR[trevi2notredame]=$X/data/trevi2notredame
echo "faissx start $(date +%H:%M)" >> $V/progress.log
for ds in dbpedia-d256 dbpedia-d512 dbpedia-d1024 dbpedia-d2048 dbpedia-d3072 trevi2notredame; do
  cat ${DIR[$ds]}/A.bin ${DIR[$ds]}/B.bin > /dev/null
  ex=$(exact_file $ds 2)
  for threads in 12 24; do
    $VENV $SCRIPTS/faiss_exact.py --dataset ${DIR[$ds]} --norm 2 --threads $threads --repeats 3 --exact $ex \
      | while read -r line; do echo "{\"dataset\": \"$ds\", \"norm\": 2, \"threads\": $threads, ${line#\{}"; done \
      >> $X/faiss.jsonl
  done
done
echo "faissx done $(date +%H:%M)" >> $V/progress.log
