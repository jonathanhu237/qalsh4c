#!/usr/bin/env bash
# VLDB phase after v3: the exponent of the stopping ratio. At c = 2, gamma = c^1.25 and c^1.75 run on every dataset and
# norm with the binary, T table and seeds of the v3 ablation, so together with gamma = c, c^1.5 and c^2 there they give
# five paired points of gamma = c^x. Usage: nohup bash gsweep.sh > /dev/null 2>&1 &
set -u
export VLDB_V=/home/jonathanhu237/qalsh4c-results/vldb-v3-20261127
export VLDB_BIN=$VLDB_V/bin/qalsh4c
export VLDB_KAPPA=$VLDB_V/kappa.txt
export VLDB_ROUNDEND_EXTRA="--qalsh-mid-round-ratio 0"
D=$(dirname $(readlink -f $0))
source $D/common.sh
ALL="p53 trevi notredame enron flickr2coco coco2flickr dbpedia1m"
echo "gsweep start $(date +%H:%M) binary md5 $(md5sum < $BIN | cut -c1-12) load $(cut -d' ' -f1-3 /proc/loadavg)" \
  >> $V/progress.log
# Certified kappa and T of the two ratios, appended to the v3 table in its format.
for g in g125:$G125 g175:$G175; do
  label=${g%%:*} r=${g#*:}
  grep -q "^$label " $KAPPA && continue
  for p in 1 2; do
    out=$($BIN --qalsh-continuous-ratio $r kappa -p $p -c 2 -e 0.1) || { echo "kappa failed $label $p" >> $V/progress.log; continue; }
    echo "$out" >> $V/logs/kappa.log
    k=$(echo "$out" | grep -o "kappa_up=[0-9.]*" | cut -d= -f2)
    ml=$(echo "$out" | grep -o " m=[0-9]* l=[0-9]*")
    echo "$out" | grep "^T " | while read -r _ e _ t; do echo "$label norm=$p c=2 $e $t kappa_up=$k$ml"; done >> $KAPPA
  done
done
echo "kappa: $(grep '^g1[27]5 ' $KAPPA | awk '{print $1, $2, $5}' | tr '\n' ';')" >> $V/progress.log
ABL_RULES="g125 g175" bash $D/ablation.sh $ALL
echo "gsweep done $(date +%H:%M)" >> $V/progress.log
