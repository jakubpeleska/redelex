#!/bin/bash
# R32: later-window and RelBench test-split scoring of the saved From Scratch(all) models,
# one seed per call. Inference only; one GPU per job, the QOS queues the rest.
#   bash logs/rci/x19/later/submit.sh <seed> [dry]
set -euo pipefail
cd ~/git/claude-redelex
S=$1; DRY=${2:-}
L=logs/rci/x19/later
job() {  # name mem time lines...
  local name=$1 mem=$2 time=$3; shift 3
  printf "%s\n" "$@" > $L/$name-s$S.txt
  if [ -n "$DRY" ]; then echo "dry $name mem ${mem}G time $time: $(wc -l < $L/$name-s$S.txt) chains"; return; fi
  J=$(sbatch --parsable -p gpu --mem ${mem}G --time $time -J later-$name-s$S logs/rci/x19/score_later.sh $L/$name-s$S.txt)
  echo "$J later-$name-s$S" | tee -a $L/jobs.txt
}
C=__scratch_all__x19
for i in 0 1 2 3; do job beer$i 100 12:00:00 "rel-ratebeer__beer-churn$C $S $i 4"; done
job rb-churn 100 08:00:00 "rel-ratebeer__user-churn$C $S 0 1"
job rb-count 100 08:00:00 "rel-ratebeer__user-count$C $S 0 1"
job rb-brewer 100 03:00:00 "rel-ratebeer__brewer-dormant$C $S 0 1"
job st-votes 80 12:00:00 "rel-stack__post-votes$C $S 0 1"
job st-badge 80 12:00:00 "rel-stack__user-badge$C $S 0 1"
job st-eng 80 08:00:00 "rel-stack__user-engagement$C $S 0 1"
job hm 100 08:00:00 "rel-hm__item-sales$C $S 0 1" "rel-hm__user-churn$C $S 0 1"
job f1 16 08:00:00 "rel-f1__driver-dnf$C $S 0 1" "rel-f1__driver-position$C $S 0 1" "rel-f1__driver-dnf$C-di365 $S 0 1" \
  "rel-f1__driver-position$C-di365 $S 0 1" "rel-f1__driver-dnf$C-di1826 $S 0 1" "rel-f1__driver-position$C-di1826 $S 0 1"
job trial 32 01:00:00 "rel-trial__study-adverse$C $S 0 1" "rel-trial__study-outcome$C $S 0 1" "rel-trial__site-success$C $S 0 1"
