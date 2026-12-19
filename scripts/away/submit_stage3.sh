#!/bin/bash
# Stage 3 (away plan item 3): seeds 3-4 with the commit, flags and task lists of stages 1 and 2.
# One list per task and seed; chained 4-hour jobs only so that a list resumes after the time limit.
#   bash logs/rci/x19/submit_stage3.sh <group> [dry]     group: small (amazon hm stack trial) | f1 | ratebeer
set -euo pipefail
cd ~/git/claude-redelex
G=$1; DRY=${2:-}
OUT=$PWD/logs/rci/x19/out; L=logs/rci/x19/lists; COMMON="--max_steps 10000 --stale_windows 8"
POL="scratch_all incremental replay_p50 cumulative"
sub() {  # name mem njobs variant policies db task extra-flags
  local name=$1 mem=$2 n=$3 var=$4 pols=$5 db=$6 task=$7 extra=${8:-}
  for s in 3 4; do
    local list=$L/s3-$name-s$s.txt prev=""
    : > $list
    for p in $pols; do echo "$db $task $p $s $var" >> $list; done
    for i in $(seq 1 $n); do
      if [ -n "$DRY" ]; then echo "dry s3-$name-s$s job $i mem ${mem}G $extra"; continue; fi
      dep=""; [ -n "$prev" ] && dep="-d afterany:$prev"
      prev=$(CL_OUT=$OUT sbatch --parsable -p gpufast $dep -J x19-S3-$name-s$s --mem ${mem}G --time 04:00:00 slurm/rci/run_chain2.sh $list $COMMON $extra)
      echo "$prev S3 $name-s$s $i" | tee -a logs/rci/x19/jobs_stage3.txt
    done
  done
}
case $G in
small)
  for t in user-churn user-ltv item-churn item-ltv; do sub amazon-$t 150 3 x19 "$POL" rel-amazon $t; done
  for t in user-churn item-sales; do sub hm-$t 80 6 x19 "$POL" rel-hm $t; done
  for t in user-engagement user-badge post-votes; do sub stack-$t 64 7 x19 "$POL" rel-stack $t; done
  for t in study-adverse study-outcome site-success; do sub trial-$t 32 4 x19 "$POL" rel-trial $t; done ;;
f1)
  for t in driver-position driver-dnf; do
    sub f1dw-$t 16 5 x19 "scratch_all replay_p50 cumulative" rel-f1 $t
    sub f1y1-$t 16 2 x19-di365 "$POL" rel-f1 $t "--delta_i_days 365"
    sub f1y5-$t 16 1 x19-di1826 "$POL" rel-f1 $t "--delta_i_days 1826"
  done ;;
ratebeer)
  for t in beer-churn user-churn user-count; do sub rb-$t 80 9 x19 "$POL" rel-ratebeer $t; done
  sub rb-brewer-dormant 80 3 x19 "$POL" rel-ratebeer brewer-dormant ;;
esac
