#!/bin/bash
# Item 3b of the away plan: the From Scratch(all) reference trained for 10,000 steps per update
# without early stopping, on the five ablation tasks, seeds 0-2. Checks every 10 steps up to
# step 200 and every 100 after it; the best validation loss is kept. Only the selection window
# and the reported window are scored; no anytime curves.
#   [SBATCH_EXTRA=-H] bash logs/rci/x19/submit_ref10k.sh [dry]     (-H submits the jobs on hold)
# Runs from the second working copy (the new check schedule is not in the stage-3 commit).
set -euo pipefail
cd ~/git/claude-redelex
DRY=${1:-}
AWAY=$HOME/git/claude-redelex-away
OUT=$PWD/logs/rci/x19/out; L=$PWD/logs/rci/x19/lists
FLAGS="--max_steps 10000 --patiences 1000000 --check_min_steps 10 --check_every 100 --check_dense_until 200 --anytime false --stale_windows 0"
sub() {  # name mem njobs variant db task extra-flags
  local name=$1 mem=$2 n=$3 var=$4 db=$5 task=$6 extra=${7:-}
  for s in 0 1 2; do
    local list=$L/ref-$name-s$s.txt prev=""
    echo "$db $task scratch_all $s $var" > $list
    for i in $(seq 1 $n); do
      if [ -n "$DRY" ]; then echo "dry ref-$name-s$s job $i mem ${mem}G $FLAGS $extra"; continue; fi
      dep=""; [ -n "$prev" ] && dep="-d afterany:$prev"
      prev=$(CL_REPO=$AWAY CL_OUT=$OUT sbatch --parsable ${SBATCH_EXTRA:-} -p gpufast $dep -J x19-REF-$name-s$s --mem ${mem}G --time 04:00:00 $AWAY/slurm/rci/run_chain2.sh $list $FLAGS $extra)
      echo "$prev REF $name-s$s $i" | tee -a logs/rci/x19/jobs_ref10k.txt
    done
  done
}
sub trial-study-adverse 32 2 ref10k rel-trial study-adverse
sub hm-user-churn 80 2 ref10k rel-hm user-churn
sub f1y1-driver-position 16 4 ref10k-di365 rel-f1 driver-position "--delta_i_days 365"
sub stack-user-engagement 64 4 ref10k rel-stack user-engagement
sub rb-user-churn 80 9 ref10k rel-ratebeer user-churn
