#!/bin/bash
# Item 6 of the away plan: EWC on Finetune(p = 1) and shrink-and-perturb on Finetune(newest share),
# on the five ablation tasks, with the flags and task settings of stage 1.
#   bash logs/rci/x19/submit_cl.sh tune [dry]                      seed 0: 3 EWC strengths, 5 shrink-and-perturb settings
#   bash logs/rci/x19/submit_cl.sh final <ewc mode> <s&p mode> [dry]   seeds 1 and 2 with the chosen settings
# Runs from the second working copy (the tuning variants are not in the stage-3 commit).
set -euo pipefail
cd ~/git/claude-redelex
G=$1
AWAY=$HOME/git/claude-redelex-away
OUT=$PWD/logs/rci/x19/out; L=$PWD/logs/rci/x19/lists; COMMON="--max_steps 10000 --stale_windows 8"
if [ "$G" = tune ]; then
  DRY=${2:-}; SEEDS="0"
  EWC="ewc_l10 ewc ewc_l1000"
  SP="shrink_perturb shrink_perturb_s20 shrink_perturb_s80 shrink_perturb_p001 shrink_perturb_p50"
else
  EWC=$2; SP=$3; DRY=${4:-}; SEEDS="1 2"
fi
sub() {  # name mem njobs variant policies db task extra-flags
  local name=$1 mem=$2 n=$3 var=$4 pols=$5 db=$6 task=$7 extra=${8:-}
  for s in $SEEDS; do
    local list=$L/cl-$G-$name-s$s.txt prev=""
    : > $list
    for p in $pols; do echo "$db $task $p $s $var" >> $list; done
    for i in $(seq 1 $n); do
      if [ -n "$DRY" ]; then echo "dry cl-$G-$name-s$s job $i mem ${mem}G $extra"; continue; fi
      dep=""; [ -n "$prev" ] && dep="-d afterany:$prev"
      prev=$(CL_REPO=$AWAY CL_OUT=$OUT sbatch --parsable ${SBATCH_EXTRA:-} -p gpufast $dep -J x19-CL-$name-s$s --mem ${mem}G --time 04:00:00 $AWAY/slurm/rci/run_chain2.sh $list $COMMON $extra)
      echo "$prev CL-$G $name-s$s $i" | tee -a logs/rci/x19/jobs_cl.txt
    done
  done
}
both() {  # task-name mem jobs-ewc jobs-sp variant db task extra-flags
  sub ewc-$1 $2 $3 $5 "$EWC" $6 $7 "${8:-}"
  sub sp-$1 $2 $4 $5 "$SP" $6 $7 "${8:-}"
}
both trial-study-adverse 32 2 2 x19 rel-trial study-adverse
both f1y1-driver-position 16 2 2 x19-di365 rel-f1 driver-position "--delta_i_days 365"
both hm-user-churn 80 2 3 x19 rel-hm user-churn
both stack-user-engagement 64 3 4 x19 rel-stack user-engagement
both rb-user-churn 80 3 6 x19 rel-ratebeer user-churn
