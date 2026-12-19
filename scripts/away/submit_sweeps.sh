#!/bin/bash
# Items 4 and 5 of the away plan, seeds 0-2, with the commit, flags and task settings of stage 1.
#   bash logs/rci/x19/submit_sweeps.sh k [dry]   k sweep: From Scratch on the last k increments, k = 1, 2, 4, 8, rel-stack
#   bash logs/rci/x19/submit_sweeps.sh p [dry]   p sweep: Finetune(p = 0.25) and Finetune(p = 0.75), five ablation tasks
# One lane per task and seed; the jobs of a lane run one after another and resume the lane's chains.
set -euo pipefail
cd ~/git/claude-redelex
G=$1; DRY=${2:-}
OUT=$PWD/logs/rci/x19/out; L=logs/rci/x19/lists; COMMON="--max_steps 10000 --stale_windows 8"
sub() {  # name mem njobs variant policies db task extra-flags
  local name=$1 mem=$2 n=$3 var=$4 pols=$5 db=$6 task=$7 extra=${8:-}
  for s in 0 1 2; do
    local list=$L/$G-$name-s$s.txt prev=""
    : > $list
    for p in $pols; do echo "$db $task $p $s $var" >> $list; done
    for i in $(seq 1 $n); do
      if [ -n "$DRY" ]; then echo "dry $G-$name-s$s job $i mem ${mem}G $extra"; continue; fi
      dep=""; [ -n "$prev" ] && dep="-d afterany:$prev"
      prev=$(CL_OUT=$OUT sbatch --parsable ${SBATCH_EXTRA:-} -p gpufast $dep -J x19-${G^^}-$name-s$s --mem ${mem}G --time 04:00:00 slurm/rci/run_chain2.sh $list $COMMON $extra)
      echo "$prev ${G^^} $name-s$s $i" | tee -a logs/rci/x19/jobs_sweeps.txt
    done
  done
}
case $G in
k)
  for t in user-engagement user-badge post-votes; do sub stack-$t 64 5 x19 "scratch_last scratch_k2 scratch_k4 scratch_k8" rel-stack $t; done ;;
p)
  P="replay_p25 replay_p75"
  sub trial-study-adverse 32 2 x19 "$P" rel-trial study-adverse
  sub f1y1-driver-position 16 2 x19-di365 "$P" rel-f1 driver-position "--delta_i_days 365"
  sub hm-user-churn 80 3 x19 "$P" rel-hm user-churn
  sub stack-user-engagement 64 4 x19 "$P" rel-stack user-engagement
  sub rb-user-churn 80 5 x19 "$P" rel-ratebeer user-churn ;;
*) echo "usage: $0 k|p [dry]"; exit 1 ;;
esac
