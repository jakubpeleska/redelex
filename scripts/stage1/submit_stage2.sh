#!/bin/bash
# X19 stage 2: rel-amazon, 4 tasks, four main policies, seeds 0-2; same flags and commit as stage 1.
# One list per task and seed (4 chains), three chained 4-hour jobs each: a job stops before its
# deadline and the next resumes; a job whose list is complete exits at once.
#   bash logs/rci/x19/submit_stage2.sh [dry]
set -euo pipefail
cd ~/git/claude-redelex
DRY=${1:-}
OUT=$PWD/logs/rci/x19/out
L=logs/rci/x19/lists; mkdir -p $L
COMMON="--max_steps 10000 --stale_windows 8"
for s in 0 1 2; do for t in user-churn user-ltv item-churn item-ltv; do
  name=amazon-$t-s$s
  : > $L/$name.txt
  for p in scratch_all incremental replay_p50 cumulative; do echo "rel-amazon $t $p $s x19" >> $L/$name.txt; done
  prev=""
  for i in 1 2 3; do
    dep=""; [ -n "$prev" ] && dep="-d afterany:$prev"
    if [ -n "$DRY" ]; then echo "dry $name job $i"; prev=1; continue; fi
    prev=$(CL_OUT=$OUT sbatch --parsable -p gpufast $dep -J x19-S2-$name --mem 150G --time 04:00:00 slurm/rci/run_chain2.sh $L/$name.txt $COMMON)
    echo "$prev S2 $name $i" | tee -a logs/rci/x19/jobs_stage2.txt
  done
done; done
