#!/bin/bash
# Away plan item 2: later-window and test-split scoring of the saved From Scratch(all) models on rel-amazon.
set -euo pipefail
cd ~/git/claude-redelex
L=logs/rci/x19/later
for s in ${SEEDS:-0 1 2}; do
  : > $L/amazon-s$s.txt
  for t in user-churn user-ltv item-churn item-ltv; do echo "rel-amazon__${t}__scratch_all__x19 $s 0 1" >> $L/amazon-s$s.txt; done
  # gpufast: the gpu partition allows only 128 GB per GPU, and rel-amazon peaked at 115 GB in training.
  J=$(sbatch --parsable -p gpufast --mem 150G --time 04:00:00 -J later-amazon-s$s logs/rci/x19/score_later.sh $L/amazon-s$s.txt)
  echo "$J later-amazon-s$s" | tee -a $L/jobs.txt
  J=$(sbatch --parsable -p gpufast -d afterany:$J --mem 150G --time 04:00:00 -J later-amazon-s$s logs/rci/x19/score_later.sh $L/amazon-s$s.txt)
  echo "$J later-amazon-s$s (resume)" | tee -a $L/jobs.txt
done
