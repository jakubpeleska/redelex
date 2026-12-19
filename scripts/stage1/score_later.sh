#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/rci/x19/later/%x-%j.out
#
# R32: score saved From Scratch(all) models on the later windows and the RelBench test
# split. Inference only. Each line of the list: chain_key seed shard shards
#   sbatch -p gpufast --mem 80G --time 04:00:00 logs/rci/x19/score_later.sh <list.txt> [flags]
set -uo pipefail
cd ~/git/claude-redelex
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  commit $(git rev-parse --short HEAD)"
LIST=$1
shift
while read -r CHAIN SEED SHARD SHARDS; do
    [ -z "${CHAIN:-}" ] && continue
    echo "=== $CHAIN seed $SEED shard $SHARD/$SHARDS"
    .venv/bin/python logs/rci/x19/score_later.py --chain_dir logs/rci/x19/out/$CHAIN --seed "$SEED" --shard "$SHARD" --shards "$SHARDS" \
        --torch_threads "${SLURM_CPUS_PER_TASK:-8}" "$@" < /dev/null
    rc=$?
    if [ $rc -eq 3 ]; then echo "deadline reached; the next job in this lane resumes"; exit 0; fi
    if [ $rc -ne 0 ]; then echo "FAILED rc=$rc: $CHAIN $SEED $SHARD/$SHARDS"; fi
done < "$LIST"
