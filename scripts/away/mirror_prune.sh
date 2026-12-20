#!/bin/bash
# Run on potato. For finished and scored chains of new runs on RCI: copy the chain's weights to potato,
# compare the sha256 of every weight file, then delete on RCI the weight files outside the keep rule.
#   bash scripts/away/mirror_prune.sh <tag> [dry] <glob> [<glob> ...]
#   e.g. bash scripts/away/mirror_prune.sh s3-1220 "*__x19*/seed[34]"
# With "dry" as the second argument everything runs except the deletion.
set -euo pipefail
TAG=$1; shift
YES="--yes"; if [ "${1:-}" = dry ]; then YES=""; shift; fi
RCI=rci.cvut.cz; R=git/claude-redelex; X=logs/rci/x19
LOCAL=/home/pelesjak/redelex/$X/out
GLOBS=$(printf ' "%s"' "$@")
# Lanes whose chains are all finished have nothing left to do: cancel their waiting jobs, so that the
# lane leaves the queue. Then record which job names are still queued; chains of those lanes are not touched.
ssh $RCI "cd ~/$R && mkdir -p $X/prune && for j in \$(.venv/bin/python $X/prune_new.py finished 2>/dev/null); do scancel -u \$USER -t PENDING -n \$j; done; sleep 20; squeue -u \$USER -h -o %j | sort -u > $X/prune/${TAG}_queue.txt; wc -l < $X/prune/${TAG}_queue.txt"
ssh $RCI "cd ~/$R && srun -p cpufast --time 02:00:00 --mem 16G -c 16 .venv/bin/python $X/prune_new.py list $TAG $GLOBS" 2>&1 | grep -v -E "^srun|pynvml"
mkdir -p /home/pelesjak/redelex/$X/prune
scp -q $RCI:$R/$X/prune/${TAG}_dirs.txt $RCI:$R/$X/prune/${TAG}_weights.csv /home/pelesjak/redelex/$X/prune/
if [ ! -s /home/pelesjak/redelex/$X/prune/${TAG}_dirs.txt ]; then echo "nothing to do"; exit 0; fi
need=$(awk -F, 'NR > 1 {b += $2} END {printf "%d", b / 1e9 + 1}' /home/pelesjak/redelex/$X/prune/${TAG}_weights.csv)
free=$(df -BG --output=avail /home/pelesjak | tail -1 | tr -dc 0-9)
echo "weights to hold on potato: about $need GB; free on potato: $free GB"
if [ "$free" -lt $((need + 50)) ]; then echo "STOP: weights. Not enough space on potato; nothing deleted."; exit 1; fi
# Only the weight files and the small json records are copied: potato has no room for a second copy of
# the per-row predictions of the new runs, and those are never deleted on RCI.
rsync -aH --partial -r --files-from=/home/pelesjak/redelex/$X/prune/${TAG}_dirs.txt --include='*/' --include='model.pt' --include='*.json' --exclude='*' $RCI:$R/$X/out/ $LOCAL/
# rows.parquet of each chain lies one level above the seed directory
sed 's|/seed[0-9]*$|/rows.parquet|' /home/pelesjak/redelex/$X/prune/${TAG}_dirs.txt | sort -u > /home/pelesjak/redelex/$X/prune/${TAG}_rows.txt
rsync -a --files-from=/home/pelesjak/redelex/$X/prune/${TAG}_rows.txt $RCI:$R/$X/out/ $LOCAL/
(cd $LOCAL && awk -F, 'NR > 1 {print $1}' /home/pelesjak/redelex/$X/prune/${TAG}_weights.csv | nice xargs -d '\n' -P 8 -n 32 sha256sum) > /home/pelesjak/redelex/$X/prune/${TAG}_sha_potato.txt
scp -q /home/pelesjak/redelex/$X/prune/${TAG}_sha_potato.txt $RCI:$R/$X/prune/
ssh $RCI "cd ~/$R && srun -p cpufast --time 00:30:00 --mem 8G -c 2 .venv/bin/python $X/prune_new.py delete $TAG $YES" 2>&1 | grep -v -E "^srun|pynvml"
df -h /home/pelesjak | tail -1
