#!/bin/bash
# Queues one job per experiment on the cluster, through kudu. Run e1 first: e2-e4 need
# its best setting written into their files.
#     bash experiments/kd/submit.sh smoke
#     bash experiments/kd/submit.sh e2 e3 e4
set -euo pipefail
: "${1:?usage: submit.sh smoke|e1 [e2 ...]}"

# Folders in your home directory on kudu
repo=imagenet-classification
runs=imagenet-classification-runs

# One connection for every job, so at most one password prompt
ssh kudu bash -ls <<REMOTE
set -e
cd ~/$repo
mkdir -p ~/$runs/logs
for name in $*; do
    sbatch --job-name="kd-\$name" --output="\$HOME/$runs/logs/%x_%j.out" \
        --error="\$HOME/$runs/logs/%x_%j.err" experiments/kd/kd.sbatch "\$name"
done
REMOTE
