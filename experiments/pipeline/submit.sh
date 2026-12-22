#!/bin/bash
# Queues one job on the cluster, through kudu. The arguments go to run.py:
#     bash experiments/pipeline/submit.sh smoke/classification --sweep smoke
#     bash experiments/pipeline/submit.sh classification --sweep e1_logit_kd
#     bash experiments/pipeline/submit.sh --resume <name>/<time>/t<row>_s<seed>
set -euo pipefail
: "${1:?usage: submit.sh <task> [--sweep <sweep>] | --resume <trial>}"

# Folders in your home directory on kudu
repo=imagenet-classification
runs=imagenet-classification-runs

# e.g. pipeline-smoke-classification-sweep-smoke; also names the logs, so no slashes
name=$(tr -cs 'A-Za-z0-9_\n' '-' <<<"pipeline $*")
args=$(printf ' %q' "$@") # quoted for the shell on kudu

ssh kudu bash -ls <<REMOTE
set -e
cd ~/$repo
mkdir -p ~/$runs/logs
sbatch --job-name="$name" --output="\$HOME/$runs/logs/%x_%j.out" \
    --error="\$HOME/$runs/logs/%x_%j.err" experiments/pipeline/pipeline.sbatch$args
REMOTE
