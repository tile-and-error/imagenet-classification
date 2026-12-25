#!/bin/bash
# Queues one job on the cluster, through kudu. The arguments go to run.py.
#     bash experiments/pipeline/submit.sh smoke/classification --sweep kd/smoke
#     bash experiments/pipeline/submit.sh classification --sweep kd/e1_logit_kd
#     bash experiments/pipeline/submit.sh --resume <name>/<time>/t<row>_s<seed>
set -euo pipefail
cd "$(dirname "$0")/../.."

# Stop here on bad arguments, rather than when the job starts. -h exits before "valid"
checked=$(uv run python -c '
from experiments.pipeline.run import parse_args
print("valid", parse_args().resume or "")' "$@")
if [[ $checked != "valid "* ]]; then
    echo "$checked"
    exit
fi
trial=${checked#valid } # empty unless resuming

# Folders in your home directory on kudu
repo=imagenet-classification
runs=imagenet-classification-runs

# e.g. pipeline-smoke-classification-sweep-kd-smoke; also names the logs, so no slashes
name=$(tr -cs 'A-Za-z0-9_\n' '-' <<<"pipeline $*")
args=$(printf ' %q' "$@") # quoted for the shell on kudu

ssh kudu bash -ls <<REMOTE
set -e
cd ~/$repo
mkdir -p ~/$runs/logs
trial=$(printf %q "$trial")
if [[ -n \$trial ]] && ! (cd ~/$runs && [[ -f \$trial/experiment.json ]]); then
    echo "no trial to resume at ~/$runs/\$trial" >&2
    exit 1
fi
sbatch --job-name="$name" --output="\$HOME/$runs/logs/%x_%j.out" \
    --error="\$HOME/$runs/logs/%x_%j.err" experiments/pipeline/pipeline.sbatch$args
REMOTE
