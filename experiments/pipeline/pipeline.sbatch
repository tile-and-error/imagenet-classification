#!/bin/bash
# One pipeline command on one GPU, from the repository root (arguments go to run.py).
#     sbatch experiments/pipeline/pipeline.sbatch classification --sweep kd/e1_logit_kd
#SBATCH --job-name=taelwfm-pipeline
#SBATCH --partition=eagle
#SBATCH --cpus-per-task=6
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=60000
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80
#SBATCH --output=joboutput_%j.out
#SBATCH --error=joboutput_%j.err

source /etc/profile.d/modules.sh
source /etc/profile.d/conda.sh
module load CUDA
source .venv/bin/activate # a job starts in the folder it was submitted from
export KD_DATA=/dcs/large/tileanderror/imagenet/data
export KD_RUNS="$HOME/imagenet-classification-runs"

# Stop now rather than train on the CPU for two days
python -c "import torch; assert torch.cuda.is_available(), 'no GPU'" || exit 1
python -u -m experiments.pipeline.run "$@"
