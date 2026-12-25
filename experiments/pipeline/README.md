# Pipeline

Trains students by knowledge distillation, then compares the runs. Run everything from
the repository root.

| File | What it does |
|---|---|
| `classification.yml` | The task: models, losses, metrics and training settings |
| `smoke/classification.yml` | A tiny version of it, to check that everything runs |
| `../kd/sweeps.py` | The KD sweeps (E1-E4 and smoke): the settings each trial changes in the YAML |
| `sweep.py` | What a sweep is. `run.py` finds every one defined in `experiments/<folder>/sweeps.py` |
| `run.py` | Runs a task, optionally with a sweep, or resumes a stopped trial |
| `submit.sh` | Queues `run.py` on the cluster, from your machine |
| `pipeline.sbatch` | The cluster job that `submit.sh` queues |
| `report/__main__.py` | The report command: writes the web page and its files |
| `report/trials.py` | Loads completed runs into one table, a row per trial |
| `report/outputs.py` | The report's tables and plots; add new ones here |

## Example: run a sweep and report it

```bash
# 1. Queue the sweep on the cluster
bash experiments/pipeline/submit.sh smoke/classification --sweep kd/smoke

# 2. When it has finished, copy the runs here, without the large checkpoints
rsync -avz --exclude 'checkpoints/' kudu:imagenet-classification-runs/ runs/kudu/

# 3. Build the report and open it (macOS)
uv run python -m experiments.pipeline.report runs/kudu --smoke
open reports/kudu/index.html
```

For real results, leave out `--smoke`: smoke runs are then excluded. To report one
experiment, give its folder, e.g. `runs/kudu/<experiment>`.
