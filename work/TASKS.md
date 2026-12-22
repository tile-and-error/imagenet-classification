# Tasks

Written only by the orchestrator. Statuses and rules are in `PROMPT.md`.

| ID | Phase | Task | Done when | Role | Needs | Status |
|---|---|---|---|---|---|---|
| T-01 | 0 | Research `kd-logit` | `RESEARCH_kd-logit.md` exists, covering the KD, DKD and DIST losses we have | researcher | | doing |
| T-02 | 0 | Research `kd-feature` | topic file exists, covering the projector choice and CNN-ViT pairs | researcher | | doing |
| T-03 | 0 | Research `kd-multi-teacher` | topic file exists, covering aggregation of logits and of features | researcher | | doing |
| T-04 | 0 | Research `evaluation` | topic file exists, covering each cost metric in PROMPT.md and how to measure it fairly | researcher | | doing |
| T-05 | 0 | Create `experiments/pipeline/` with `classification.yml`, `run.py` and `sweeps.py` | E1-E4 are named sweeps that build the same trials as `experiments/kd/` | experiment-developer | | doing |
| T-06 | 0 | Report loader, results table and training curves | one command turns a runs folder into `reports/<name>/`; tested on a small fake runs folder | experiment-developer | | doing |
| T-07 | 0 | Review the run folder's contents and the `lwfm` interfaces that `experiments/utils` uses | ranked findings and any framework proposals handed back | senior-reviewer | | doing |
| T-08 | 0 | Parametrised build test over teacher, student and loss pairs | runs in pytest on random tensors with no downloads | smoke-tester | T-05 | todo |
| T-09 | 0 | Cost metrics: add throughput and peak GPU memory | every cost metric in PROMPT.md is measured for a trained student | experiment-developer | T-04, F-01 | todo |
| T-10 | 0 | Quality against cost plots, with the Pareto front | plots are listed in the report's dictionary | experiment-developer | T-06, T-09 | todo |
| T-11 | 1 | Multi-teacher KD with a configurable aggregation | two teachers train one student from the YAML alone | experiment-developer | T-03, T-05 | todo |

# Jobs for the user

| ID | Command | Look for | Status |
|---|---|---|---|
