# Tasks

Written only by the orchestrator. Statuses and rules are in `PROMPT.md`.

| ID | Phase | Task | Done when | Role | Needs | Status |
|---|---|---|---|---|---|---|
| T-01 | 0 | Research `kd-logit` | `RESEARCH_kd-logit.md` exists, covering the KD, DKD and DIST losses we have | researcher | | done |
| T-02 | 0 | Research `kd-feature` | topic file exists, covering the projector choice and CNN-ViT pairs | researcher | | done |
| T-03 | 0 | Research `kd-multi-teacher` | topic file exists, covering aggregation of logits and of features | researcher | | done |
| T-04 | 0 | Research `evaluation` | topic file exists, covering each cost metric in PROMPT.md and how to measure it fairly | researcher | | done |
| T-05 | 0 | Create `experiments/pipeline/` with `classification.yml`, `run.py` and `sweeps.py` | E1-E4 are named sweeps that build the same trials as `experiments/kd/` | experiment-developer | | doing (merged, but 6 of its tests fail with T-12; fix in progress) |
| T-06 | 0 | Report loader, results table and training curves | one command turns a runs folder into `reports/<name>/`; tested on a small fake runs folder | experiment-developer | | review |
| T-07 | 0 | Review the run folder's contents and the `lwfm` interfaces that `experiments/utils` uses | ranked findings and any framework proposals handed back | senior-reviewer | | done |
| T-08 | 0 | Parametrised build test over teacher, student and loss pairs | runs in pytest on random tensors with no downloads | smoke-tester | T-05 | todo |
| T-09 | 0 | Cost metrics: add throughput and peak GPU memory | every cost metric in PROMPT.md is measured for a trained student | experiment-developer | T-13, T-23 | todo |
| T-10 | 0 | Quality against cost plots, with the Pareto front | plots are listed in the report's dictionary | experiment-developer | T-06, T-09 | todo |
| T-11 | 1 | Multi-teacher KD with a configurable aggregation | two teachers train one student from the YAML alone; factories chosen by a `kind` param, not entry name (T-07 #8, KDM-01/02) | experiment-developer | T-03, T-05 | todo |
| T-12 | 0 | Make resume with `ImageData` replay the right images (`images.py:88`) | a resumed run sees the same batches as an uninterrupted one, in a test | experiment-developer | | done |
| T-13 | 0 | F-01 benchmark stage | the stage writes `benchmark/<metric>` for the named node | framework-developer | F-01 | done |
| T-14 | 0 | Resume command and cluster script for the pipeline | `experiments.pipeline.run` can resume a trial, and be submitted | experiment-developer | T-05 | todo |
| T-15 | 0 | F-02 best weights | recipes naming `fit.best` score those weights, resume included | framework-developer | T-13 | todo |
| T-16 | 0 | F-03 skip unread nodes, then drop `drop_unused` | an unread frozen teacher is not built, per row | framework-developer | T-15, T-05, F-03 amendment | todo |
| T-17 | 1 | Correct E2's settings from T-01: `dist.weight` 2.0, DKD beta {0.5, 1, 2} at T = 1, `T` exposed; sweep loss with teacher | sweep updated, with the reason in comments | experiment-developer | T-05, T-24 | todo |
| T-18 | 1 | Logit KD additions KDL-02, 03, 04, 07 | see `RESEARCH_kd-logit.md`; split when started | experiment-developer | T-17 | todo |
| T-19 | 1 | Label-only baselines tuned per student (AdamW for `vit_ti`) | baseline sweep per student in `sweeps.py` | experiment-developer | T-05 | todo |
| T-20 | 0 | Save per-image predictions and named/"other" recall for paired comparison | see EVAL items in `RESEARCH_evaluation.md` | experiment-developer | T-05, T-06 | todo |
| T-21 | 1 | Feature KD: projector `kind`/`out_norm`, teacher normalisation and centring, `cos.weight` sweep 1/5/25 (KDF-01, 02) | see `RESEARCH_kd-feature.md` | experiment-developer | T-11 | todo |
| T-22 | 1 | RSD loss for CNN-ViT pairs (KDF-03) | known-value test, YAML entry, smoke config | experiment-developer | T-21 | todo |
| T-23 | 0 | F-17 correct and extend `inference_cost` | FLOPs match two hand-derived ViT values; throughput, peak memory and nominal size reported; caller's model unchanged | framework-developer | F-17 | doing |
| T-24 | 1 | F-16 per-class weights in `DKD` | known-value test; default unchanged | framework-developer | F-16 | todo |
| T-25 | 0 | F-08 save `last.pt` during a fit, and F-14 failure traceback | a killed fit can be resumed; a failed trial's folder holds the traceback | framework-developer | T-13 | todo |
| T-26 | 0 | F-10 stage labels, with the report loader following | two evaluate stages keep both scores in `summary.json` | framework-developer | T-06, T-13 | todo |
| T-27 | 0 | F-12 scheduler length, then F-06 batch limits | `total_steps` leaves every YAML; limits settable from the YAML | framework-developer | T-05, T-13 | todo |
| T-28 | 0 | F-11 run manifest, used by the pipeline's `run.py` | dataset, split, batch size and commit are in every run folder | framework-developer | T-05, T-13 | todo |
| T-29 | 1 | F-05 callbacks from the YAML | skip and log when the loss has weight 0; unknown loss is an error | framework-developer | T-27 | todo |
| T-30 | 0 | Add a benchmark stage to the pipeline recipes | smoke and full recipes write `benchmark/<metric>` | experiment-developer | T-05, T-13 | todo (with T-14) |

# Jobs for the user

| ID | Command | Look for | Status |
|---|---|---|---|
| J-01 | `python -m experiments.pipeline.run smoke/classification --sweep smoke` on a GPU machine | 8 folders `t000_s0` to `t007_s0` under `runs/smoke_classification_smoke/<time>/`, each `status.json` completed | wait for the T-05 fix, and better after T-14, which adds the cluster script and cost metrics |

# Resume here

State when the usage limit was reached, 2026-12-22. Check each branch's log first: its agent may have committed since.

| Task | Branch | Next step |
|---|---|---|
| T-05 | `worktree-agent-a5aa345fb7f1ee47d` | `kd-pipeline` has 6 failing tests in `test_pipeline.py`: the fixture patches `images.DataLoader`, but T-12's `TrainLoader` is used for training. Merge the fix, then run the full tests before committing |
| T-06 | `worktree-agent-acc4af5a72b45ed72` | round 1 fixes are in 5a76d3d; round 2 review was running. Merge only on `approve` |
| T-23 | find it with `git worktree list` | F-17 was being built, including the pruned and parametrised cases; then `senior-reviewer` |

Then start T-08, and T-14 with T-30. Ask the user about the F-03 amendment (before T-16) and F-19 (before phase 2).
