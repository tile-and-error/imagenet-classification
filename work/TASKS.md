# Tasks

Written only by the orchestrator. Statuses and rules are in `PROMPT.md`.

**User's rule (2026-12-23): the user reviews every completed task.** After senior-reviewer approves, present it and wait: merge only on the user's explicit yes for that task.
**PAUSED (2026-12-23) at the user's request**, so they can review what is merged so far. T-19, T-26 and T-36 may finish on their branches; start nothing new, and merge nothing, until the user says to go on.

| ID | Phase | Task | Done when | Role | Needs | Status |
|---|---|---|---|---|---|---|
| T-01 | 0 | Research `kd-logit` | `RESEARCH_kd-logit.md` exists, covering the KD, DKD and DIST losses we have | researcher | | done |
| T-02 | 0 | Research `kd-feature` | topic file exists, covering the projector choice and CNN-ViT pairs | researcher | | done |
| T-03 | 0 | Research `kd-multi-teacher` | topic file exists, covering aggregation of logits and of features | researcher | | done |
| T-04 | 0 | Research `evaluation` | topic file exists, covering each cost metric in PROMPT.md and how to measure it fairly | researcher | | done |
| T-05 | 0 | Create `experiments/pipeline/` with `classification.yml`, `run.py` and `sweeps.py` | E1-E4 are named sweeps that build the same trials as `experiments/kd/` | experiment-developer | | done |
| T-06 | 0 | Report loader, results table and training curves | one command turns a runs folder into `reports/<name>/`; tested on a small fake runs folder | experiment-developer | | done |
| T-07 | 0 | Review the run folder's contents and the `lwfm` interfaces that `experiments/utils` uses | ranked findings and any framework proposals handed back | senior-reviewer | | done |
| T-08 | 0 | Parametrised build test over teacher, student and loss pairs | runs in pytest on random tensors with no downloads | smoke-tester | T-05 | done |
| T-09 | 0 | Cost metrics: add throughput and peak GPU memory | every cost metric in PROMPT.md is measured for a trained student | experiment-developer | T-13, T-23 | blocked (code merged; done once J-01 and J-02 pass) |
| T-10 | 0 | Quality against cost plots, with the Pareto front | plots are listed in the report's dictionary | experiment-developer | T-06, T-09 | done |
| T-11 | 1 | Multi-teacher KD with a configurable aggregation | two teachers train one student from the YAML alone; factories chosen by a `kind` param, not entry name (T-07 #8, KDM-01/02) | experiment-developer | T-03, T-05 | todo |
| T-12 | 0 | Make resume with `ImageData` replay the right images (`images.py:88`) | a resumed run sees the same batches as an uninterrupted one, in a test | experiment-developer | | done |
| T-13 | 0 | F-01 benchmark stage | the stage writes `benchmark/<metric>` for the named node | framework-developer | F-01 | done |
| T-14 | 0 | Resume command and cluster script for the pipeline | `experiments.pipeline.run` can resume a trial, and be submitted | experiment-developer | T-05 | done |
| T-15 | 0 | First R-05: `FitStage.restore` leaves the graph on the CPU, so a trial stopped in `evaluate` cannot resume on a GPU. Then F-02 best weights | recipes naming `fit.best` score those weights, resume included | framework-developer | T-13 | done |
| T-16 | 0 | F-03 as approved: skip frozen nodes that no active loss, metric or needed node reads | such a teacher is not built, per row; `drop_unused` stays, since a metric still keeps its teacher | framework-developer | T-15, T-05 | todo |
| T-17 | 1 | Correct E2's settings from T-01: `dist.weight` 2.0, DKD beta {0.5, 1, 2} at T = 1, `T` exposed; sweep loss with teacher; add a `make_dkd` factory so the YAML can class-weight DKD (F-16). `experiments/kd/` stays untouched, so the comparison test leaves out E2 from here on | sweep updated, with the reason in comments | experiment-developer | T-05, T-24 | done |
| T-18 | 1 | Logit KD additions KDL-02, 03, 04, 07 | see `RESEARCH_kd-logit.md`; split when started | experiment-developer | T-17 | todo |
| T-19 | 1 | Label-only baselines tuned per student (AdamW for `vit_ti`) | baseline sweep per student in `sweeps.py` | experiment-developer | T-05 | built, not reviewed or merged: paused (`worktree-agent-ac5f340b05426d1f4`, 3679b3d) |
| T-20 | 0 | Save per-image predictions and named/"other" recall for paired comparison | see EVAL items in `RESEARCH_evaluation.md` | experiment-developer | T-05, T-06 | todo |
| T-21 | 1 | Feature KD: projector `kind`/`out_norm`, teacher normalisation and centring, `cos.weight` sweep 1/5/25 (KDF-01, 02) | see `RESEARCH_kd-feature.md` | experiment-developer | T-11 | todo |
| T-22 | 1 | RSD loss for CNN-ViT pairs (KDF-03) | known-value test, YAML entry, smoke config | experiment-developer | T-21 | todo |
| T-23 | 0 | F-17 correct and extend `inference_cost` | FLOPs match two hand-derived ViT values; throughput, peak memory and nominal size reported; caller's model unchanged | framework-developer | F-17 | done |
| T-24 | 1 | F-16 per-class weights in `DKD` | known-value test; default unchanged | framework-developer | F-16 | done |
| T-25 | 0 | F-08 save `last.pt` during a fit, and F-14 failure traceback | a killed fit can be resumed; a failed trial's folder holds the traceback | framework-developer | T-13 | done |
| T-26 | 0 | F-10 stage labels, with the report loader following | two evaluate stages keep both scores in `summary.json` | framework-developer | T-06, T-13 | built, not reviewed or merged: paused (`worktree-agent-a88924a2933f7c5c3`, 406e163, 0b7ee19) |
| T-27 | 0 | F-12 scheduler length, then F-06 batch limits | `total_steps` leaves every YAML; limits settable from the YAML | framework-developer | T-05, T-13 | todo |
| T-28 | 0 | F-11 run manifest: the builder accepts extra manifest fields, for `build` and `resume` | the fields reach `manifest.json`, resumed trials included | framework-developer | T-13 | done |
| T-29 | 1 | F-05 callbacks from the YAML | skip and log when the loss has weight 0; unknown loss is an error | framework-developer | T-27 | todo |
| T-30 | 0 | Add a benchmark stage to the pipeline recipes | smoke and full recipes write `benchmark/<metric>` | experiment-developer | T-05, T-13 | done |
| T-31 | 0 | F-20 finish the benchmark stage | device and dtype in the run folder; works on a pruned student; optional `batch_sizes` and `weight_bits` in the YAML | framework-developer | T-23, F-20 | done |
| T-32 | 1 | F-21 finite DIST gradient, then remove the expected failure in the build test | `vit_ti` with DIST has a finite, ordinary gradient norm | framework-developer | F-21, T-08 | done |
| T-33 | 0 | A sweep row that sets a parameter of a model `drop_unused` removed should not stop the sweep | a KD-only sweep over students, setting `projector.in_dim`, runs | experiment-developer | T-14 | done |
| T-34 | 0 | Report reads `benchmark/measured_on` (R-24, R-26) and closes the symlink and UTF-8 gaps (R-31) | the device and dtype shown are those the costs were measured on, and trials measured at different dtypes are not pooled | experiment-developer | T-10, T-31 | done |
| T-35 | 0 | F-22: record a trial that fails while it is being built. With it, F-23 as a comment at the relevant code, or the fix if it is tiny | a trial with every loss weight at 0 leaves no folder saying `running`, or one saying `failed` with a traceback | framework-developer | T-15 | done |
| T-36 | 0 | The pipeline records dataset, split, batch size, sweep and git commit through T-28, and warns on `--resume` if they changed. Also R-11, R-16 and R-30 | they are in every run folder's `manifest.json` | experiment-developer | T-28, T-17 | built, not reviewed or merged: paused (`worktree-agent-a00b67ad898896ad1`, 5b969e3) |
| T-37 | 1 | Make the comparison of losses across teachers fair: tune `kd.T`, the KD weights and class weighting for `vit_b16` too (or use KDL-04, T-18), and give each loss a similar number of tuned settings (now KD 12, DKD 3, DIST 1) | E1 has a row set per teacher, or KDL-04 replaces it, with the reason in comments | experiment-developer | T-17 | todo |

# Jobs for the user

| ID | Command | Look for | Status |
|---|---|---|---|
| J-01 | with the merged code in `~/imagenet-classification` on kudu: `bash experiments/pipeline/submit.sh smoke/classification --sweep smoke` | `t000_s0` to `t008_s0` in `~/imagenet-classification-runs/smoke_classification_smoke/<time>/`, each `status.json` completed and `summary.json` with `benchmark/*`. Also compare the times of the last `eval/val/*` event and the `checkpoint/last` event after it: that is the cost of a save. Once T-36 is merged, also check that `git_commit` in `manifest.json` is not unknown | ready |
| J-02 | with the merged code on a kudu GPU node: `uv run pytest tests/unit/test_benchmarks.py tests/unit/test_stage_weights.py` | all pass, and the tests that need CUDA pass rather than skip. In J-01's `summary.json`, `benchmark/throughput_spread` should be under 0.05 | ready |
