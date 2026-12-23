# Review follow-ups

Findings from `senior-reviewer` that did not block a merge. Written by the orchestrator, which
moves each one into `TASKS.md` or strikes it with a reason.

| ID | From task | Where | Finding | Outcome |
|---|---|---|---|---|
| R-01 | T-06 | `report/trials.py` | `name` is in the grouping key and T-05 names runs `classification_<sweep>`, so a confirmation run will not group with its sweep | no change proposed in T-14: a confirmation has its own seeds and budget, so it should stay separate from its sweep |
| R-02 | T-06 | `trials.py:66`, `outputs.py:76` | with two fit stages, steps restart and curves mix | T-26 |
| R-03 | T-05 | `smoke/classification.yml` | full copy to change four values; do not add more full copies | T-08 |
| R-04 | T-05 | `experiments/kd/` | decide when it is deleted; the equivalence test goes with it | closed: the user wants `experiments/kd/` left completely untouched |
| R-05 | T-13 | `FitStage.restore` | leaves the graph on the CPU, so resuming at an evaluate stage crashes; reproduced on MPS | done |
| R-06 | T-13 | `stages.py:176` and `EvaluateStage` | starting the val loader advances the global RNG, so a later fit changes; wrap in `torch.random.fork_rng([])` before fit-compress-fit recipes | done |
| R-07 | T-13 | `test_benchmark_stage.py` | no test resumes a trial stopped at the benchmark stage (it worked in a probe) | done |
| R-08 | T-13 | `stages.py:179` | remove the stage's `deepcopy` once `inference_cost` copies the model itself | done |
| R-09 | T-13 | `builder.py:341` | an `ema_of` node has no inputs of its own, so the benchmark check would refuse it | when `ema_of` is built |
| R-10 | T-13 | `PROMPT.md` Traps | `benchmark` now works; remove it from the list | done |
| R-11 | T-12 | `experiments/utils/data/images.py:37-44` | docstring should add: the order is shared only while nothing else in the main process draws from `random` | T-36 |
| R-12 | T-06 | `report/__main__.py:111,118` | experiments `a/b` and `a_b` write the same CSV, and `#`, `?` or `%` in a name breaks its link | done |
| R-13 | T-06 | `report/__main__.py:59` | CSVs from an earlier report stay in the folder; delete old outputs first | done |
| R-14 | T-23 | `inference_cost` batch-size search | can take minutes on a CPU; CPU smoke configs should set F-20's `batch_sizes` | done |
| R-15 | T-25 | `examples/trainer.ipynb`, `student_spare_ema.ipynb` | stored outputs show the old event name and save steps; re-run them | user |
| R-16 | T-14 | `experiments/utils/paths.py` | a comment should also name `pipeline.sbatch` | T-36 |
| R-17 | T-14 | cost metrics in the report | rows with the same student differ in latency and throughput only by noise; pool cost per student before drawing a Pareto front | done |
| R-18 | T-25 | `stages.py:83` | each deployed node writes the same full `last.pt`, but only the first is read; fix before a recipe deploys two nodes | phase 2 |
| R-19 | T-25 | `lwfm/results/artifacts.py:28` | a kill during a save leaves a partial `last.tmp.pt`; delete these when cleaning up runs | user |
| R-20 | T-23 | `test_benchmark_stage.py` | the full suite went from about 47 to 95 s, partly from the full batch-size search in tests; pass small `batch_sizes` | done |
| R-21 | T-32 | `tests/unit/test_distillation.py:97,119` | assert the known uniform gradient 10T / sqrt(B) instead of `1 < ratio < 300`, and add a floored value for `gamma` | next change to that file |
| R-22 | T-32 | `distillation.py:101,109` and `RESEARCH_kd-logit.md` KDL-05 | say that DIST departs from the paper for near-constant predictions, and that no single fixed floor suits 11 and 1000 classes | next change to those files |
| R-23 | T-31 | `report/trials.py` `_settings` | nulls stay in `recipe.stages`, so trials with a benchmark step from before and after T-31 would not group | done |
| R-24 | T-31 | `report/` device column | it comes from the manifest, so it names the GPU even for a CPU run; read `benchmark/measured_on` | done |
| R-25 | T-08 | loss argument order | only the comparison with `experiments/kd/` catches a swapped student and teacher; add a test before R-04 deletes that folder | closed: `experiments/kd/` stays, so the comparison test stays |
| R-26 | T-10 | `report/trials.py`, `same_student` | add the recorded dtype, so that a precision change is not pooled with the dense student | done |
| R-27 | T-31 | `tests/unit/test_experiment.py:23` | no test runs `default_recipe()` to the end; derive `QUICK_RECIPE` from it | done |
| R-28 | T-31 | `full_kd_example.yaml:198-205`, `stages.py:180`, `benchmarks.py:70` | say how to recover from a wrong `weight_bits` name; name the default batch sizes; an empty list also drops `peak_mem_mb_best` | done |
| R-29 | T-14 | `tests/experiments/test_pipeline.py` | submit tests each start a Python that imports torch; test bad arguments on `parse_args` directly, and keep one through `submit.sh` | done |
| R-30 | T-14 | `run.py`, `--resume` help | remove the note on R-05 once T-15 has fixed it | T-36 |
| R-31 | T-10 | `report/__main__.py` | unlink a symlinked `written_files.txt` or `index.html` before writing it; a list that is not UTF-8 stops the report | done |
| R-32 | T-15 | `trainer.py` | an exception or Ctrl-C inside a validation makes resume skip that validation, so `fit.best` can miss the best step | next change to the trainer |
| R-33 | T-15 | `PROMPT.md` Traps | `fit.best`, `benchmark` and `evaluate.weights` work once T-15 merges; remove them (with R-10) | done |
| R-34 | T-15 | `stages.py:193` | an older folder stopped mid-fit silently gives a wrong `fit.best`; log that only validations after the resume count | done |
| R-35 | T-15 | `tests/unit/test_stage_weights.py:54`, `stages.py:83` | only `goal: max` is tested: cover `min`, and restoring after a stage raises | done |
| R-36 | T-15 | `stages.py:71` | the backup copies teachers too, on the GPU (393 MB with ViT-B/16); copy it to the CPU, so the batch-size search has room | done |
| R-37 | T-15 | F-05 callbacks | a pruning callback that starts after `best.pt` was saved would fail to load it | T-29 |
| R-38 | T-17 | `tests/experiments/test_pipeline.py` | the E3 and E4 equality tests will fail as soon as E1's best differs from the placeholders, since `experiments/kd/` is frozen; retire them then | closed: the test now applies `BEST_*` to both sides (b945140) |
| R-39 | T-35 | `stages.py:156` | `resume/no_best` also appears when nothing was lost; word it as "no best weights were saved before the stop; if it had validated, ..." | T-26 |
| R-40 | T-28 | `sinks.py:182` | a bad manifest value should name its field, and NaN writes invalid JSON | T-26 |
| R-43 | T-28 | `builder.py:108,354` | `build_from_yaml` has no `manifest`, and an unknown sink name leaves a folder saying `running` | F-27 |
| R-41 | T-35 | `tests/unit/test_stage_weights.py:334` | compare GPU memory with `<=`, not `==` | T-26 |
| R-42 | T-28 | T-36 | `resume` does not carry manifest fields over: read the sweep name from the old `manifest.json` | T-36 |
| R-44 | T-26 | `report/trials.py` (`_trial`) | with `max_epochs` and two fit stages, `epochs` counts one fit only | before phase 2 |
| R-45 | T-26 | `sinks.py`, `summary.json` | a resumed trial's own summary lacks the stages completed before the stop (the report merges them) | undecided |
| R-46 | T-26 | `examples/{full_tutorial,hyperparameters}.ipynb` | saved outputs are out of date; re-run them | user |
| R-47 | T-19 | `sweeps.py` | if `resnet18`'s best baseline is not lr 0.1, weight decay 5e-4, decide whether E1 to E4 move to it (`experiments/kd/` stays fixed) | user, after the baselines run |
| R-48 | T-19 | `sweeps.py` | there is no `vit_ti` distillation sweep yet beyond the smoke trial, and `BEST_*` come from `resnet18` | T-37 |
