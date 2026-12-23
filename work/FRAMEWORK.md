# Framework proposals

Nothing in `lwfm/` changes until its proposal here says `Status: approved`, and only the user
can approve one. Found by reading `simple-kd` at c78527b.

## F-01 Make the benchmark stage measure something
Status: done (approved by user, 2026-12-22; merged as T-13)
Problem: `BenchmarkStage.execute` returns empty results, although `inference_cost` exists in
`lwfm/evaluation/benchmarks.py` and the default recipe includes a benchmark.
Change: the stage calls `inference_cost` on the chosen deployed node and writes each value as
`benchmark/<metric>`. The YAML is unchanged.
Saves: a separate cost script for every experiment.
Risk: low. Runs that list a benchmark stage take slightly longer.
Review note (T-07): Honour `benchmark.node`, which is validated then dropped (builder.py:330). `inference_cost` itself is wrong for int8 and ViT attention: see F-17. Two benchmarked models need F-10.

## F-02 Save `fit.best` and load the weights a stage names
Status: done (approved by user, 2026-12-22; merged as T-15; not yet run on CUDA)
Problem: `FitStage` never gives `ModelCheckpoint` a metric, so no best weights are saved.
`EvaluateStage` and `BenchmarkStage` never receive `weights`, so a recipe asking for
`fit.best` silently scores the last weights in memory.
Change: pass `objective` to the checkpoint, and load the named weights before each stage.
Saves: custom checkpoint handling. Makes existing YAML mean what it says.
Risk: medium. Scores of recipes that use `fit.best` will change. Metrics read the whole graph,
so training-only nodes such as probes need a defined behaviour. Resume must be covered.
Review note (T-07): `evaluate.metrics` is also dropped (builder.py:330). `<fit>.last` is wrong once a second fit has run. Restore the shared graph after loading best weights. A mid-fit resume keeps `best_value` but not `best.pt`.

## F-03 Skip nodes that nothing reads
Status: approved (user, 2026-12-22)
Problem: a loss with weight 0 is dropped, but its teacher is still built and run on every
batch (`ExecutionGraph.forward`). The reference YAML says it need not run. One large YAML
listing several teachers would pay for all of them in every trial.
Change: do not build frozen nodes that no active loss, metric or other needed node reads.
Saves: one YAML file per teacher set-up.
Risk: medium. Changes which nodes appear in a run's graph and checkpoints.
Review note (T-07): A metric that reads the teacher keeps it running. Building fewer models changes the random stream, so initial student weights must stay equal for a seed. Would replace `drop_unused` in the pipeline's `run.py` if it works per row.
Amendment (T-05 review), DECLINED by the user on 2026-12-22, who kept F-03 as approved: keep only deployed nodes and what active losses need, frozen or not, and drop metrics on skipped nodes, never the objective's. As approved, `embed_cos` keeps the teacher running in a label-only row, and `drop_unused` cannot be deleted.

## F-04 A recipe stage for compression
Status: proposed
Problem: the recipe allows only fit, evaluate and benchmark, so quantising or pruning cannot
sit between two stages.
Change: to be designed after the `quantisation` and `pruning` research. Likely a `transform`
stage that calls a registered factory on a deployed node and publishes new weights.
Saves: a second pipeline for compressed models.
Risk: high. Quantised modules may not load from a plain `state_dict`. Do not approve yet.
Note (T-15): a model changed in memory after a fit no longer matches that fit's saved weights, so a benchmark that names them fails. The compression stage must publish its own weights.

## F-05 Build the callbacks listed in the YAML
Status: approved (user, 2026-12-22); if a callback's loss has weight 0, skip the callback and log it; a loss not in the YAML is an error
Problem: `callbacks` entries are validated, then ignored without a message.
Change: `ExperimentBuilder.build` takes `callback_factories`, as it does for losses.
Saves: custom runners for loss ramps, early stopping and gradual pruning.
Risk: low.
Review note (T-07): Not low risk as stated: weight-0 losses are dropped (builder.py:215) and `LossWeightSchedule` raises if its loss is absent (callbacks.py:151), so a DKD ramp would crash E2's KD and DIST rows.

## F-06 Set batch limits from the YAML
Status: approved (user, 2026-12-22)
Problem: `Trainer` has `limit_train_batches` and `limit_val_batches`, but `TrainingConfig`
does not, so a smoke config cannot run for only a few batches.
Change: add both to `TrainingConfig`.
Saves: separate tiny datasets for smoke runs.
Risk: low.
Review note (T-07): Do after F-12 is decided: batch limits change the step count and break hand-typed `total_steps`.

## F-07 Stop ignoring `lwfm/data/`
Status: proposed
Problem: `.gitignore` has `data*/`, which matches `lwfm/data/`. New files there are left out
of commits and of `ruff check .`, and `collate.py` already has 2 hidden lint errors.
Change: add `!lwfm/data/` to `.gitignore`.
Saves: lost files.
Risk: none, apart from the 2 lint errors becoming visible. The Stop hook in
`.claude/settings.json` fails on lint errors, so fix them in the same change.
Review note (T-07): Left unticked by the user on 2026-12-22. `data*/` also matches `experiments/datamodule/`; `/data*/` alone would be the simpler fix.

## F-08 Save `last.pt` during training
Status: done (approved by user, 2026-12-22; merged as T-25)
Problem: `last.pt` is written only in `on_fit_end` (callbacks.py:271), so SIGTERM (Slurm time limit), SIGKILL or a node failure loses the whole fit.
Change: `ModelCheckpoint` also saves it after each validation, or each epoch if there is none. YAML unchanged.
Saves: signal handling in every experiment, and lost GPU time.
Risk: low. Must run after other callbacks. Files are large (192 MB in the smoke run, 102 MB of it the frozen teacher).
As built: adds a public callback hook, `on_checkpoint`, called after every callback's `on_validation_end`, so that no callback's state is saved stale.

## F-09 Resume a whole sweep
Status: proposed (user, 2026-12-22: not yet)
Problem: `resume` takes one trial and `build` always starts a new folder (builder.py:74), so a killed sweep restarts from row 0.
Change: `ExperimentBuilder.build(..., resume_dir=Path(...))` skips completed trials, resumes partial ones and runs the rest.
Saves: per-experiment bookkeeping; replaces `skip_if_completed`.
Risk: medium. Must refuse a folder whose configs differ. Most useful after F-08.

## F-10 Label every event with its stage
Status: approved (user, 2026-12-22)
Problem: `event.stage` is never set (evaluator.py:86), so with two evaluate stages `summary.json` keeps only the last score. Dense and compressed scores would collide.
Change: `Recipe` sets the stage name on the router; `summary.json` groups values by stage.
Saves: guessing from event order which model a score belongs to.
Risk: low now, higher once real runs exist: it changes the summary format, and the T-06 loader must follow.

## F-11 Let an experiment add to the manifest
Status: done (approved by user, 2026-12-22; merged as T-28)
Problem: dataset, split, batch size and git commit are saved nowhere; the builder passes no `manifest_fields` (builder.py:305).
Change: `build(..., manifest={...})`, and the same for `resume`.
Saves: a second metadata file per run.
Risk: low.

## F-12 Give the scheduler factory its length
Status: approved (user, 2026-12-22)
Problem: `total_steps` is typed by hand (e1.yml:54) and a wrong value fails silently: a one-cycle of 6800 steps run for 1700 ends near its peak LR.
Change: `FitStage` passes `total_steps=trainer.scheduler_steps(...)` to the scheduler factory; it leaves the YAML.
Saves: a hand-computed number in every config.
Risk: medium. Every scheduler factory must accept it; reject a value left in the YAML.

## F-13 Settings per fit stage
Status: proposed
Problem: every fit shares one optimiser, schedule and epoch count (builder.py:234-248), so fine-tuning at a lower LR cannot be written.
Change: optional `training` and `optimizer` overrides on a fit stage.
Saves: a second experiment for each fine-tune.
Risk: medium. Design with F-04; needs F-10 and F-12.

## F-14 Record the traceback of a failed trial
Status: done (approved by user, 2026-12-22; merged as T-25)
Problem: `Trial` calls `router.close()` (experiment.py:47-53), bypassing `OutputRouter.__exit__`, so only `failed` is saved.
Change: `Trial` uses its router as a context manager.
Saves: searching cluster logs.
Risk: low. The status event is renamed from `experiment/status` to `status`.

## F-15 Run the preflight on two samples
Status: proposed
Problem: every model runs on a full training batch on the CPU first (builder.py:231).
Change: `_preflight_sample` keeps the first 2 samples.
Saves: up to about a minute per trial (upper bound from one smoke run).
Risk: low.

## F-16 Per-class weights in `DKD`
Status: done (approved by user, 2026-12-22; merged with T-24)
Problem: `KD` takes `weight` but `DKD` does not (distillation.py:54), so "other" (80% of images) dominates it and E2 is unfair when KD is class-weighted. From T-01.
Change: `DKD(alpha, beta, T, weight=None)`, weighting images as `KD` does.
Saves: a duplicate DKD in `experiments/`.
Risk: low; default unchanged.

## F-17 Correct and extend `inference_cost`
Status: done (approved by user, 2026-12-22; merged as T-23; CUDA paths not yet run)
Problem: benchmarks.py:20-45 undercounts ViT attention FLOPs, reports 0 parameters for a dynamic-int8 layer, has no throughput or peak memory, and alters the caller's model. From T-04 and T-07.
Change: `inference_cost(model, example, *, batch_sizes=(1, 2, ..., 1024), weight_bits=None)` works on a copy, adds throughput, its batch size, peak memory and nominal size, and records device and precision.
Saves: a second cost script.
Risk: low; `gflops` and `size_mb` values change. T-09 depends on it.

## F-18 Evaluate at a stated precision
Status: proposed
Problem: the evaluator never uses autocast (evaluator.py:64-67), so bf16 cost would sit beside fp32 quality. From T-04.
Change: optional `precision` on evaluate and benchmark stages, default fp32.
Saves: custom evaluation loops.
Risk: low.

## F-19 Restore RNG state with a completed fit
Status: proposed (user, 2026-12-22: not yet; ask again before phase 2)
Problem: `FitStage.restore` loads only `last["graph"]`, so a later fit in a resumed trial starts from different random state (data order, dropout) than in an uninterrupted one. From the T-12 review, by reading.
Change: `restore` also calls `set_rng_state(last["rng"], ctx.trainer.device)`. No YAML change.
Saves: no experiment code; makes a multi-fit resume exact. Needed before phase 2.
Risk: low. Affects only resumed trials with a completed fit. Needs a two-fit resume test.

## F-20 Finish the benchmark stage after F-17
Status: done (approved by user, 2026-12-22; merged as T-31; not yet run on CUDA)
Problem: from T-23. `BenchmarkStage` deep-copies the model itself (stages.py:179), which still fails on a student pruned just before. Device and dtype are only logged, so a run folder does not say what its costs were measured on. A recipe cannot pass `batch_sizes` or `weight_bits`.
Change: drop the stage's copy, since `inference_cost` makes its own; write one message event with device and dtype; accept optional `batch_sizes` and `weight_bits` on the benchmark step.
Saves: a custom benchmark script for quantised and pruned students.
Risk: low. The new YAML fields are optional.

## F-21 Finite DIST gradient at uniform predictions
Status: done (approved by user, 2026-12-22; merged with T-24)
Problem: from T-08 (S-01). torchvision zero-initialises the ViT head, so `vit_ti` starts with uniform predictions, and `pearson` (lwfm/techniques/distillation.py) divides by |a||b| + 1e-8 with |a| = 0. The first gradient norm is 4.4e7 (resnet18: 17), and training with SGD on random data was NaN by step 4.
Change: clamp each norm in `pearson`, e.g. `clamp_min(1e-4)`; the value needs testing. YAML unchanged.
Saves: a special ViT head initialisation in `experiments/`.
Risk: low to medium. Changes DIST slightly when predictions are near uniform. Needs a known-value test.
As built: each norm is floored at 0.1 * mean, not a fixed value, because no fixed value suits both 11 and 1000 classes. DIST departs from the paper only for near-constant predictions.

## F-22 Record a trial that fails while it is being built
Status: done (approved by user, 2026-12-22; merged as T-35)
Problem: from the T-25 review. The sinks open before `LossComposer` and `Recipe` are built (builder.py:245), so if every loss weight is 0, or two stages share a name, the folder says `running` forever with no traceback (both reproduced).
Change: build the loss composer and the recipe before the sinks. YAML unchanged.
Saves: mistaking a failed trial for one that is still running.
Risk: low.

## F-23 Exact resume after a crash with BatchNorm
Status: done as a comment only, as the user asked (2026-12-22; merged as T-35)
Problem: from the T-25 review. After a Python exception or Ctrl-C between a forward pass and the optimizer step, `on_fit_end` (callbacks.py:282) replaces an exact `last.pt` with one whose BatchNorm statistics already include the lost batch. Hard kills are unaffected.
Change: keep the last periodic checkpoint in that case, or qualify "exactly" in the documentation (trainer.py:62).
Saves: nothing in experiments.
Risk: low. The effect is slight.

## F-24 Name the CPU and the GPU in use in the manifest
Status: proposed
Problem: from T-34. `manifest.json` holds only the OS platform and GPU 0's name, so timings from two CPU models on one OS are pooled, and a run on another GPU is credited to GPU 0.
Change: record the CPU model and the name of the device the trial used.
Saves: nothing now; the pipeline only uses `cuda:0`.
Risk: low. Low priority.

## F-25 Blocking copies to MPS
Status: rejected (user, 2026-12-22): the target is the CUDA cluster, so no work goes into Mac support. Do not trust training runs on MPS
Problem: from T-15. `to_device` (lwfm/core/batch.py) copies unpinned batches with `non_blocking=True`. On MPS a tiny test trial then trained on corrupt data: mean logits near 1e32, against 0.01 with blocking copies. Any earlier MPS result is suspect.
Change: `non_blocking` only when the device is CUDA.
Saves: nothing in experiments; makes local Mac runs valid.
Risk: low. MPS copies are slightly slower.

## F-26 Refuse a sweep that has a row which cannot be built
Status: proposed
Problem: from the T-28 review. A row whose loss weights are all 0, or a recipe with two stages of one name, fails only when it is reached (builder.py:244), so the sweep stops partway and the remaining rows never run.
Change: `ExperimentConfig` rejects both, for every row, before any training.
Saves: lost cluster time.
Risk: low.

## F-27 Two small gaps left by F-11 and F-22
Status: proposed
Problem: `build_from_yaml` cannot pass manifest fields (builder.py:108), and `sinks=["local", "bogus"]` leaves a run folder that says `running` (builder.py:354).
Change: `build_from_yaml` takes `manifest` and passes it on; sink names are checked before any sink opens.
Saves: nothing in the pipeline today, which calls `build` with valid sinks.
Risk: low.
