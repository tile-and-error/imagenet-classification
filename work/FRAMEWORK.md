# Framework proposals

Nothing in `lwfm/` changes until its proposal here says `Status: approved`, and only the user
can approve one. Found by reading `simple-kd` at c78527b.

## F-01 Make the benchmark stage measure something
Status: proposed
Problem: `BenchmarkStage.execute` returns empty results, although `inference_cost` exists in
`lwfm/evaluation/benchmarks.py` and the default recipe includes a benchmark.
Change: the stage calls `inference_cost` on the chosen deployed node and writes each value as
`benchmark/<metric>`. The YAML is unchanged.
Saves: a separate cost script for every experiment.
Risk: low. Runs that list a benchmark stage take slightly longer.

## F-02 Save `fit.best` and load the weights a stage names
Status: proposed
Problem: `FitStage` never gives `ModelCheckpoint` a metric, so no best weights are saved.
`EvaluateStage` and `BenchmarkStage` never receive `weights`, so a recipe asking for
`fit.best` silently scores the last weights in memory.
Change: pass `objective` to the checkpoint, and load the named weights before each stage.
Saves: custom checkpoint handling. Makes existing YAML mean what it says.
Risk: medium. Scores of recipes that use `fit.best` will change. Metrics read the whole graph,
so training-only nodes such as probes need a defined behaviour. Resume must be covered.

## F-03 Skip nodes that nothing reads
Status: proposed
Problem: a loss with weight 0 is dropped, but its teacher is still built and run on every
batch (`ExecutionGraph.forward`). The reference YAML says it need not run. One large YAML
listing several teachers would pay for all of them in every trial.
Change: do not build frozen nodes that no active loss, metric or other needed node reads.
Saves: one YAML file per teacher set-up.
Risk: medium. Changes which nodes appear in a run's graph and checkpoints.

## F-04 A recipe stage for compression
Status: proposed
Problem: the recipe allows only fit, evaluate and benchmark, so quantising or pruning cannot
sit between two stages.
Change: to be designed after the `quantisation` and `pruning` research. Likely a `transform`
stage that calls a registered factory on a deployed node and publishes new weights.
Saves: a second pipeline for compressed models.
Risk: high. Quantised modules may not load from a plain `state_dict`. Do not approve yet.

## F-05 Build the callbacks listed in the YAML
Status: proposed
Problem: `callbacks` entries are validated, then ignored without a message.
Change: `ExperimentBuilder.build` takes `callback_factories`, as it does for losses.
Saves: custom runners for loss ramps, early stopping and gradual pruning.
Risk: low.

## F-06 Set batch limits from the YAML
Status: proposed
Problem: `Trainer` has `limit_train_batches` and `limit_val_batches`, but `TrainingConfig`
does not, so a smoke config cannot run for only a few batches.
Change: add both to `TrainingConfig`.
Saves: separate tiny datasets for smoke runs.
Risk: low.

## F-07 Stop ignoring `lwfm/data/`
Status: proposed
Problem: `.gitignore` has `data*/`, which matches `lwfm/data/`. New files there are left out
of commits and of `ruff check .`, and `collate.py` already has 2 hidden lint errors.
Change: add `!lwfm/data/` to `.gitignore`.
Saves: lost files.
Risk: none, apart from the 2 lint errors becoming visible. The Stop hook in
`.claude/settings.json` fails on lint errors, so fix them in the same change.
