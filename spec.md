# Experiment Specification

## Purpose

One YAML file describes one `lwfm` experiment: how user components are wired
together, the value of every hyperparameter, the workflow, and optionally a
search over hyperparameters. YAML is not an object-construction language and has
no catalog: every model, loss, metric, optimizer and callback is built by a user
factory registered in Python under the same name as its YAML entry.

Two goals decide every rule below:

1. **Descriptive and customisable.** Any hyperparameter of any user component can
   be recorded and searched, without `lwfm` knowing what it means.
2. **Easy to read.** The file reads top to bottom as one concrete run, followed by
   a single `search:` section saying what varies. The expanded trial table is
   always shown before anything runs.

An experiment fixes one architecture. Different architectures are different
experiments (separate files), compared afterwards on validation results (see
[Comparing experiments](#comparing-experiments)).

## Example

`experiments/kd_resnet18.yaml`:

```yaml
schema_version: 1
name: kd_resnet18
seeds: [101, 202, 303]

models:
  student:
    inputs: [inputs.image]
    outputs: [logits]
    params:
      dropout: 0.1
  teacher:
    inputs: [inputs.image]
    outputs: [logits]
    frozen: true
  student_ema:
    ema_of: student
    deploy: true
    params:
      momentum: 0.9999

losses:
  ce:
    inputs: [student.logits, targets.class]
    params:
      weight: 1.0
      label_smoothing: 0.1
  kd:
    inputs: [student.logits, teacher.logits]
    params:
      weight: 0.5
      temperature: 4.0

metrics:
  top1:
    inputs: [student.logits, targets.class]
  ema_top1:
    inputs: [student_ema.logits, targets.class]
  ema_top5:
    inputs: [student_ema.logits, targets.class]

optimizer:
  params:
    lr: 0.1
    weight_decay: 5.0e-5

objective:
  metric: val/ema_top1
  goal: max

training:
  max_epochs: 90
  precision: bf16

search:
  product:
    - values:
        ce_only:
          kd.weight: 0.0
        logit_kd:
          kd.weight: 0.5
          kd.temperature: 4.0
        soft_kd:
          kd.weight: 1.0
          kd.temperature: 2.0
    - grid:
        optimizer.lr: [0.1, 0.2]
        student.dropout: [0.0, 0.1]
```

Without `search:`, this is one run per seed. With it, it is `3 x 2 x 2 = 12`
configurations, each run with 3 seeds: 36 runs. `recipe:` is omitted, so the
[default recipe](#recipe-and-artifacts) runs.

Factories matching this file:

```python
def make_student(*, dropout: float) -> nn.Module:
    return ResNet18(num_classes=1000, dropout=dropout)


def make_teacher() -> nn.Module:
    return load_resnet50(TEACHER_CHECKPOINT)


def make_ce(*, label_smoothing: float) -> nn.Module:
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def make_kd(*, temperature: float) -> nn.Module:
    return KDLoss(temperature)


def make_sgd(
    parameters: Iterable[nn.Parameter], *, lr: float, weight_decay: float
) -> torch.optim.Optimizer:
    return torch.optim.SGD(
        parameters, lr=lr, weight_decay=weight_decay, momentum=0.9, nesterov=True
    )


top1 = partial(MulticlassAccuracy, num_classes=1000, top_k=1)  # registered as top1 and ema_top1
top5 = partial(MulticlassAccuracy, num_classes=1000, top_k=5)  # registered as ema_top5
```

## Factories

How factories are handed to `lwfm` is not part of this specification. What is
fixed is the form of each factory and how YAML maps onto it.

| YAML entry | Factory form | Returns |
| --- | --- | --- |
| `models.<name>` | `(**params)` | `nn.Module` |
| `losses.<name>` | `(**params)`, excluding `weight` | callable returning a scalar tensor |
| `metrics.<name>` | `(**params)` | `torchmetrics.Metric` |
| `optimizer` | `(parameters, **params)` | `torch.optim.Optimizer` |
| `scheduler` | `(optimizer, **params)` | learning-rate scheduler |
| `callbacks.<name>` | `(**params)` | `Callback` |

- Every entry has exactly one factory registered under its name, and every
  factory has an entry. The exception is an [`ema_of` node](#ema-nodes), which has
  no factory. One factory may be registered under several names (`top1` and
  `ema_top1` above).
- Factories are called afresh for every run, so stateful objects are never shared
  between runs.
- `parameters` (the graph's trainable parameters) and `optimizer` are supplied
  by `lwfm`, positionally.
- The data module is supplied in Python, not built from YAML. It owns splits,
  preprocessing, batching and workers, and is shared by every run of an
  experiment so that all runs see the same splits. A split name in YAML (`train`,
  `val`, `test`) selects one of its splits.
- Output sinks are chosen in Python and default to the console.
  The device is also set in Python, so one file runs unchanged on any machine.

### Hyperparameters are required keyword arguments

> A factory's hyperparameters are its parameters **without a default**, after the
> positional arguments `lwfm` supplies; `*args` and `**kwargs` are ignored. The
> entry's `params` keys must equal that set exactly. This is checked before
> anything is built.

Consequences:

- Every hyperparameter has a value in YAML, so every one is recorded.
- Anything with a default, including arguments bound with `functools.partial`, is
  a fixed implementation choice and cannot be set from YAML. To make it a
  hyperparameter, make it a required keyword argument.
- Library classes usually default everything (`nn.CrossEntropyLoss`,
  `torch.optim.SGD`), so they can be registered directly with no `params`. To
  record or search one of their arguments, write a two-line factory such as
  `make_ce` above.
- An entry whose factory has no required arguments omits `params`.
- Prefer keyword-only parameters (`*, dropout: float`), so the signature reads as
  the list of the factory's hyperparameters.

There are three deliberate exceptions:

| Exception | Rule |
| --- | --- |
| loss `weight` | Required in every loss's `params`; it is the loss's weight in the total, not a factory argument. A loss factory may not declare `weight`. |
| `ema_of` node | `params` configure `lwfm`'s built-in EMA, whose only hyperparameter is `momentum`. |
| metric `params` | Allowed, but may not be searched: how results are measured is not a hyperparameter. |

### Addresses

Each hyperparameter has the short address `<entry>.<param>`: `student.dropout`,
`kd.weight`, `optimizer.lr`. The same address is used in `search:`, in the trial
table and in results. It is unambiguous because entry names are unique across
`models`, `losses`, `metrics` and `callbacks`, and `optimizer` and `scheduler`
are reserved. Entry names cannot contain `.`.

## Sections

| Section | Required | Contents |
| --- | --- | --- |
| `schema_version` | yes | `1` |
| `name` | yes | Experiment name; also its output directory. |
| `seeds` | yes | Replicate runs of every configuration. |
| `models` | yes | Graph nodes. |
| `losses` | yes | Weighted loss terms. |
| `metrics` | yes | Validation and evaluation metrics. |
| `optimizer` | yes | Optimizer hyperparameters. |
| `scheduler` | no | Scheduler hyperparameters. |
| `callbacks` | no | Callback hyperparameters. |
| `objective` | yes | The metric that selects checkpoints and configurations. |
| `training` | yes | Training-loop settings. |
| `recipe` | no | Workflow stages; a default is used when omitted. |
| `search` | no | Hyperparameter search. |

There is no `outputs`, `runtime`, `data` or `deployed_nodes` section: the output
directory comes from `name`, sinks and device are set in Python, the data module
is supplied in Python, and deployment is a flag on a model. Unknown keys are
errors. Each run records its fully resolved configuration, defaults included.

### Models

| Field | Default | Meaning |
| --- | --- | --- |
| `inputs` | required | Values passed to the module, in order. |
| `outputs` | required | Names of the returned values; `logits` is published as `<node>.logits`. |
| `frozen` | `false` | No parameter gradients; always in evaluation mode. |
| `deploy` | `false` | May be benchmarked or exported; `fit` saves its weights. |
| `ema_of` | none | Makes this node an exponential moving average of another. |
| `params` | `{}` | Hyperparameters of the node's factory. |

Values are named `<group>.<field>` for batch fields (`inputs.image`,
`targets.class`) and `<node>.<output>` for node outputs (`student.logits`).

At least one node must have `deploy: true`. A resumable training state is never
a deployment artifact, and benchmark/export stages only accept deployed nodes,
so a teacher or training-only node cannot be measured by accident.

Every resolved configuration is checked by running the graph once on a sample
batch, so a hyperparameter combination that breaks shapes fails before training.

### EMA nodes

```yaml
student_ema:
  ema_of: student
  deploy: true
  params:
    momentum: 0.9999
```

An EMA is two relationships: the node starts as a copy of its source, and after
every optimizer step `ema <- m * ema + (1 - m) * source`. The first cannot be
expressed by per-node factories (one factory cannot see another's module), so it
is declared in YAML instead of being set up by hand with callbacks. `ema_of`
means:

1. the node is a copy of the source module, made after seeding, so both start
   with identical weights;
2. it inherits the source's `inputs` and `outputs`, and is frozen;
3. after every optimizer step it moves towards the source with momentum `m`,
   taken from `params` like any other hyperparameter.

The source must exist, must not be frozen, and must not itself be an EMA node.
Losses may read an EMA node (mean teacher, DINO-style self-distillation); if none
does, it only needs to run during validation.

### Losses

```yaml
losses:
  kd:
    inputs: [student.logits, teacher.logits]  # passed to the loss in this order
    params:
      weight: 0.5        # weight in the total loss
      temperature: 4.0   # make_kd(temperature=4.0)
```

The total loss is the weighted sum of all terms. `weight` is finite and
non-negative. A weight of `0` removes the term entirely: it is not built or
evaluated, its other hyperparameters have no effect, and nodes read only by it
(for example the teacher) need not run during training. There is no `enabled`
field.

### Metrics

```yaml
metrics:
  ema_top1:
    inputs: [student_ema.logits, targets.class]  # passed to update() in this order
```

Metrics are computed on validation during `fit` and by `evaluate` stages, and
reported as `<split>/<metric>`, for example `val/ema_top1`.

### Optimizer, scheduler and callbacks

```yaml
optimizer:
  params: {lr: 0.1, weight_decay: 5.0e-5}

scheduler:
  interval: step              # step or epoch
  params: {warmup_steps: 5000}

callbacks:
  kd_ramp:
    params: {ramp_steps: 10000}
```

Callbacks have the same shape as every other entry. A callback factory that needs
fixed arguments, such as node or loss names, binds them in Python, for example
`partial(LossWeightRamp, "kd")`.

### Objective

```yaml
objective:
  metric: val/ema_top1
  goal: max                   # max or min
```

The objective is declared once and used twice: `fit` keeps the checkpoint where
it is best (`fit.best`), and a search selects the configuration with the best
mean across seeds. The split must be `val`.

### Training

`max_epochs`, `max_steps`, `val_every_n_steps`, `accumulate_grad_batches`,
`clip_grad_norm` and `precision` are plain scalars. They cannot be searched,
which keeps the training budget identical across runs.

## Recipe and artifacts

Stages run in order. Each stage is a single-key mapping whose key is its type.
Its name is its type unless `name:` is given; names are unique. When `recipe:` is
omitted, this default runs:

```yaml
recipe:
  - fit:
      train_split: train
      val_split: val
  - evaluate:
      weights: fit.best
      split: val
  - benchmark:
      weights: fit.best
```

| Stage | Inputs | Outputs |
| --- | --- | --- |
| `fit` | the run's graph; `train_split`; optional `val_split` | `best`, `last` (deployable weights), `state` (resumable) |
| `evaluate` | `weights: <stage>.<output>`; `split`; optional `metrics` (default all) | measurements |
| `benchmark` | `weights: <stage>.<output>`; `node` if several are deployed | measurements |
| `export` (later) | `weights`; `node` | exported artifact |

- Outputs are fixed by the stage type, so a recipe never declares them.
- `<stage>.<output>` is the only artifact reference, and it must name an output
  of an earlier stage. A split is a plain name (`split: val`).
- `fit` always trains the graph built for the run and saves `best` and `last`
  weights for every deployed node.
- An experiment with `search:` may not use the `test` split anywhere in its
  recipe.

## Search

`search:` holds exactly one strategy. A strategy is a single-key mapping whose
key is its type:

| Strategy | Shape | Meaning |
| --- | --- | --- |
| `grid` | `{address: [value, ...], ...}` | Cartesian product of independent value lists. |
| `values` | `{id: {address: value, ...}, ...}` | Named sets of values that only make sense together. |
| `product` | `[strategy, ...]` | Cartesian product of the child strategies' results. |

Each resulting configuration replaces the base values at its addresses. Every
address must already exist in the base `params`, so the file without `search:` is
always a complete, runnable experiment.

### `grid`

Every combination is run, so use it only when every combination is meaningful:

```yaml
search:
  grid:
    optimizer.lr: [0.05, 0.1, 0.2]
    student.dropout: [0.0, 0.1]
```

This gives `3 x 2 = 6` configurations. A hyperparameter whose value is a list
takes a list of lists:

```yaml
search:
  grid:
    student.widths: [[32, 64, 128], [64, 128, 256]]
```

### `values`

One configuration per named choice. Use it for coupled values, which a grid would
combine into meaningless pairs:

```yaml
search:
  values:
    ce_only:
      kd.weight: 0.0
    logit_kd:
      kd.weight: 0.5
      kd.temperature: 4.0
    soft_kd:
      kd.weight: 1.0
      kd.temperature: 2.0
```

This gives 3 configurations, and the choice ID (`logit_kd`) appears in the trial
table. Choices may set different addresses; an address a choice leaves out keeps
its base value.

### `product`

Combines fixed ablations with independent grids:

```yaml
search:
  product:
    - values:
        ce_only: {kd.weight: 0.0}
        logit_kd: {kd.weight: 0.5, kd.temperature: 4.0}
    - grid:
        optimizer.lr: [0.1, 0.2]
        student.dropout: [0.0, 0.1]
```

This gives `2 x 2 x 2 = 8` configurations. An address may appear in only one
factor. Factors may themselves be `product`s, though a flat list is easier to
read.

### Trial table

Before anything runs, the search is expanded and shown as a table. Only columns
that vary are tabulated; fixed values are listed once:

```
kd_resnet18: 12 configs x 3 seeds = 36 runs
fixed:  ce.weight=1.0  ce.label_smoothing=0.1  student_ema.momentum=0.9999
        optimizer.weight_decay=5e-05
seeds:  101 202 303

trial  values    kd.weight  kd.temperature  optimizer.lr  student.dropout
t000   ce_only   0.0        -               0.1           0.0
t001   ce_only   0.0        -               0.1           0.1
t002   ce_only   0.0        -               0.2           0.0
...
```

When a loss's `weight` is 0, its other hyperparameters are shown as `-` and
ignored, and configurations that become identical are merged; identical
configurations never run twice. The same table, with seeds and metrics added, is
written to `trials.csv`. It is meant to be queried with ordinary tools (pandas,
polars, DuckDB); there is no query language.

The YAML says which values can occur. An optional Python filter over the rows of
this table, keyed by address, may remove combinations; it can never add values
that are not in the file. Its output table is the record of what ran.

### Validation

A search is rejected for: an unknown address; an address outside `params`
(wiring, `training`, `recipe`, `seeds`, or a whole entry); a searched metric
parameter; an empty grid list or empty `values`; an address in two `product`
factors; duplicate choice IDs; and any use of the `test` split.

### Selection

For each configuration, the objective is averaged over seeds, and the best
configuration is chosen by `objective.goal`. The result is written as
`best.yaml`: the base file with the winning values substituted, `search:`
removed, and `name: <name>_final`. To get the final result, add a test evaluation
to its recipe and run it once. The test result confirms the selected
hyperparameters; it must not feed back into the search.

## Outputs

Each invocation writes to `<root>/<name>/<started_at>/`, where `root` defaults to
`runs`:

```
runs/kd_resnet18/2026-11-29_14-03-22/
  experiment.yaml          # the file as given
  trials.csv               # one row per run: addresses, choice IDs, seed, metrics
  best.yaml                # only with search:
  t000_s101/
    config.resolved.yaml
    manifest.json
    best.pt  last.pt  state.pt
```

These files are always written, whatever sinks are chosen, because selection and
reproducibility depend on them. The manifest records the resolved configuration,
data fingerprint, environment, source revision, events and artifact hashes.

## Parsing

- Duplicate keys are errors, so two `values` choices cannot share an ID.
- Floats follow YAML 1.2, so `1e-3` is a float. (YAML 1.1 parsers such as PyYAML
  read it as a string.)
- Unknown keys anywhere are errors.

## Comparing experiments

Architectures are separate experiments, for example `kd_cnn_text.yaml` and
`kd_vit_text.yaml`. Compare them on each experiment's best mean validation
objective, never on test. The comparison is only fair if the files agree on
`seeds`, `objective`, `training`, `recipe` and the data module, so diff those
before comparing. Then run the winning `best.yaml` once on test.

## Researcher walkthrough: distilled text recognition

The question is: **which student architecture, tile layout and distillation
weighting gives the best character-list predictions for handwritten text on
varied backgrounds?**

- **Define the outcome first.** The objective is validation character error rate
  (`goal: min`). Exact-sequence and per-character accuracy are secondary metrics;
  latency and model size come from `benchmark` and break ties.

- **Supply one project data module.** It yields `inputs.image`,
  `targets.characters` and `meta.sample_id`, and owns decoding, background
  augmentation, collation and the splits. Split by writer or document, so the
  same writer/background combination cannot appear in both training and test.

- **Write the factories once.** Each takes its hyperparameters as required
  keyword arguments, such as
  `make_cnn_student(*, tile_layout: str, dropout: float)`; everything fixed stays
  a default or a `partial`. The same factories serve every run.

- **One file per architecture.** The CNN experiment treats the tile layout as a
  hyperparameter; the ViT experiment has no tile layout to search:

  ```yaml
  schema_version: 1
  name: kd_cnn_text
  seeds: [101, 202, 303]

  models:
    student:
      inputs: [inputs.image]
      outputs: [character_logits]
      params:
        tile_layout: centred_3x2
        dropout: 0.1
    teacher:
      inputs: [inputs.image]
      outputs: [character_logits]
      frozen: true
    student_ema:
      ema_of: student
      deploy: true
      params:
        momentum: 0.999

  losses:
    character_ce:
      inputs: [student.character_logits, targets.characters]
      params: {weight: 1.0}
    kd:
      inputs: [student.character_logits, teacher.character_logits]
      params: {weight: 0.5, temperature: 2.0}

  metrics:
    character_error_rate:
      inputs: [student_ema.character_logits, targets.characters]
    exact_sequence_accuracy:
      inputs: [student_ema.character_logits, targets.characters]

  optimizer:
    params: {lr: 0.001, weight_decay: 0.05}

  objective:
    metric: val/character_error_rate
    goal: min

  training:
    max_epochs: 30

  search:
    product:
      - values:
          ce_only: {kd.weight: 0.0}
          logit_kd: {kd.weight: 0.5, kd.temperature: 2.0}
      - grid:
          student.tile_layout: [centred_3x2, centred_2x1]
          optimizer.lr: [0.0003, 0.001]
  ```

  `kd_vit_text.yaml` is identical except for `name`, the student's `params`, and
  the absence of `student.tile_layout` from the grid.

- **Keep the baseline fair.** Same data module, augmentation, seeds, training
  budget, validation schedule, objective and output vocabulary for every student.
  If the CNN and ViT input representations differ materially, record that as part
  of the experiment rather than changing it quietly.

- **Use `values` for coupled choices.** `ce_only` and `logit_kd` are named
  candidates, so no configuration pairs disabled distillation with a KD
  temperature.

- **Read the result as a set of values.** Each experiment's `best.yaml` holds the
  winning tile layout, KD choice and learning rate together with all unchanged
  base values. Compare the experiments' best validation CER, pick the
  architecture, then run its `best.yaml` once with a test evaluation.
