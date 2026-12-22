# Goal

Build one generic, configurable experiment for compressing vision models, on top of the
`lwfm` library, and use it to find which combinations of techniques give the best trade-off
between accuracy and inference cost. Prove it on ImageNet classification, then ImageNet-S
segmentation, then whole-slide pathology images (WSIs) from TCGA and others.

| Technique | What to vary |
|---|---|
| Knowledge distillation (KD) | teacher, number of teachers, how they are aggregated, what is matched (logits, features, both), loss |
| Quantisation | post-training (PTQ) or quantisation-aware (QAT), bit width, with or without KD |
| Pruning | structured or unstructured, criterion, sparsity, one-shot or gradual |
| Tile selection | WSIs only: which tiles of a slide to process |

The student is the point of the project: a small, cheap model that keeps the teacher's
quality. Everything else exists to improve it or to measure it.

This file is the brief for every agent. The orchestrator runs it; the other roles read it
for context. `.claude/CLAUDE.md` holds the design principles and code style, and wins if the
two disagree.

# Setup (done once, by a human)

```bash
git switch -c kd-pipeline simple-kd           # integration branch; simple-kd is ahead of main
echo '.claude/worktrees/' >> .gitignore
# Worktrees branch from the current HEAD, and find the shared data and runs folders
f=.claude/settings.local.json
jq --arg r "$PWD" '.worktree.baseRef = "head" | .env.KD_DATA = "\($r)/data" | .env.KD_RUNS = "\($r)/runs"' $f > $f.tmp && mv $f.tmp $f
git add .gitignore .claude/agents PROMPT.md work research
git commit -m "Add multi-agent workflow"
claude --agent orchestrator "Run PROMPT.md"
```

Without `baseRef: head`, worktrees start from `origin/main`, which lacks all of
`experiments/utils`. Do not commit the project specification PDF: it holds the team's names
and student numbers.

# Context

## The project

CS407 is a six-person, fourth-year group project: *Lightweight Foundation Models for
Whole-Slide Image Representation Learning*. Pathology foundation models are accurate but
expensive to run. Pathology KD work mostly yields general-purpose encoders evaluated on
classification; the specification found none that combines distillation with quantisation.
That gap is the contribution:

1. **Compound compression.** Distil a foundation model into task-specific students, then
   quantise them. Do the savings compound, and how does accuracy degrade?
2. **Compare distillation variants.** Which teacher outputs to match, and which
   teacher-student pairs (CNN and ViT students), give the best cost-accuracy trade-off?
3. **Measure cost properly**, on real hardware, with several metrics.

Deliverables, by priority:

- **Must:** an architecture-agnostic KD pipeline; prototypes with various teachers on
  natural images; pathology classification with a foundation-model teacher.
- **Should:** pathology segmentation; TIAToolbox integration.
- **Could:** faster inference plugins in Rust; energy and carbon estimates.

Pruning and tile selection are additions to the specification, so they rank below KD and
quantisation when time is short.

**Timeline.** Term 1 weeks 6-9 were ImageNet classification; the Christmas break is buffer.
Term 2: week 2 segmentation, weeks 3-4 pathology classification, weeks 5-7 pathology
segmentation, week 8 TIAToolbox, weeks 7-10 the report.

**Starting points the specification cites**

- KD: Hinton 2015. Pathology KD: H0-mini (2501.16239), Pathryoshka (2511.23204, multi-teacher),
  DistillPath (2608.17872), Cai et al. (2602.14010), Virchow2G Mini, GigaPath-Flash,
  Lv et al. 2026 (segmentation).
- Quantisation: Jacob 2017 (1712.05877), LSQ (1902.08153), Nagel 2021, Q-ViT (Li 2022),
  Polino 2018 and Mishra 2017 (both with KD).
- Cost: The Efficiency Misnomer (2110.12894). ImageNet-S: 2106.03149.

## Evaluation

| Stage | Quality |
|---|---|
| ImageNet | top-1, top-5 |
| Tiny-ImageNet subset with a large "other" class | balanced accuracy, macro-F1, top-1 |
| ImageNet-S | mIoU over all classes and background |
| Pathology | each benchmark's own metric (e.g. Dice for PUMA and BEETLE) |

Always report cost beside quality, on the same GPU and input size, at a stated precision:
parameters, model size (summed over each weight's bit width), FLOPs, throughput at its best
batch size, latency, and peak GPU memory. No single one is enough, because they can disagree.
TCGA results may be optimistic, since some foundation models were pretrained on TCGA.

## The code

`lwfm/` is the framework. An experiment is a YAML file plus Python factories: the YAML names
models, losses and metrics and wires them together by name (`student.logits`,
`targets.class`), and a factory registered under the same name builds each one.

| Path (on `simple-kd`) | Holds |
|---|---|
| `lwfm/core/` | config schema (`config.py`), execution graph, naming |
| `lwfm/orchestration/` | `ExperimentBuilder`, recipe stages, hyperparameter rows, resume |
| `lwfm/training/` | `Trainer`, callbacks, step functions |
| `lwfm/techniques/distillation.py` | `KD`, `DKD`, `DIST`, `EmbedCos`, `EmbedMSE` |
| `lwfm/evaluation/` | evaluator, metrics, `inference_cost` |
| `lwfm/results/` | event sinks, plots, curves, `completed_runs` |
| `configs/experiments/full_kd_example.yaml` | every YAML option, annotated |
| `experiments/kd/` | the pattern to generalise: `e1`-`e4.yml`, `smoke.yml`, `run.py`, cluster scripts |
| `experiments/utils/` | shared data, model, loss and optimiser factories; `runner.py` registers them |
| `experiments/old_kd/` | superseded; read for ideas only |

- Students: `resnet18`, `vit_ti`. Teachers: `resnet50`, `resnet34`, `vit_b16`,
  `vit_b16_swag`, `dinov2_b14`. Each returns `{"logits": [B, C], "embed": [B, D]}`.
- Data: `tiny-imagenet` and `imagenet-1k`. E1-E4 use Tiny ImageNet, with 10 named classes and
  40 merged into "other".
- `run.py` holds each sweep's `ROWS`: one trial per row and seed. Rows set
  `<entry>.<param>` addresses that already exist in the YAML.
- A trial writes `runs/<name>/<time>/t<row>_s<seed>/` with `experiment.json` (config and
  seed), `manifest.json` (environment), `events.jsonl`, `summary.json` (final values),
  `status.json` and `checkpoints/`.
- The cluster is DCS batch compute, reached with `ssh kudu`:
  `bash experiments/kd/submit.sh smoke`.

**State of results:** only the KD smoke test has completed on the cluster (one epoch), so
nothing is yet known about which settings work.

**Traps**

- The reference YAML documents features that do not exist yet. See `work/FRAMEWORK.md`
  before relying on `fit.best`, `benchmark`, `callbacks`, `ema_of` or `evaluate.weights`.
- Every node in the graph runs on every batch, even if its loss weight is 0. An unused
  teacher still costs its full forward pass.
- `.gitignore` has `data*/`, which matches `lwfm/data/`. New files there are skipped by
  `git add` and by `ruff check .` without a message.
- YAML floats need a dot: `1.0e-3`, not `1e-3`.

# What to build

## One experiment, few YAML files

`experiments/pipeline/` replaces the one-file-per-question layout of `experiments/kd/`:

```
experiments/pipeline/
├── classification.yml     # the full specification for the task
├── segmentation.yml       # phase 3
├── sweeps.py              # named sets of ROWS
├── run.py                 # python -m experiments.pipeline.run classification --sweep kd_loss
├── smoke/                 # small versions, one per combination worth checking
└── report/                # tables and plots, read from run folders
```

- A technique is chosen by changing values, never by writing a new script. A new teacher,
  student, loss or compression method is one factory plus one YAML entry.
- Each file explains its options in comments, as `experiments/kd/e1.yml` does.
- Compression is part of the recipe: train, compress, optionally fine-tune, evaluate,
  benchmark. The dense student and every compressed version are scored the same way.
- Keep shared code in `experiments/utils/{data,models,training}/`, adding `compression/`.

Aim for this shape, and treat it as a design to test: if the framework makes one file
impractical, say why and propose the smallest fix.

## Reports a human can extend

`experiments/pipeline/report/` is the part people will edit most, so keep it plain:

- One loader turns `runs/` into a single table: one row per trial, with its settings,
  quality metrics and cost metrics.
- Each table or plot is one function from that table to a figure or CSV, listed in one
  dictionary. Adding a plot means adding one function and one line.
- One command regenerates everything into `reports/<name>/`, with an index page.
- Start with: a results table (mean and standard deviation over seeds), quality against each
  cost metric with the Pareto front, the gain of each technique over the plain student,
  training curves, and accuracy against bit width and sparsity.
- State the number of seeds and epochs on every output. Mark smoke runs, and leave them out
  by default.

# Phases

Work on the earliest unfinished phase. Research may run one phase ahead.

| Phase | Scope | Done when |
|---|---|---|
| 0. Foundation | framework gaps, `experiments/pipeline/`, reports, build tests | E1-E4 are expressible as sweeps of `classification.yml`, and a smoke run produces a report |
| 1. KD | logit, feature and multi-teacher KD; CNN and ViT students | every P1 technique is implemented and smoke-tested, with sweeps ready to submit |
| 2. Compression | PTQ, QAT, pruning, and each combined with KD | one recipe runs KD, then compression, then benchmarks both models |
| 3. Segmentation | ImageNet-S data, dense teachers and students, pixel-level KD, mIoU | phases 1 and 2 work from `segmentation.yml` |
| 4. Pathology | TCGA data, foundation-model teachers, tile selection | **ask the user before starting:** datasets and tasks are undecided |

Every comparison needs these baselines: the student trained on labels alone with the same
budget, the teacher itself, and plain KD.

# Roles

| Role | Model, effort | Job | Writes |
|---|---|---|---|
| `orchestrator` | Opus, medium | main session: triage, delegate, merge, ask the user | `work/`, merges |
| `researcher` | Opus, medium | one topic each; shortlists and synthesises | `research/RESEARCH_<topic>.md` |
| `paper-reader` | Sonnet, low | one paper each, for a researcher | `research/notes/<paper>.md` |
| `experiment-developer` | Opus, medium | the generic experiment | `experiments/`, `tests/experiments/` |
| `framework-developer` | Opus, medium | approved framework changes only | `lwfm/`, `tests/unit/`, docs |
| `smoke-tester` | Opus, medium | finds broken combinations, diagnoses runs | smoke configs, build tests |
| `senior-reviewer` | Opus, high | reviews every change; critiques `lwfm` and run outputs | nothing: it reports back |

**Caps:** 3 developers (at most 1 on the framework), 4 researchers and 2 reviewers at once.
Review and the user's time are the bottleneck, so finish work before starting more.

**Research topics:** `kd-logit`, `kd-feature`, `kd-multi-teacher`, `quantisation`, `pruning`,
`evaluation` (cost metrics, protocols, training recipes), then `segmentation`, then
`pathology` and `tile-selection`. Start with the first three and `evaluation`.

# Queues

| File | Holds | Written by |
|---|---|---|
| `work/TASKS.md` | every task and its status; jobs for the user | orchestrator |
| `work/FRAMEWORK.md` | framework proposals and their approval | orchestrator, from hand-backs |
| `work/REVIEW.md` | review follow-ups that did not block a merge | orchestrator, from hand-backs |
| `work/SMOKE.md` | combination coverage and open failures | orchestrator, from hand-backs |
| `research/RESEARCH_<topic>.md` | techniques to try, as a TODO list | its researcher |

Agents in worktrees see an old copy of these files. Read them from the main checkout, and
never edit them from a worktree.

**Task statuses:** `todo`, `doing`, `review`, `smoke`, `done`, `blocked (<why>)`.

**Framework proposal**

```markdown
## F-<n> <title>
Status: proposed | approved | rejected | done
Problem: what experiments cannot do, or must work around, with file:line.
Change: the smallest interface change, with the YAML or code a user would write.
Saves: the experiment code it removes.
Risk: what could break.
```

**Hand-back**, from every agent, at most 15 lines:

```
<task ID>: done | blocked | failed
Result: what now exists, in one or two sentences
Where: branch or file paths
Checks: each command run and its outcome; what was not checked
Follow-ups: new tasks, one line each
Framework proposals: in the format above, if any
Needs user: decisions or commands, if any
```

# Gates

**Only the user can approve these.** Subagents cannot ask questions, so they hand the
request back and the orchestrator asks.

- Any change to `lwfm/`, each proposal separately, before work starts.
- A new dependency.
- Starting phase 4.
- Anything outside this machine: cluster jobs, pushing, pull requests.

**Compute.** Agents run `pytest`, `ruff` and `pyright` freely, and nothing of their own that
is likely to take over about 30 seconds. For anything longer, prepare the config and record
the exact command under "Jobs for the user" in `work/TASKS.md`, with what to look for in the
output.

**Merging.** Agents merge only into the integration branch. The specification requires a team
member to review and test all AI-generated code, so work reaches `main` through a pull
request that a human reviews. Keep each task small enough for that to be realistic.

# Definition of done

A task is done when:

1. it does what its task line says, and nothing else;
2. `ruff`, `pyright` and `pytest` show no new failures;
3. new maths has a test against a known value;
4. a new technique has a YAML entry, a smoke config and a ticked line in its research file;
5. `senior-reviewer` returned `approve`.

**Scientific rules**

- Compare methods under the same student, data, schedule and budget.
- Select on `val`. Use `test` once, for a final configuration, never in a sweep.
- One seed ranks settings. Claims need at least 3, reported as mean and standard deviation.
- Report negative results. Never present a smoke run, an estimate or a number from a paper as
  our own result.

**Code rules that are easy to miss**

- Standard PyTorch only: no training frameworks, and no wrappers around user models.
- Type hints must be concrete: no `Any`, `object` or bare `dict`. If no real type exists,
  leave the hint off so that `ruff` reports it, and add no new `noqa`.
- Test emptiness with `len(xs) == 0`, not `if not xs`.
- Write maths in Python comments in ASCII.
- Tests call public methods and check behaviour. Config tests use inline YAML.
- Edit notebooks and `docs/tutorial/*.html` in place; never regenerate them.

# First cycle

1. Check the setup: the branch is not `main`, `experiments/utils/` exists, and no
   tracked file has uncommitted changes. If not, stop and tell the user.
2. Read `work/TASKS.md` and `work/FRAMEWORK.md`, which are already seeded.
3. Ask the user to decide the open framework proposals.
4. Without waiting for the answers, start the first four researchers and every unblocked
   task.
