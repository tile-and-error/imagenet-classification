# Tasks

Epic: **Knowledge distillation pipeline**. "Done" means on `kd-pipeline`; PR #19 is not merged yet.

## Overview

| #   | Type  | Status      | Title                                                                   |
| --- | ----- | ----------- | ----------------------------------------------------------------------- |
| 4   | Story | In Progress | Measure what each student costs to run                                  |
| 5   | Story | In Progress | See which data a run used                                               |
| 12  | Task  | In Progress | Run E2: compare KD, DKD and DIST                                        |
| 13  | Task  | In Progress | Tune baselines for each student                                         |
| 28  | Task  | In Progress | Speed up the Claude test hook                                           |
| 25  | Bug   | In Progress | A second evaluation overwrites the first in the summary                 |
| 6   | Story | To Do       | Show which setting won in the report                                    |
| 7   | Story | To Do       | See which images models get wrong                                       |
| 14  | Task  | To Do       | Run E3 and E4                                                           |
| 15  | Task  | To Do       | Tune each loss equally for both teachers                                |
| 16  | Task  | To Do       | Add more logit KD methods                                               |
| 17  | Task  | To Do       | Train one student from several teachers                                 |
| 18  | Task  | To Do       | Improve feature KD                                                      |
| 19  | Task  | To Do       | Simplify the training config                                            |
| 26  | Bug   | To Do       | E2 crashed with a CUDA error                                            |
| 1   | Story | Done        | Run any KD experiment from one config                                   |
| 2   | Story | Done        | Queue and resume jobs on kudu (check on a GPU before closing)           |
| 3   | Story | Done        | Compare runs in a report                                                |
| 8   | Task  | Done        | Research KD methods and evaluation                                      |
| 9   | Task  | Done        | Test every teacher, student and loss combination                        |
| 10  | Task  | Done        | Run E1: does KD help?                                                   |
| 11  | Task  | Done        | Document the pipeline                                                   |
| 20  | Bug   | Done        | Resumed runs repeat the first epoch's image order                       |
| 21  | Bug   | Done        | Resuming at evaluation crashes on a GPU (check on a GPU before closing) |
| 22  | Bug   | Done        | DIST gradients explode with ViT-Ti                                      |
| 23  | Bug   | Done        | FLOPs for ViT-B/16 are 36% too low                                      |
| 24  | Bug   | Done        | Claude hook fails after every reply                                     |

## In Progress

**4. Measure what each student costs to run**
FLOPs, latency, throughput and memory beside accuracy. Built; needs checking on a kudu GPU.

- **Test:** the smoke sweep on kudu completes all 9 trials with `benchmark/` values, `benchmark/throughput_spread` is under 0.05, and the report draws the cost plots.

**5. See which data a run used**
Save the dataset, split and batch size with each run. Built; remove the git commit tracking, then review.

- **Test:** `manifest.json` lists the dataset, split, batch size and sweep, with no git commit. Resuming with another batch size warns with the old and new values.

**12. Run E2: compare KD, DKD and DIST** ([DKD](https://arxiv.org/abs/2203.08679), [DIST](https://arxiv.org/abs/2205.10536), [WKD](https://arxiv.org/abs/2412.08139))
The first attempt crashed (26). Rerun with the new pipeline and E1's chosen settings.

- **Test:** all 10 trials finish 25 epochs, and we've written down which losses go forward to 3 seeds.

**13. Tune baselines for each student**
ViT-Ti probably needs a different optimiser from ResNet-18. Built; needs review.

- **Test:** each student has a chosen optimiser and learning rate backed by results, and the best rate isn't at the edge of the range tried.

**28. Speed up the Claude test hook**
It ran the full suite (about 85s) after every reply. Built; needs committing and merging. Uses `pytest-testmon` to run only affected tests, and 4 workers (33s) when YAML or shell files change, as testmon only tracks Python.

- **Test:** no changes runs nothing, a Python edit runs only affected tests, a YAML edit runs the full suite, and the hook gives up after one retry.

**25. A second evaluation overwrites the first in the summary** (bug)
Scores are saved by metric name only. Fix built; needs review.

- **Reproduce:** use two `evaluate` steps on one split, for `fit.best` and `fit.last`. `summary.json` keeps only the second score.
- **Test:** the same recipe keeps both scores, each labelled with its step.

## To Do

**6. Show which setting won in the report**
Put the best setting, its gain over the baseline and any failed runs at the top.

- **Test:** a report on E1 plus the crashed E2 names E1's best setting (0.617 balanced accuracy, +0.006), lists the E2 trial as failed, and sorts the table by balanced accuracy.

**7. See which images models get wrong**
Save per-image predictions, and score "other" separately.

- **Test:** there is one prediction per validation image, accuracy recalculated from them matches `top1`, and "other" has its own recall.

**14. Run E3 and E4**
E3 tests matching embeddings; E4 compares teachers.

- **Test:** every trial completes, and both questions have a written answer.

**15. Tune each loss equally for both teachers** ([logit standardisation](https://arxiv.org/abs/2403.01427))
KD has had far more tuning than DKD or DIST, and only with ResNet-50.

- **Test:** KD, DKD and DIST each get a similar number of settings with ResNet-50 and with ViT-B/16.

**16. Add more logit KD methods** ([logit standardisation](https://arxiv.org/abs/2403.01427), [Subclass Distillation](https://arxiv.org/abs/2002.03936), [DeiT](https://arxiv.org/abs/2012.12877))
Match how often "other" is predicted, distil the fine classes, standardise logits, try hard labels.

- **Test:** each switches on from YAML, matches a hand-calculated example and completes a smoke run.

**17. Train one student from several teachers** ([CA-MKD](https://arxiv.org/abs/2201.00007), [MEAL V2](https://arxiv.org/abs/2009.08453), [AM-RADIO](https://arxiv.org/abs/2312.06709), [UNIC](https://arxiv.org/abs/2408.05088), [Pathryoshka](https://arxiv.org/abs/2511.23204))
Average the teachers' predictions first, then try one projector per teacher.

- **Test:** two teachers set from YAML alone complete a smoke run, and the target is the average of their probabilities.

**18. Improve feature KD** ([projector study](https://arxiv.org/abs/2310.17183), [VkD](https://arxiv.org/abs/2403.06213), [RSD](https://arxiv.org/abs/2507.21844))
Our cosine weight is about 25x below the published one. Sweep it, test projectors, then add RSD.

- **Test:** the report compares weights 1, 5 and 25 with the baseline. RSD matches a hand-calculated example and completes a smoke run.

**19. Simplify the training config**
Work out the scheduler length, set callbacks from YAML, skip unused teachers.

- **Test:** without `total_steps`, the schedule still ends on the last step. A callback in the YAML runs, and an unused teacher isn't loaded.

**26. E2 crashed with a CUDA error** (bug)
The first trial stopped at the start of epoch 4 with `unspecified launch failure`. Cause unknown, probably a one-off GPU fault.

- **Reproduce:** not yet possible. Rerun the trial; the log is `kd-e2_183794.err`.
- **Test:** all E2 trials finish. If it crashes again, rerun with `CUDA_LAUNCH_BLOCKING=1`.

**27. `prepare_data` is never called** (bug)
Every data module must define it, but nothing runs it. Ask Ben if there was a plan for it, then remove it.

- **Reproduce:** make `ImageData.prepare_data` raise an error. Training still runs.
- **Test:** a data module without it trains, and the full suite passes.

## Done

**1. Run any KD experiment from one config** ([KD](https://arxiv.org/abs/1503.02531))

- **Test:** switch to `vit_ti` and DIST in the YAML. It runs with no Python changes.

**2. Queue and resume jobs on kudu**

- **Test:** cancel a job after two epochs and resume it. It continues from the last saved epoch and completes.

**3. Compare runs in a report**

- **Test:** the E1 report shows 13 configurations, and its scores match each `summary.json`.

**8. Research KD methods and evaluation**

- **Test:** the four topics have ranked recommendations with sources.

**9. Test every teacher, student and loss combination**

- **Test:** with the network off, each supported pairing and loss gives a finite loss and trains the student.

**10. Run E1: does KD help?** ([KD](https://arxiv.org/abs/1503.02531))
One seed: balanced accuracy 0.617 against 0.611 without a teacher, too close to call. Macro F1 rose from 0.421 to 0.576 with the chosen setting (CE 0.5, KD 0.5, T = 2).

- **Test:** all 13 trials finished 25 epochs, and `sweeps.py` has the chosen setting.

**11. Document the pipeline**

- **Test:** someone new gets from the smoke sweep to a report using only the README.

**20. Resumed runs repeat the first epoch's image order** (bug)
Checkpoints didn't save the loader's shuffle position.

- **Reproduce:** put back `experiments/utils/data/images.py` from before `f08526a` and run `test_image_data_resume.py`.
- **Test:** a resumed run sees the same images, order and crops as an uninterrupted one.

**21. Resuming at evaluation crashes on a GPU** (bug)
The model stayed on the CPU while the images went to the GPU.

- **Reproduce:** before `7ba907d`, stop a GPU run during evaluation and resume it.
- **Test:** evaluation finishes with the same scores as an uninterrupted run.

**22. DIST gradients explode with ViT-Ti** (bug, [DIST](https://arxiv.org/abs/2205.10536))
A new ViT-Ti predicts every class equally, so DIST divided by almost zero.

- **Reproduce:** before `8601ca5`, use all-zero student logits. The gradient norm is 1,779,446, against 6.3 now.
- **Test:** the norm stays under 300 times that of random logits, for 11 and 1,000 classes.

**23. FLOPs for ViT-B/16 are 36% too low** (bug)
PyTorch's counter ignored its fast attention routine.

- **Reproduce:** before `b0b5b87`, `inference_cost` gives 22.5 GFLOPs at 224 px, not 35.1.
- **Test:** 35.13 GFLOPs for ViT-B/16 and 0.734 for ViT-Ti at 64 px.

**24. Claude hook fails after every reply** (bug)
It ran the global `pytest`, which lacks the coverage plugin.

- **Reproduce:** before `d8fad71`, run a global `pytest -q` without `pytest-cov` installed.
- **Test:** the hook runs the full suite, and fails if a test is broken.
