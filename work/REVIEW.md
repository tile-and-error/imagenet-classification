# Review follow-ups

Findings from `senior-reviewer` that did not block a merge. Written by the orchestrator, which
moves each one into `TASKS.md` or strikes it with a reason.

| ID | From task | Where | Finding | Outcome |
|---|---|---|---|---|
| R-01 | T-06 | `report/trials.py` | `name` is in the grouping key and T-05 names runs `classification_<sweep>`, so a confirmation run will not group with its sweep | decide in T-14 |
| R-02 | T-06 | `trials.py:66`, `outputs.py:76` | with two fit stages, steps restart and curves mix | T-26 |
| R-03 | T-05 | `smoke/classification.yml` | full copy to change four values; do not add more full copies | T-08 |
| R-04 | T-05 | `experiments/kd/` | decide when it is deleted; the equivalence test goes with it | open |
| R-05 | T-13 | `FitStage.restore` | may leave the graph off the trainer's device when resuming after the fit; not reproduced | T-15 |
