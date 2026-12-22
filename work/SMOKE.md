# Smoke coverage

Levels: `build` (pytest, random tensors), `local` (a few steps), `cluster` (one short epoch).

| Task | Teacher(s) | Student | Loss | Compression | Config | Level passed |
|---|---|---|---|---|---|---|
| classification | resnet50 | resnet18 | CE + KD | none | `experiments/kd/smoke.yml` | cluster, 2026-12-22 |

# Open failures

| ID | Config | Error | Likely cause | Task |
|---|---|---|---|---|
