# Smoke coverage

Levels: `build` (pytest, random tensors), `local` (a few steps), `cluster` (one short epoch).

| Task | Teacher(s) | Student | Loss | Compression | Config | Level passed |
|---|---|---|---|---|---|---|
| classification | resnet50 | resnet18 | CE + KD | none | `experiments/kd/smoke.yml` | cluster, 2026-12-22 |
| classification | resnet50, resnet34, vit_b16, vit_b16_swag, dinov2_b14 (stand-in) | resnet18, vit_ti | each of KD, MSE | none | `tests/experiments/test_build_combinations.py` | build, 2026-12-22 |
| classification | resnet50 for resnet18, vit_b16 for vit_ti | resnet18, vit_ti | each of class-weighted KD, DKD, DIST, cos | none | same file | build, 2026-12-22 |
| classification | none | resnet18, vit_ti | each of CE, probe_ce | none | same file | build, 2026-12-22 |

# Open failures

| ID | Config | Error | Likely cause | Task |
|---|---|---|---|---|
| S-01 | `vit_ti` with `dist.weight` 1 | first gradient norm 4.4e7, then NaN by step 4 with SGD | `pearson` divides by about 1e-8 while the zero-initialised ViT head predicts uniformly | closed 2026-12-22: fixed by F-21, guarded by the T-08 build test |
