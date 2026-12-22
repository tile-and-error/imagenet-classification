# Multi-teacher KD

K teachers, batch B, C classes, teacher k's embed width D_k. "fwd" = teacher forward passes per training image.

## Techniques
- [ ] **KDM-01 Ensemble node, mean of probabilities** (P1) - fuse teacher logits in one graph node; every logit loss reads it. + no new loss, teacher subsets from one parameter. - K fwd; small gains reported.
- [ ] **KDM-02 One projector and cosine loss per teacher** (P1) - existing `projector` + `EmbedCos`, repeated per teacher. + handles any D_k. - K fwd, K projectors.
- [ ] **KDM-03 Standardised targets, cosine + smooth-L1** (P1) - UNIC's loss on (h - mean) / std. + the largest step in UNIC's ablation. - K fwd, plus one statistics pass per teacher.
- [ ] **KDM-04 Confidence weighting** (P2) - CA-MKD's per-image weights, as a mode of KDM-01. + almost free to add. - needs labels; logit-only gain unproven.
- [ ] **KDM-05 Separate logit loss per teacher** (P2) - own T, weight or loss type each. + needed for DKD/DIST per teacher. - for KL at one T, identical to KDM-01.
- [ ] **KDM-06 Teacher dropping** (P2) - drop the easier teachers' losses at random per image. + favours classification. - still K fwd; hurts dense tasks.
- [ ] **KDM-07 Batch partitioning** (P2) - each image goes to one teacher. + 1 fwd, the only real saving here. - lower quality in RADIOv2.5.
- [ ] **KDM-08 Pathryoshka: nested embeddings x teachers** (P3 until phase 4) - KDM-02 on each prefix of the embed. + truncatable embedding. - K fwd per view (6 with 3 teachers, 2 views).
- [ ] **KDM-09 Multi-teacher InfoNCE** (P3) - MuCoDi: contrastive loss against cached embeddings. + 0 fwd in training after one pass. - no ablation or KD baseline ([note](notes/2607.05533.md)).
- [~] **KDM-10 Concatenate features** - rejected: with a linear projector and MSE it is KDM-02 with weights D_k / sum D (see KDM-02).
- [~] **KDM-11 Average or gate features (CoMAD)** - rejected: needs a shared space; plain averaging scored 74.5, single teachers 74.5-74.6 ([note](notes/2508.04816.md)).
- [~] **KDM-12 RL weights (MTKD-RL)** - rejected: its agent is not isolated from the heuristics it is mixed with, and code and paper disagree.
- [~] **KDM-13 Learned or balanced weights (uncertainty, AdaLoss, AMTML, AEKD)** - rejected: no consistent gain over equal weights (see Evaluation).
- [~] **KDM-14 MEAL V2 discriminator** - rejected: "slight improvement", no number ([note](notes/2009.08453.md)).

## Recommendation
1. T-11: build KDM-01 with KDM-04 as a mode, then KDM-02. Neither needs an `lwfm` change. KDM-03 is the next task.
2. Sweep `ensemble.weights` over [1,0], [0,1], [1,1]: **the best single teacher is the baseline to beat**, not the average teacher.
3. Expect little on ImageNet top-1. In UNIC two teachers lost to the best one there at equal epochs, but won on transfer and segmentation. The case is stronger for phases 3-4.
4. KDM-07 if teacher cost limits the sweeps; KDM-06 only after KDM-03 works.

## Evaluation and training details

**Do several teachers beat one?**

| Setting | One teacher | Several | Source |
|---|---|---|---|
| CIFAR-100, 3 same-architecture teachers, logits, 240 epochs, 3 pairs | 75.77 / 69.96 / 72.90 | 76.30 / 70.21 / 73.26 | CA-MKD Tables 1, 2 |
| Tiny-ImageNet, VGG8, 3 ResNet32x4, logits | 47.42 | 47.82 | CA-MKD Tables 5, 6 |
| ImageNet, ViT-B, DeiT-III alone or with DINO, features, 100 epochs | **83.1** | 82.2 (82.7 with projector ladder) | UNIC Table A |
| Same, dBOT-ft alone or with iBOT | **83.4** | 82.7 (83.2 with ladder) | UNIC Table A |
| Same two pairs, mean top-1 over 15 transfer sets | 71.6 / 72.3 | **74.1 / 74.4** | UNIC Table A |
| Same two pairs, ADE20K mIoU | 35.4 / 35.9 | **36.9 / 39.1** | UNIC Table A |

- UNIC scores are linear probes on frozen features. Its best two-teacher results (83.1, 83.8) use teacher dropping *and* 200 epochs, so they are not matched to the 100-epoch single-teacher rows.
- MTKD-RL and MEAL V2 report no single-teacher student on ImageNet, so neither shows that several teachers help. Pathryoshka says its single-teacher variant was worse in median balanced accuracy (its Table S6); we could not retrieve the numbers.

**Aggregation methods against each other.** ImageNet top-1, as reported by MTKD-RL (100 epochs for ResNet-18; ViT length not stated; no error bars):

| Student | None | AVER (KD) | AVER (KD+FitNet) | AEKD | AMTML | CA-MKD | MMKD | MTKD-RL |
|---|---|---|---|---|---|---|---|---|
| ResNet-18, 4 CNN teachers (76.1-78.5) | 70.35 | 71.52 | 71.56 | 71.67 | 71.89 | 72.38 | 72.33 | 72.82 |
| DeiT-Ti, 3 ViT teachers (79.8-83.4) | 72.23 | 73.87 | 73.98 | 73.72 | 73.68 | 74.12 | 74.35 | 75.14 |

- Averaging gives +1.2 and +1.6 over no KD. Cleverer weights add at most 1.3 more, and the best three also match features.
- Balancing feature losses: AM-RADIO Table 4 (ViT-B/14, kNN / mIoU) has equal weights 79.50 / 44.71, uncertainty 79.37 / 44.57, AdaLoss 79.77 / 44.36. In UNIC's Table K AdaLoss is below equal weights (81.9 against 82.2).

**Protocol to adopt**
- Give every row the same total KD weight: weights sum to 1 over teachers. A plain sum grows with K, so it also changes the balance with CE and the effective learning rate.
- Report the ensemble's own score as a metric beside each teacher's. If it does not beat the best teacher on `val`, averaging has little to offer (our inference).
- Report teacher cost. torchvision lists 4.09 GMACs for ResNet-50 and 17.56 for ViT-B/16 at 224 px, so the pair costs 21.65 per image, against 1.81 for a ResNet-18 forward.
- Online teachers cannot be cached while they see the student's augmented view. MuCoDi caches the clean tile instead; this changes the method, so compare it as such.
- Default pair: `resnet50` + `dinov2_b14` (our choice, untested): one CNN and one ViT, supervised and self-supervised, D = 2048 and 768. It exercises differing widths and scales.

## In depth

### KDM-01 Ensemble node
Sources: [MEAL V2](https://arxiv.org/abs/2009.08453) averages softmax outputs at T = 1; AVER is the baseline in [CA-MKD](https://arxiv.org/abs/2201.00007). MEAL V2 reports ResNet-18 69.76 -> 73.19 with two teachers (81.38, 80.86; ensemble 82.67), 180 epochs from a *pretrained* student with weight decay 0. That is not comparable with 100-epoch scratch runs, and it has no one-teacher control.

**Module** `TeacherEnsemble(nn.Module)`, no trainable parameters:

    forward(labels: Tensor[B], *logits: K x Tensor[B, C]) -> Tensor[B, C]
    a_k       = weights[k] / sum(weights)
    mean_prob:  out = T * logsumexp_k( log a_k + log_softmax(z_k / T) )
    mean_logit: out = sum_k a_k z_k
    confidence: see KDM-04

For `mean_prob`, softmax(out / T) = sum_k a_k softmax(z_k / T) exactly, so `KD(T)` on `out` is KL to the mean probability.

| Param | Default | Values |
|---|---|---|
| `mode` | `mean_prob` | `mean_prob`, `mean_logit`, `confidence` |
| `weights` | `[1.0, 1.0]` | one per teacher, >= 0, not all 0 |
| `T` | `4.0` | **must equal `kd.T`** |

**YAML**

```yaml
models:
  teacher:
    inputs: [inputs.image]
    outputs: [logits, embed]
    frozen: true
    params: {name: resnet50, variant: logits}
  teacher_2:
    inputs: [inputs.image]
    outputs: [logits, embed]
    frozen: true
    params: {name: dinov2_b14, variant: logits}
  ensemble:
    inputs: [targets.class, teacher.logits, teacher_2.logits]
    outputs: [logits]
    frozen: true
    params: {mode: mean_prob, weights: [1.0, 1.0], T: 4.0}
losses:
  kd:
    inputs: [student.logits, ensemble.logits, targets.class]
    params: {weight: 0.9, T: 4.0, class_weighted: false}
metrics:
  ensemble_bal_acc: {inputs: [ensemble.logits, targets.class]}
```

**What it needs.** The builder wants one factory per entry name, so register `teacher_2`, `ensemble` and `ensemble_bal_acc` in `experiments/utils/runner.py`. Better, let `_used` strip a trailing `_<n>`, so `teacher_3` needs no code. No `lwfm` change.

**Tests with known values** (T = 1, softmaxes (0.8, 0.2) and (0.4, 0.6), equal weights, label 0): `mean_prob` (0.6, 0.4); `mean_logit` (0.620, 0.380); `confidence` (0.667, 0.333). Also: weights [1, 0] reproduce teacher 1's softmax, and the gradient equals that of the weighted sum of separate KD losses.

**Why a node, not a multi-teacher loss.** For weights summing to 1, with q the student's distribution and H the entropy,

    sum_k a_k KL(p_k || q) = KL(sum_k a_k p_k || q) + H(sum_k a_k p_k) - sum_k a_k H(p_k)

The last two terms do not depend on the student (our derivation). So averaging probabilities and summing separate KL losses at the same T have the same gradient, also with per-image weights. **Do not sweep them against each other**: only the logged loss differs. The identity fails for `mean_logit`, DKD, DIST and unequal T.

**Pitfalls**
- `mean_logit` is a normalised geometric mean, so the teacher with the larger logit scale dominates. Prefer `mean_prob`. If one teacher is much sharper, use a temperature per teacher (KDM-05).
- If T differs from the loss's T, the target is no longer the exact mean. Set both in every row. DKD and DIST default to T = 1.
- Compute in float32 (`logits.float()`) under `bf16`.
- `weights: [1, 0]` still runs both teachers, and F-03 would not help because the node reads both. For a cheap single-teacher run, use a YAML without `teacher_2`.
- Every teacher must output the student's C classes in the same order. `ToStudentClasses` ensures this, with a separate "other" shift per teacher.

### KDM-02 One projector and cosine loss per teacher
Sources: separate heads per teacher in [AM-RADIO](https://arxiv.org/abs/2312.06709), [UNIC](https://arxiv.org/abs/2408.05088), [Pathryoshka](https://arxiv.org/abs/2511.23204) and MuCoDi. None compares them with a shared head or concatenation, so this is convention, not an ablated result.

    L = beta * sum_k a_k * mean_i [ 1 - cos(g_k(h_s,i), h_k,i) ]     g_k: R^{D_s} -> R^{D_k}

- **Inputs:** `projector.embed` [B, D_1] with `teacher.embed`; `projector_2.embed` [B, D_2] with `teacher_2.embed`.
- **Defaults:** beta = 1, a_k = 1/K, so `cos.weight: 0.5` and `cos_2.weight: 0.5` for two teachers. beta follows E3 and is untuned.
- **YAML:** copy E3's `projector` and `cos` as `projector_2` (inputs `[student.embed]`, `out_dim: 768`) and `cos_2`. No new maths. Rows that change a teacher must change its projector's `out_dim` too.
- **Scales:** cosine ignores each embedding's norm, so no teacher dominates through magnitude. UNIC measured mean CLS norms of 66.6 for DINO and 23.3 for DeiT-III, so an unnormalised MSE would be unbalanced.
- **Projector:** keep `Linear + LayerNorm` until `kd-feature` recommends another. In UNIC's Table H one hidden layer beat a linear head, 82.2 against 81.1. Pathryoshka uses 3-layer MLPs of hidden width D_k; AM-RADIO uses 2-layer MLPs.
- **Why not concatenate.** For a linear projector without a final LayerNorm and element-mean MSE, the concatenated loss is sum_k (D_k / sum_j D_j) MSE_k (our derivation). That silently weights ResNet-50 to ViT-B 73:27. With cosine, the teacher with the larger norm dominates.

### KDM-03 Standardised targets, cosine + smooth-L1
Source: [UNIC](https://arxiv.org/abs/2408.05088), Table 1: DINO + DeiT-III -> ViT-B, ImageNet, 100 epochs. Linear-probe top-1 78.7 -> 81.4 and ADE20K 33.9 -> 36.1 from standardisation alone. The baseline already has the cosine term, so expect less where only cosine is used (our inference).

    y_k  = (h_k - mean_k) / std_k                                   per dimension, [B, D_k]
    L_k,i = 0.5 * (1 - cos(g_k(h_s,i), y_k,i)) + 0.5 * mean_d smooth_l1(g_k(h_s,i), y_k,i; beta = 1)
    L     = beta * sum_k a_k * mean_i L_k,i

- **Module:** `EmbedCosL1(mean, std)`, forward `(projector.embed [B, D_k], teacher.embed [B, D_k])` -> scalar. Entries `cosl1` and `cosl1_2`, each with `weight` and `teacher`, built like `make_mse`. Defaults: beta = 1, a_k = 1/K.
- **Statistics:** UNIC tracks an EMA, whose weight on the new batch decays from 1 to 0.001. We already have fixed train-set statistics in `teacher_outputs`, which are simpler and leave no state to resume. They come from unaugmented images, a small mismatch. Cost: one extra pass per teacher per process.
- **Pitfall:** the `teacher` parameter must change with `teacher.name` in every row, or the wrong statistics are used. Different D_k fails loudly; `vit_b16` against `dinov2_b14` (both 768) fails silently.
- **Pitfall:** a final LayerNorm limits each prediction's norm, which fights the smooth-L1 term. Try the projector without it (our inference).
- **Alternative scale fix:** RADIOv2.5 uses PHI-S, a rotation plus one scalar per teacher, then MSE. More complex, and we found no isolated task gain ([note](notes/2312.06709.md)).

### KDM-04 Confidence weighting
Source: [CA-MKD](https://arxiv.org/abs/2201.00007). Per image i, with CE at temperature 1:

    CE_ik = -log softmax(z_ik)[y_i]
    c_ik  = (1 - softmax_k(CE_ik)) / (K - 1)
    w_ik  = a_k c_ik / sum_j a_j c_ij
    out_i = T * logsumexp_k( log w_ik + log_softmax(z_ik / T) )

- a_k is our addition; equal weights give the paper's rule. For K = 2, c_ik = p_ik(y) / (p_i1(y) + p_i2(y)). For K = 1, use c = 1.
- **Evidence is mixed.** With feature matching it beats equal averaging: ResNet-18 72.38 against 71.56 (table above). Without it, on CIFAR-100 VGG13 -> MobileNetV2, it scored 68.11 and AVER 68.91 (Tables 4 and 1). The released code divides its loss by an extra K, so that comparison is confounded.
- It needs labels, so it cannot serve label-free distillation. It uses them only to choose a teacher, not as a target.
- With a large "other" class, check the weights are not just picking the teacher that favours "other": log the mean of w_k per class (our inference).

### KDM-05 Separate logit loss per teacher
Entries `kd_2`, `dkd_2`, `dist_2` on `teacher_2.logits`, with weights a_k * alpha. Use only when something differs between teachers:
- **Temperature.** Our ResNet-50 uses torchvision's newer recipe and DINOv2 a linear probe, so their confidence may differ. Fit T_k by minimising NLL on `val`, then use T_k * T. Our proposal, no source.
- **Loss.** DKD or DIST per teacher is not the same as on the ensemble; no paper read compares them.

### KDM-06 Teacher dropping
Source: [UNIC](https://arxiv.org/abs/2408.05088), Eq. 4 and code. Per image, with L_ik from KDM-03:

    m_ik = 1 if k = argmax_j L_ij, else Bernoulli(1 - p)        no gradient through m
    L    = beta * sum_ik m_ik L_ik / sum_ik m_ik

- **p:** 0.25 for two teachers, 0.5 for four. At p = 0 this is the equal-weight mean.
- **Evidence:** p from 0 to 0.5 (four teachers, no ladder) moves top-1 83.0 -> 83.5 but ADE20K 39.1 -> 38.4 (Table J). Avoid it in phase 3. In Table 1 dropping comes with doubled epochs.
- **Cost:** all K teachers still run. The largest loss is only known after every forward pass.
- **Mapping:** one loss `multi_feature` reading `[projector.embed, teacher.embed, projector_2.embed, teacher_2.embed]`, with params `teachers`, `drop_p`. Separate loss entries cannot see each other's per-image values. Draw from torch's generator so that resuming stays exact.

### KDM-07 Batch partitioning
Source: AM-RADIO; ablated in [RADIOv2.5](https://arxiv.org/abs/2412.07679), Table 5, with four teachers. Stage 1, from 1 partition to 4: zero-shot 79.37 -> 77.93, kNN 83.29 -> 82.61, ADE20K 51.14 -> 51.09. The teachers there differ in kind (CLIP, DINOv2, SAM); the loss for two ImageNet classifiers is unknown.

- **Mapping, logits only:** a frozen node `teacher_pool` (params `names`, `variant`) holding K teachers. It splits the shuffled batch into K parts, runs one teacher on each and returns logits [B, C]. `kd` reads it directly.
- **Cost:** 1 fwd per image. ResNet-50 + ViT-B/16 falls from 21.65 to 10.8 GMACs.
- In expectation over the split, its KL gradient equals KDM-01's with equal weights, but with more noise (our derivation, from the identity above, for fixed student weights and no BatchNorm effects).
- Features need masks, because D_k differs. Confidence weighting is impossible.

### KDM-08 Pathryoshka
Source: [2511.23204](https://arxiv.org/abs/2511.23204), the specification's multi-teacher reference ([note](notes/2511.23204.md); read through an extraction tool, supplement not reached).

    L_cls   = sum_k sum_m (1 - cos(g_k,m(h_s[1:m]), h_k))
    L_patch = sum_k sum_i sum_m MSE(g'_k,m(p_s,i[1:m]), (p_k,i - mean_k) / std_k)      m in {768, 384, 192, 96, 48}

- **Setting:** Virchow2, UNI2-h and H-optimus-1 -> ViT-B/14 (87M) and ViT-S/14 (22M); 243M tiles; AdamW 1e-4 -> 1e-5; 300k iterations; batch 1024. Equal teacher weights, no dropping. The CLS-to-patch weight is not stated.
- **Result:** median accuracy over ten benchmarks 85.55 (B) and 80.45 (S). The teachers score 84.08, 84.26 and 78.26; single-teacher H0-mini 78.54.
- **Read with care:** the claimed 7.0 margin over H0-mini is a difference of medians. The median of the ten paired differences is about 3.3 (our arithmetic), and data and method differ too.
- **Cost:** every teacher sees both views of a tile: 6 fwd per tile (our count), through about 2.45B teacher parameters. With 5 sizes, 30 MLP heads.
- **For us:** the multi-teacher part is KDM-02 for CLS and KDM-03 without cosine for patches. Add nesting only if a truncatable embedding is wanted; it does not cut the backbone's cost. Patch losses wait for phase 3, where patch grids must match.
