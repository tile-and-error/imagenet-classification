# Logit-based knowledge distillation

## Techniques
- [ ] **KDL-01 KD, tuned** (P1) - Hinton KL, the baseline to beat. Implemented as `KD`; T and weights still to sweep. + strongest under long recipes. - T is tied to each teacher's logit scale.
- [ ] **KDL-02 Match the "other" prior** (P1) - expose `ToStudentClasses.shift`, so teacher and weighted CE agree on how likely "other" is. + removes a conflict in our own set-up. - our derivation, untested.
- [ ] **KDL-03 Fine-label KD head** (P1) - distil all 50 (or 1000) teacher classes through a training-only head. + restores what merging into "other" discards. - nearest evidence is on 2-class tasks.
- [ ] **KDL-04 Logit standardisation** (P1) - z-score both logit vectors before KD or DKD. + one T for every teacher. - the paper's T = 2 is wrong for 11 classes.
- [x] **KDL-05 DIST, paper weights** (P1) - correlations instead of KL. Implemented as `DIST`; E2 uses the paper's weight (2.0) at T = 1, and `T` is in the YAML. No results yet; T = 4 and weights 1 and 3 are not swept. + best for ResNet-18 with a strongly trained CNN. - below KD for Swin and Mixer teachers.
- [x] **KDL-06 DKD, corrected settings** (P2) - separate target and non-target KL. Implemented as `DKD`; E2 sweeps beta 0.5/1/2 at T = 1, alpha 1; `class_weighted` is in the YAML. No results yet; T = 4 is not swept, and the ramp waits for F-05 (T-29). + strong on small data. - sensitive to beta.
- [ ] **KDL-07 Hard-label distillation** (P2) - CE on the teacher's argmax, for `vit_ti`. + 2.1 points for DeiT-Ti. - weak if the teacher agrees with nearly every label.
- [ ] **KDL-08 WKD-L** (P2) - optimal transport between class distributions. + best logit result with a ViT teacher on ResNet-18 (CIFAR-100). - Sinkhorn and a class-cost matrix; needs many classes, so after KDL-03 or on ImageNet-1k.
- [ ] **KDL-09 RLD** (P3) - DKD that masks classes the teacher ranks above the label. + safe with wrong teachers. - only 0.21 over DKD (R34 to R18).
- [~] **KDL-10 LTKD** - rejected: corrects a long-tail-trained teacher; ours saw balanced ImageNet, and KDL-02 handles the prior.
- [~] **KDL-11 HCD** - rejected here: needs intermediate features and a trained fusion module, so it belongs to `kd-feature`.
- [~] **KDL-12 NKD, CTKD, MLKD** - rejected for now: within about 0.5 of DKD on R34 to R18; KDL-04 and KDL-08 cover the ideas.

## Recommendation
1. Fix the comparison first: KDL-02, then KDL-01 (T and weight), with class-weighted KD on and off.
2. Compare KD, KD + KDL-04, DIST (weight 2) and DKD (beta 0.5, 1, 2) on `resnet50` **and** one ViT teacher: the ranking changes with the teacher's architecture.
3. Add KDL-03 to the winner. It is also the route for teachers whose classes are not ours.
4. Repeat the best two on `vit_ti` (AdamW), with KDL-07. Confirm on at least 100 epochs and 3 seeds.

## Evaluation and training details

**Which loss wins depends on the setting.** Top-1 (%), student alone / KD / DKD / DIST:

| Data, epochs | Teacher to student | Alone | KD | DKD | DIST | Source |
|---|---|---|---|---|---|---|
| ImageNet, 100 | R34 to R18 | 69.75 | 71.03 | 71.70 | 72.07 | WKD tables 4, 10 |
| ImageNet, 100 | Swin-T to R18 | 69.75 | 71.14 | 71.10 | 70.91 | OFA-KD table 1 |
| ImageNet, 100 | DeiT-T to R18 | 69.75 | 70.22 | 69.39 | 70.64 | OFA-KD table 1 |
| ImageNet, 100 | Mixer-B/16 to R18 | 69.75 | 70.89 | 69.89 | 70.66 | OFA-KD table 1 |
| ImageNet, 450, strong | R50 (80.1) to R18 | 73.4 | 72.6 | - | 74.5 | DIST table 4 |
| ImageNet, 300, strong | R34 to R18 | - | 73.46 | 73.07 | 73.52 | VanillaKD table 1 |
| CIFAR-100, 2400 | R56 to R20 | - | 72.34 | 73.10 | 74.51 | VanillaKD table 1 |
| CIFAR-100 | ViT-S to R18 | 74.01 | 77.26 | 78.10 | 76.49 | WKD table 6 |
| CIFAR-100 | ConvNeXt-T to DeiT-T | 68.00 | 72.99 | 74.60 | 73.55 | WKD table 6 |

- Compare within a row only. DIST's 72.07 comes from its own set-up (student alone 69.76); KD for that pair is 70.66 to 71.49 across papers.
- No source tests our students with `vit_b16`, `vit_b16_swag` or `dinov2_b14`. Swin-T and ViT-S are the nearest.
- *Inference:* 17,500 training images puts us nearer CIFAR-100 than ImageNet, so the loss may matter more here than VanillaKD's ImageNet results suggest.
- **T is a property of the teacher.** Torchvision's `resnet50` V2 used label smoothing 0.1 ([recipe](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/)) and `vit_b16` 0.11 ([README](https://github.com/pytorch/vision/tree/main/references/classification)). With a label-smoothed teacher, KD at T = 4 fell from 71.21 to 70.71, while T = 1 gave 71.37 (DIST table 10). E4 compares teachers at one fixed T, so it partly ranks logit scales: tune T per teacher or use KDL-04.
- **Schedule.** Consistent views (which we have) and long training matter more than the loss: ResNet-50 went from 78.05 at 90 epochs to 81.15 at 1200 (Beyer table 3). Mixup helped only from 300 epochs. Our 25-epoch sweep is 1,700 steps, so treat its ranking as provisional.
- **Hard labels.** Dropping CE cost KD 3.1 points in DIST's 100-epoch set-up (71.21 to 68.12), but almost nothing in VanillaKD's strong recipe (80.89 to 80.87). Include one `ce.weight: 0.0` row.
- **`vit_ti` needs AdamW.** SGD pre-training cost DeiT-B 7.3 points (DeiT table 8). The E files' `sgd`, lr 0.1 should not be reused for it.
- Report recall of "other" and of the named classes separately: balanced accuracy hides which one a loss trades away.
- *Inference:* Tiny-ImageNet images probably come from ImageNet's training set, which every teacher here saw. Teacher scores on our `val` would then be optimistic and its targets overconfident.

## In depth

### Our label space: 10 named classes and 40 merged into "other"
Our own derivation, from `experiments/utils`; no paper covers this case.

- **Counts.** Each class gives 350 training images, so "other" has 14,000 of 17,500 (80%). `class_weights()` gives 4.55 per named class and 0.114 for "other", a ratio of 40.
- **What unweighted KD does.** 80% of the KL terms come from "other" images. `class_weighted: true` gives each class an equal share.
- **What it does not do.** Weighting by true class rescales each image's KL, but the minimum is still z_s = z_t (up to a constant). It changes where the student fits best, not what it is told.
- **What sets the prior.** Weighted CE is minimised by logits `log p(y|x) + log w_y`, which moves "other" down by log 40 = 3.69 relative to the named classes. The merged teacher is `logsumexp(z[other]) - shift`. With shift = 0 its prior is 40:1, matching our data; with shift = log 40 it is balanced, matching weighted CE.
- **Hence a conflict.** For any other shift, CE and KD pull the "other" logit to different places. `best_other_shift` picks the shift by val macro-F1, while E1 to E4 optimise balanced accuracy, for which log n is the matching value.
- **Fitted heads** (`variant: linear` or `mlp`) take their prior from the loss that fitted them, so check it was the same weighted CE.
- **Few classes leave little to distil.** DKD and DIST were tuned on 100 to 1000 classes. DIST's authors say it is less effective with two, as the inter-class term then carries little.

### KDL-01 KD
[Hinton 2015](https://arxiv.org/abs/1503.02531); [VanillaKD](https://arxiv.org/abs/2305.15781) (note `2305.15781.md`); [Beyer](https://arxiv.org/abs/2106.05237) (note `2106.05237.md`).

    L = w_ce CE(z_s, y) + w_kd T^2 KL(softmax(z_t / T) || softmax(z_s / T))

- **Our code matches:** KL direction, T^2, and a batch mean. The `weight` option is our extension.
- **Values used:** CIFAR-100 T = 4, weights 0.1 / 0.9 (mdistiller defaults). ImageNet R34 to R18 T = 1, 0.5 / 0.5 (mdistiller). VanillaKD T = 1, equal weights.
- **Sweep:** T in {1, 2, 4}; (ce, kd) in {(0.5, 0.5), (0.1, 0.9), (0, 1)}; `class_weighted` in {false, true}. E1 has all but (0, 1).

### KDL-02 Match the "other" prior
- **YAML:** an optional teacher param, `other_shift: auto | <float>`, in `make_teacher`. No `lwfm` change.
- **Sweep:** {0, log(40)/2 = 1.84, log 40 = 3.69}, plus today's automatic choice. Run it with `ce.weight` 0.1 and 0.5, as the conflict grows with the CE weight.
- **Check first (no training):** print the chosen shift, balanced accuracy and macro-F1 per teacher from `teacher_outputs`.
- **Pitfall:** shifts change the KD term's prior, so never compare losses across different shifts.

### KDL-03 Fine-label KD head
Motivated by [Subclass Distillation](https://arxiv.org/abs/2002.03936) (read by web extraction, no note). On CIFAR-10 grouped into 2 classes of 5, an AlexNet student got 89.1% alone, 90.1% with KD on the 2 classes and 91.4% with KD on subclasses. Its teacher learned the subclasses; ours already has them.

    L = CE(z_s, y) + w T^2 KL(softmax(u_t / T) || softmax(u_s / T))
    u_t: teacher logits for the 50 source classes; u_s = Linear(student.embed)

- **YAML:** node `kd_head` (inputs `[student.embed]`, `out_features: 50`), as E3's `projector` does; the teacher returns `fine_logits` beside `logits`; loss `kd_fine` reads `[kd_head.logits, teacher.fine_logits]`. The deployed student is unchanged.
- **No `lwfm` change.** `ToStudentClasses` must also return the unmerged logits.
- **Sweep:** w in {0.5, 1, 2}, T in {1, 2, 4}, 50 against 1000 classes; alone and with the 11-class KD.
- **Pitfall:** DKD needs fine labels here, which the batch lacks. KD, DIST and KDL-04 do not.
- **For WSIs:** a foundation model has no task logits, so logit KD needs a head fitted on its embedding first (`TaskHead`). A finer label set, if one exists, can use this head.

### KDL-04 Logit standardisation
[Sun et al., CVPR 2024](https://arxiv.org/abs/2403.01427) (note `2403.01427.md`).

    Z(x) = (x - mean(x)) / std(x)          per image, over classes
    L = w_ce CE(z_s, y) + w_kd T^2 KL(softmax(Z(z_t) / T) || softmax(Z(z_s) / T))

- **Gain (ImageNet, 100 epochs in the code):** R34 to R18, KD 71.03 to 71.42 and DKD 71.70 to 71.88; R50 to MobileNetV1, KD 70.50 to 72.18. The KD weight changed at the same time, so part of the gain may be tuning. On CIFAR-100, accuracy was flat for KD weights 6 to 15.
- **YAML:** `kd.standardise: true`. The factory wraps the existing `KD` or `DKD` and z-scores both inputs. No `lwfm` change.
- **T must be lower for us (our arithmetic).** A z-score over K classes is at most sqrt(K - 1). For K = 11, the teacher's highest possible probability is 0.36 at T = 2, 0.76 at T = 1 and 0.99 at T = 0.5. For K = 1000 at T = 2 it is about 1.
- **Sweep:** T in {0.5, 1, 2} for 11 classes, {1, 2, 3} with KDL-03's 50; `kd.weight` in {1, 3, 9} with `ce.weight` 1.0.
- **Pitfall:** it discards the teacher's confidence. CE must keep the raw student logits.

### KDL-05 DIST
[Huang et al., NeurIPS 2022](https://arxiv.org/abs/2205.10536) (note `2205.10536.md`).

    L = CE + beta T^2 mean_i [1 - rho(P_s[i, :], P_t[i, :])] + gamma T^2 mean_j [1 - rho(P_s[:, j], P_t[:, j])]
    P = softmax(z / T), rho = Pearson correlation

- **Our code matches the official code** line for line in effect, including T^2 on both terms and eps = 1e-8. The paper's equations omit T^2, which only matters when T is not 1.
- **Our settings now match (T-17).** Paper: CE 1, beta = gamma = 2. The official config gets this from `DIST(1, 1)` times `kd_loss_weight: 2`. E2 used `dist.weight: 1.0` with beta = gamma = 1, which was half; it now uses 2.0.
- **Sweep:** `dist.weight` in {1, 2, 3}, T in {1, 4} (ImageNet, CIFAR-100). `dist.T` is in the YAML; E2 runs only weight 2 at T = 1. Then gamma = 0 against beta = 0 for the best.
- **With our imbalance (inference):** the intra-class term averages over classes, so it already treats them equally. The inter-class term averages over images, so "other" dominates it. Favour gamma if DIST loses named-class recall.
- **Pitfall:** the intra-class term depends on batch content. At batch 256 each named class has about 5 images; do not shrink the batch.

### KDL-06 DKD
[Zhao et al., CVPR 2022](https://arxiv.org/abs/2203.08679) (note `2203.08679.md`).

    KD  = TCKD + (1 - p_t[y]) NCKD
    DKD = T^2 (alpha TCKD + beta NCKD)
    TCKD = KL over {y, not y};  NCKD = KL over the classes other than y, renormalised

- **Our code matches the official code:** same terms, T^2 and batch mean. It masks with -1e4 where the official code uses -1000; both remove the class. Ours also clamps the student's binary probabilities, which avoids log(0) but stops TCKD's gradient once the student saturates.
- **Values used:**

| Source | T | alpha | beta | Warm-up |
|---|---|---|---|---|
| CIFAR-100 | 4 | 1 | 2 to 8 | 20 of 240 epochs |
| ImageNet R34 to R18 | 1 | 0.5 (paper), 1.0 (code default) | 0.5 | none in effect |
| ImageNet R50 to MobileNetV1 | 1 | 0.5 (paper), 1.0 (code default) | 2 | none in effect |
| VanillaKD search, R50 student | 1 | best 2 | best 1; 8 lost 1.1 points | - |

- **Our E2 rows are fixed (T-17).** The old beta = 8 was a CIFAR-100 value for T = 4, run at T = 1; E2 now sweeps beta 0.5, 1 and 2 at T = 1, and `dkd.T` is in the YAML. There is still no warm-up, since `callbacks` are ignored (F-05). E2's planned ramp of 20 epochs out of 25 would leave almost no training at full weight; use 2 to 3.
- **Sweep:** T = 1 with alpha = 1, beta in {0.5, 1, 2}; T = 4 with beta in {2, 8} once a ramp exists. The authors suggest beta grows with the teacher's gap `z_t[y] - max(other z_t)`; `teacher_outputs` can measure it.
- **With our imbalance (inference):** for an "other" image, NCKD compares only the 10 named classes, where the teacher's differences are mostly noise, and those are 80% of images. For a named image, the merged "other" logit tends to dominate NCKD. A large beta amplifies both, so DKD needs per-class weights to be compared fairly with weighted KD.

### KDL-07 Hard-label distillation
[DeiT](https://arxiv.org/abs/2012.12877) (note `2012.12877.md`).

    L = 0.5 CE(z_s, y) + 0.5 CE(z_s, argmax z_t)

- **Gain:** DeiT-Ti on ImageNet, RegNetY-16GF teacher, 300 epochs: 72.2 alone, 72.2 with soft KD, 74.3 with hard. Soft KD was run at one setting (T = 3, weight 0.1), so it was not tuned. The distillation token added only 0.2 more.
- **Teacher:** for DeiT-B, a CNN teacher (RegNetY-8GF, 81.7) gave 82.7 and a similar DeiT-B teacher (81.8) gave 81.9. Try `resnet50` first for `vit_ti`.
- **YAML:** a `hard_kd` loss on `[student.logits, teacher.logits]`: class-weighted CE on the teacher's argmax. No `lwfm` change.
- **Pitfall:** measure how often the teacher disagrees with the label on augmented training images. If it is rare, this is just CE.

### KDL-08 WKD-L
[Lv et al., NeurIPS 2024](https://arxiv.org/abs/2412.08139) (note `2412.08139.md`).

    L = CE + L_t + w <Q, C>,   Q = Sinkhorn plan between the non-target distributions
    C_ij = 1 - exp(-kappa (1 - similarity_ij)),   L_t = -p_t[y] log p_s[y]

- **Gain:** ImageNet R34 to R18, 100 epochs: 72.49 against KD 71.03 and DKD 71.70. CIFAR-100 with a ResNet-18 student: ViT-S teacher 80.81 against KD 77.26; Swin-T teacher 81.42 against KD 78.74.
- **Values:** T = 2, w = 30, kappa = 1, eta = 0.05, 9 or 10 Sinkhorn iterations.
- **Cheapest similarity:** cosine between the teacher's classifier weights (72.19, against 72.49 for CKA), which needs no pass over the data.
- **Cost:** 280 ms per step against 215 for KD at 1000 classes, batch 256.
- **Pitfall:** it needs the label's index among the distilled classes, so with KDL-03 the batch must carry fine labels. With 11 classes there is little class structure to use.
