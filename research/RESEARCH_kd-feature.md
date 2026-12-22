# Feature and embedding distillation

## Techniques

"Pooled" works with today's `embed` output. "Maps" needs a new model output (see KDF-05).

- [ ] **KDF-01 Weight and centre EmbedCos** (P1, pooled) - sweep `cos.weight` over 1, 5, 25 and centre the teacher embedding. + almost free, and our weight of 1 is 25x below the published one. - weight must be retuned per teacher.
- [ ] **KDF-02 Projector and normalisation options** (P1, pooled) - plain linear or orthogonal projector, no output LayerNorm, normalise the teacher only. + best ViT-Ti ablation found (+2.0). - no ImageNet CNN-student evidence.
- [ ] **KDF-03 RSD** (P1, pooled) - pushes the student-teacher cross-correlation matrix to the identity. + beats KD on 8 of 9 cross-architecture pairs with ResNet18, MobileNetV2 or DeiT-T students (one of them with FitNet added). - loss weights unpublished in what we could read.
- [ ] **KDF-04 BN + LogSum** (P2, pooled) - batch-normalise both sides, then log sum |diff|^4. + strong for ViT -> CNN. - only +0.10 over projected MSE on ResNet34 -> ResNet18.
- [ ] **KDF-05 Dense token matching (Proteus)** (P1 for phase 3, P2 now; maps) - MSE on CLS and on every patch. + ADE20K 44.0 -> 50.0. - no ImageNet gain; needs aligned grids.
- [ ] **KDF-06 ViTKD shallow mimicking** (P2, maps) - match blocks 0 and 1 only. + adds to logit KD. - ViT -> ViT of one family only.
- [ ] **KDF-07 OFA exit branches** (P2, maps) - stage features to logits, supervised by teacher logits. + safest cross-architecture use of stages. - branches can outweigh the student.
- [ ] **KDF-08 Channel-wise distillation** (P2, phase 3, maps) - KL over spatial positions per channel. + built for segmentation. - works better on logit maps than features.
- [ ] **KDF-09 Kept projector: SimKD, Lift** (P3) - keep the projector at inference. + faster convergence. - adds deployed cost; must be benchmarked as a different student.
- [ ] **KDF-10 CosPress** (P3, maps) - learned reduction on the *teacher* side, so no student projector. + slightly beats Proteus. - second objective to train.
- [~] **HCD** - rejected: -0.01 to +0.40 over OFA, more modules, weights per pair, code disagrees with paper.
- [~] **RKD, CC, CRD** - rejected: below plain KD on every CNN-ViT pair in the OFA ImageNet table.
- [~] **Mimicking the last ViT block token by token, beside CE** - rejected for ViT-Ti: -1.06 (ViTKD). Pooled or label-free versions do work.
- [~] **Direct stage-to-stage matching across CNN and ViT** - rejected: features dissimilar under CKA, and FitNet is unreliable: it loses to KD on 4 of the same 9 pairs, by up to 3.55, and wins clearly (+0.74) on one.
- [~] **H0-mini DINO/iBOT heads** - rejected for now: needs the teacher's own heads, no ablations, 4,350 GPU-hours.
- [x] **EmbedCos, EmbedMSE** - in `lwfm/techniques/distillation.py`, used by E3.

## Recommendation

1. KDF-01 and KDF-02 first: pooled only, and they decide how every later feature loss is set up.
2. KDF-03 on the CNN-ViT pairs (ViT-B/16 and DINOv2 -> ResNet18; ResNet50 -> ViT-Ti).
3. Always run each feature loss alone *and* on top of logit KD: gains over KD are often under 1 point.
4. Expose spatial maps before phase 3, then KDF-05. It is the technique most likely to carry to pathology.
5. Add KDF-04, 06 and 07 only if 1-3 leave a gap.

## Evaluation and training details

**Projector: what the evidence supports**

| Choice | Use | Evidence |
|---|---|---|
| Side | student | All recipes below. CosPress is the exception: it reduces the teacher instead |
| Present when widths match? | yes | R34 -> R18, both 512-d: MSE 71.08 without, 71.53 with ([2303.11098](https://arxiv.org/abs/2303.11098), Table 9) |
| Linear or MLP | linear | CIFAR-100 R32x4 -> R8x4: linear 75.14; 2, 3, 4 layers 75.12, 74.56, 74.30 ([2310.17183](https://arxiv.org/abs/2310.17183)). No ImageNet comparison found. Pathryoshka uses 3-layer MLPs, without an ablation |
| Constraint | orthogonal is worth testing | DeiT-Ti 76.3 -> 77.9 ([2403.06213](https://arxiv.org/abs/2403.06213), Table 6) |
| Ensemble of 3 | skip | R34 -> R18 71.67 -> 71.94 (2310.17183) |
| Head design | minor | Linear+GELU, GELU+Linear, LN+Linear all within 0.3 on ImageNet ([Proteus](https://arxiv.org/abs/2407.10366), Table 20) |
| Normalisation | the teacher's matters; BN beats L2 norm across architectures | ViT -> MobileNetV3, 20% of ImageNet: none 54.13, L2 54.65, group 59.08, batch 59.28 (2303.11098, Table 1) |
| After training | discard | So it costs nothing at inference. Exceptions: SimKD, Lift |

**Our losses and projector** (from reading the code; consequences are inference, not results)

- `make_projector` is Linear then LayerNorm on the *output*. Of the recipes read, only Lift puts LayerNorm there. VkD normalises the teacher only, 2303.11098 uses non-affine BN on both sides, and Proteus puts LN on the *input*.
- `EmbedCos` ignores scale, so the output LN only adds centring and a learned gain and bias. It is mostly redundant there.
- `EmbedMSE`: the LN fixes each sample's norm before the gain, but the standardised target's norm varies between images. Try it without the LN.
- ResNet embeddings are averages of ReLU outputs, so all are non-negative and any two have a high cosine. This weakens the `EmbedCos` signal and inflates the `embed_cos` metric. Subtracting the train mean, which `make_mse` already computes, fixes both.
- `make_mse` takes its statistics from unaugmented images, while training targets are augmented. Batch statistics avoid the mismatch.
- `EmbedMSE` averages over dimensions and `EmbedCos` does not depend on them, so equal weights do not mean equal strength. Sweep each one's weight separately.
- Neither loss reads labels or class weights, so the large "other" class dominates them in proportion to its size.

**Sources.** Papers and code were read through a fetch tool that summarises pages, so check
an equation against the original before implementing it. X-Distill was seen only as a search
summary. SimKD, CWD, CosPress, RSD and 2310.17183 were read by the researcher and have no
note in `research/notes/`; the rest do.

**Protocol**

- Baselines per pair: CE, CE + KD, CE + feature, CE + KD + feature. Several papers' released code adds a logit KL term that the paper's equation omits (2303.11098, VkD), so their "feature" gains are partly logit KD.
- Published gains are for 100 epochs (CNN) or 300 (ViT) on ImageNet. E3 runs 25 epochs on 17,500 images, so expect a different ranking; confirm winners on the 100-epoch schedule.
- Report a frozen probe beside the student's own head. Label-free matching transfers better while top-1 hides it: ViT-S from DINOv2-B, CE + KL gives 80.3 ImageNet and 71.5 fine-grained; feature MSE gives 81.7 and 85.3 (Proteus, Table 1).
- A bigger teacher is not always better for features: ViT-S fine-grained is 85.8 from DINOv2-B, 82.2 from L and 80.6 from g (Proteus, Table 18).
- No paper read reports seeds. Treat differences under about 0.3 as ties.

**Cross-architecture results** (ImageNet top-1; CNN students 100 epochs, DeiT-T 300; from OFA Table 1 and RSD Table 2, which share the baselines. RSD's epochs were not stated in what we read)

| Teacher -> student | CE | KD | FitNet | OFA | RSD |
|---|---|---|---|---|---|
| DeiT-T -> ResNet18 | 69.75 | 70.22 | 70.44 | 71.34 | **71.70** |
| Swin-T -> ResNet18 | 69.75 | 71.14 | 71.18 | 71.85 | **72.13** |
| Mixer-B/16 -> ResNet18 | 69.75 | 70.89 | 70.78 | 71.38 | **71.41** |
| ResNet50 -> DeiT-T | 72.17 | 75.10 | 75.84 | 75.73 (76.55 with FitNet) | 76.17 with FitNet |
| ConvNeXt-T -> DeiT-T | 72.17 | 74.00 | 70.45 | 74.41 | **74.46** |

- For ResNet18, same-family is still competitive: ResNet34 -> ResNet18 reaches 72.10 with OFA, though ResNet34 scores only 73.31 itself.
- ResNet50 -> DeiT-T is where plain feature matching beats KD most clearly. ConvNeXt-T -> DeiT-T, also CNN to ViT, is where it fails, so test per teacher.
- **No result was found for our exact pairs** ViT-B/16 or DINOv2 -> ResNet18 on ImageNet. [X-Distill](https://arxiv.org/abs/2601.11269) distils DINOv2-L into ResNet18 with feature MSE, but scores robot control only.

**What carries over**

| | Dense segmentation | Pathology foundation models |
|---|---|---|
| Pooled losses (01-04) | weak: CLS-only gives the worst ADE20K | yes: need no labels or teacher classes, but tile-level only |
| Patch matching (05) | yes, best evidence | yes: Pathryoshka uses cosine on CLS plus MSE on standardised patch tokens |
| ViTKD (06), OFA (07) | COCO only; untested | ViTKD possible. OFA no: needs teacher logits, which these encoders lack |
| CWD (08) | yes, designed for it | only with a segmentation teacher |

Caution: H0-mini matched patch tokens and still only equalled a from-scratch ViT-B on EVA segmentation (Consep 0.629 vs 0.629, Monusac 0.643 vs 0.644), so the ADE20K gain may not transfer ([2501.16239](https://arxiv.org/abs/2501.16239), Table 1).

## In depth

### KDF-01 Weight and centre EmbedCos
Source: [Chen et al. 2310.17183](https://arxiv.org/abs/2310.17183).

    L = CE + a * (1 - mean_i cos(f(s_i), t_i)),   a = 25,   f = Linear + ReLU

- **Reported:** ResNet34 -> ResNet18, ImageNet, 100 epochs: CE 69.75, one projector 71.67, three 71.94. DenseNet201 -> ResNet18: 72.29. No ViT.
- **Conflict:** 2303.11098 finds L2 normalisation nearly useless for ViT -> CNN (54.13 -> 54.65). Its weight is not stated, so weight and centring are both live explanations.
- **Ours:** `cos.weight: [1.0, 5.0, 25.0]`. Centring needs `EmbedCos` to accept an optional `mean`, or an experiment-side loss reusing `make_mse`'s statistics.
- **Pitfall:** the ReLU on their projector suits non-negative CNN targets only. ViT CLS embeddings are signed, so leave it out.

### KDF-02 Projector and normalisation options
Source: [VkD, 2403.06213](https://arxiv.org/abs/2403.06213), [code](https://github.com/roymiles/vkd).

    L = CE + smooth_l1(P z_s, LayerNorm(z_t)) + KL(logits),   P has orthonormal columns, all weights 1

- **Reported:** RegNetY-160 -> DeiT-Ti, 300 epochs: neither 76.3, normalisation only 76.9, orthogonal only 77.9, both 78.3. The ablation does not say whether every row includes the KL term. The CE baseline of 72.2 uses other augmentation, so do not credit the projector with all 6 points.
- **Why:** P^T P = I preserves the student's inner products, so the projector cannot absorb the error that should reach the backbone.
- **Build:** `torch.nn.utils.parametrizations.orthogonal(nn.Linear(d_s, d_t, bias=False))`. It needs d_s <= d_t, which holds for all our pairs (192 or 512 -> 512, 768, 2048).
- **Ours:** give `make_projector` two params, `kind: linear | orthogonal | mlp` and `out_norm: none | layer`. Give the loss `teacher_norm: none | dataset | batch | layer`.
- **Pitfalls:** no output LayerNorm with the orthogonal kind, since it undoes the isometry. Training was 36% slower per step than linear (DeiT-S). VkD pools *patch* tokens, not CLS. Check it under mixed precision.

### KDF-03 RSD
Source: [Zhang et al. 2507.21844](https://arxiv.org/abs/2507.21844) (ICCV 2025). No code found. We read the paper through a fetch tool; the supplement was not accessible.

    P_ij = corr over the batch of (z_t[:, i], h(z_s)[:, j])
    L = CE + lambda * mean_ij( w_ij * (P_ij - I_ij)^2 ),   w_ij = 1 if i = j, else kappa
    h = Linear(expand) -> BatchNorm -> GELU -> Linear(d_t),   discarded after training

- **Reported:** table above. Without logit KD, so stacking them is untested. Below KD only for Mixer-B/16 -> MobileNetV2 (71.90 vs 71.92).
- **Unknown:** kappa, the expansion width and the ImageNet lambda. A search snippet of the supplement gives lambda = 0.1 for CIFAR-100. The authors say results are sensitive to both. Sweep lambda first; for kappa start small, by analogy with Barlow Twins (our inference).
- **Ours:** one new loss on `[projector.embed, teacher.embed]` plus `kind: mlp` with BatchNorm. No framework change.
- **Pitfalls:** with batch 256 and d_t = 768 or 2048 the matrix is rank-deficient and noisy (off-diagonal noise about 1/sqrt(256) = 0.06). Compute it in float32. A constant teacher dimension gives 0/0, so add an epsilon.

### KDF-04 BN + LogSum
Source: [Miles and Mikolajczyk 2303.11098](https://arxiv.org/abs/2303.11098), [code](https://github.com/roymiles/Simple-Recipe-Distillation).

    L = CE + 2.0 * log( sum_{b,d} |BN(W z_s) - BN(z_t)|^4 ) + 1.0 * KL(T = 1)     # released ResNet code

- BN is non-affine, eps 1e-4. Exponent 4 to 5 is best. Features are globally pooled.
- **Reported:** ResNet34 -> ResNet18, 100 epochs: KD 70.66, this 71.63. RegNetY-160 -> DeiT-Ti, 300 epochs: 77.2, against 74.5 for DeiT's own distillation. LogSum alone: ResNet50 -> ResNet18 70.03 -> 71.29.
- **Pitfalls:** the DeiT code uses a per-dimension correlation instead of this difference. The sum makes the gradient depend on batch size and d_t, so fix the batch size when comparing.
- **Ours:** one new loss module holding two BatchNorm1d layers. They have buffers but no weights, so the optimiser does not need to see them.

### KDF-05 Dense token matching (Proteus)
Source: [2407.10366](https://arxiv.org/abs/2407.10366), [code](https://github.com/BeSpontaneous/Proteus-pytorch).

    L = MSE(P1 cls_s, cls_t) + MSE(P2 tokens_s, tokens_t) + MSE(P3 masked patches_s, patches_t),   weights 1, no labels
    P_k = LayerNorm(d_s) -> Linear(d_s, d_t)

- **Reported:** DINOv2-B -> ViT-S/14, 300 epochs, ADE20K: CLS only 44.0, CLS + feature 47.4, all three 50.0. ImageNet linear stays at 81.7 to 81.8. DINOv2-S -> ViT-Ti/14: ImageNet 75.2, ADE20K 40.7.
- [CosPress](https://arxiv.org/abs/2411.15239) reports a much smaller effect of the masked term for ViT-Ti on Pascal VOC (69.7 -> 70.5). Skip masking at first: it doubles the student's forward passes.
- **Needed:** a `map` output, [B, D, H, W], from every model. The backbones already compute it and discard it. `ModelNode` picks named fields from the returned dict, so this is an `experiments/` change only.
- **Also needed:** a 1x1 convolution projector and a loss over [B, D, H, W] that resizes the grids.

| Model | 64 px student input | 224 px |
|---|---|---|
| resnet18 | 8x8 (small stem) | 7x7 |
| vit_ti | 8x8 (patch 8) | 14x14 |
| resnet50, resnet34 teachers | see 224 | 7x7 |
| vit_b16, vit_b16_swag | see 224 | 14x14 |
| dinov2_b14 | see 224 | 16x16, or 14x14 at 196 px |

- Teachers always resize to 224. DINOv2 at 196 px would match `vit_ti` exactly at 224. Elsewhere, average-pool the finer grid when the ratio is whole and interpolate otherwise.
- **Pitfalls:** Proteus's authors say patch sizes must match; interpolation is our workaround, untested. Random crops stay aligned because both models see the same view. No CNN student was tested.

### KDF-06 ViTKD shallow mimicking
Source: [2209.02432](https://arxiv.org/abs/2209.02432), [code](https://github.com/yzd-v/cls_KD).

    L = CE + 3e-5 * sum_{blocks 0,1; tokens; dims} (F_t - W F_s)^2 / B  [+ 3e-6 * masked generation of the last block]

- **Reported:** DeiT III-S -> DeiT-T, baseline 74.42: KD 76.01, NKD 76.68, ViTKD 76.06, ViTKD + NKD 77.78. Shallow term alone 75.31.
- Use for `vit_b16*` -> `vit_ti` only. A CaiT-S24 teacher made it worse (73.12), so the architecture family matters. DINOv2 is doubtful for the same reason (our inference).
- **Needed:** per-block outputs, e.g. `map_0` and `map_1`. The weights suit 224 px, 196 tokens and d_t = 384 because the loss is a *sum*; use a mean and retune.

### KDF-07 OFA exit branches
Source: [2310.19444](https://arxiv.org/abs/2310.19444), [code](https://github.com/Hao840/OFAKD).

    L = CE + l_g(z_s, z_t) + sum_{k=1..4} l_g(branch_k(F_k), z_t)
    l_g(z_s, z_t) = -sum_c ((p_t + y)^g - y)_c log p_s_c,   T = 1

- g = 1.4 for DeiT-T -> ResNet18 and 1.1 for ResNet50 -> DeiT-T. All four branches matter: 70.62 -> 71.34.
- This follows the code. The paper's equation leaves the non-target terms unpowered.
- **Needed:** four stage maps and four branches. RSD measured OFA's branches at 28.2M parameters for a 9.6M student, so training is costly.
- Our "other" logit is a logsumexp of merged classes, which g sharpens too. Check the result per class.

### KDF-08 Channel-wise distillation
Source: [Shu et al. 2011.13256](https://arxiv.org/abs/2011.13256).

    L = a * T^2 / C * sum_c KL( softmax_xy(y_t[c] / T) || softmax_xy(y_s[c] / T) ),   T = 4; a = 50 features, 3 logit maps

- **Reported:** PSPNet-R101 -> PSPNet-R18, Cityscapes val mIoU, ImageNet-initialised: baseline 70.09, feature maps 74.63, logit maps 75.90.
- Leave until dense teachers exist (phase 3), and start with the logit-map version. A 1x1 convolution fixes channel mismatch.

### Notes on KDF-09 (P3)
- [SimKD](https://arxiv.org/abs/2203.14001), ResNet50 -> ResNet18, 120 epochs: KD 71.29, SimKD 71.66. A quarter of the way through: 52.75 vs 61.73, so it suits short budgets.
- [Lift](https://arxiv.org/abs/2511.15572), CaiT-S24 -> DeiT-Tiny, 300 epochs: 77.53 with KD for +4.65% parameters. There is no logit-KD result for the unmodified student, so its benefit over KD is unproven.
- `dinov2_b14`'s own classifier reads four CLS tokens plus mean patches, so it cannot be reused on `embed`. The fitted `TaskHead` can.
