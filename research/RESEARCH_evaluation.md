# Evaluation: cost metrics, protocols and training recipes

## Techniques
- [ ] **EVAL-01 Correct FLOPs for attention** (P1) - count with MHA's fast path off and the math SDPA kernel. + fixes a real undercount. - counts a different kernel from the one timed.
- [ ] **EVAL-02 Throughput at best batch size** (P1) - sweep powers of two, time synchronised windows, re-time the winner. + shows real batch cost. - slowest metric to measure, and GPU-specific.
- [ ] **EVAL-03 Peak GPU memory** (P1) - `max_memory_allocated` above a baseline, at batch 1, 64 and B*. + one API call. - wrong if the teacher's memory is not excluded.
- [ ] **EVAL-04 Nominal and stored size** (P1) - sum numel x bits, not `torch.save` bytes. + right for fake-quant and masks. - nominal bits must be declared by the compression step.
- [ ] **EVAL-05 Fixed cost setting** (P1) - same GPU, input, precision, kernel; quality scored at that precision. + makes rows comparable. - two rows per dense model (fp32, bf16).
- [ ] **EVAL-06 Paired seeds and image bootstrap** (P1) - same seeds in every arm, report paired differences. + separates noise from gain. - needs per-image predictions saved.
- [ ] **EVAL-07 Equal budget and equal tuning** (P1) - same steps, augmentation and number of LR trials per arm; optimiser per architecture. + removes the main confound. - more baseline runs.
- [ ] **EVAL-08 Split the "other" class out** (P1) - named-class recall and "other" recall beside balanced accuracy. + exposes prior shift. - two more columns.
- [ ] **EVAL-09 Stable latency** (P2) - 50 warm-up and 200 timed passes at batch 1. + usable p95. - slightly slower.
- [ ] **EVAL-10 Longer, stronger ViT recipe** (P2) - AdamW, warm-up, Mixup/CutMix, more steps. + `vit_ti` is likely under-trained now. - interacts with KD.
- [ ] **EVAL-11 Bit operations (BOPs)** (P3) - MACs x weight bits x activation bits. + a theoretical cost that quantisation changes. - does not predict speed.
- [~] **P(A>B) test with 29 paired runs** - rejected as the default: too many trainings ([2103.03098](notes/2103.03098.md)); keep for one headline claim.
- [~] **ResNet A3 recipe for small students** - rejected: below the original recipe for ResNet-18, ResNet-34 and ViT-Ti ([2110.00476](notes/2110.00476.md)).
- [~] **FLOPs or parameters as a stand-in for speed** - rejected: correlation with inference time 0.48 and 0.02 ([2308.09372](notes/2308.09372.md), Table 2, checked).

## Recommendation
1. EVAL-01 to EVAL-05 together in T-09, since each changes what `inference_cost` returns.
2. EVAL-08, then EVAL-06: cheap, and they decide whether any E1-E4 ranking means anything.
3. EVAL-07 before the first real sweep, then EVAL-10 for `vit_ti`.
4. EVAL-09 with T-09 if convenient. EVAL-11 only once the `quantisation` topic needs it.

## Evaluation and training details

**Status of the evidence.** Nothing here was executed. Statements about PyTorch come from the
installed source (torch 2.12.1, torchmetrics 1.9.0) or its docs, except where marked as ours.
Most paper numbers were read through a summarising fetch tool; those marked (checked) were
fetched a second time and agreed. Check the PDF before quoting any of them in the report.
"Ours" marks our own inference, arithmetic or choice.

**Cost metrics at a glance**

| Metric | Definition | API | Statistic |
|---|---|---|---|
| Parameters | unique learnable scalars; for pruned models also the non-zero count | `model.parameters()` | exact |
| Size | sum over unique tensors of numel x bits / 8 | parameters, buffers | exact, nominal and stored |
| FLOPs | theoretical operations for one image, 2 per multiply-add | `FlopCounterMode` | exact |
| Throughput | max over batch size B of images/s | `perf_counter`, `cuda.synchronize` | median of 5 windows, with B* |
| Latency | time of one forward at batch 1 | same | median and p95 of 200 |
| Peak memory | most tensor bytes alive in a forward | `cuda.max_memory_allocated` | max, at B = 1, 64, B* |

Parameter pitfalls: masked weights still count, `prune` renames `weight` to `weight_orig`, and
quantised layers may hold weights as buffers or packed objects that `parameters()` misses. Take
the count from the dense model, and add the non-zero count for sparse ones.

**Why all six.** ViTs D48 and W3072 have 4.43 and 4.44 GFLOPs and 93 and 102M parameters, but
take 0.64 and 0.35 ms/image (64 TPU-v3; [2110.12894](notes/2110.12894.md), Table 2, checked).
On a V100, DeiT-Ti has 5M parameters and runs at 2,536 images/s, against ResNet-18's 12M and
4,458 ([2012.12877](notes/2012.12877.md), Table 5): fewer parameters, slower. The Misnomer
paper asks for all indicators, and for claims limited to the set-up measured.

**Quality on the 10 + "other" subset** (ours, from `experiments/kd/run.py` and `splits.py`)
- val has 150 images per named class and 6,000 "other", so "other" is 80% of the data.
- Always predicting "other" scores top-1 0.80, balanced accuracy 0.091 and macro-F1 0.081.
  Print this row in every table. Top-1 is secondary here.
- Select on balanced accuracy. Report macro-F1 beside it, because it also punishes false
  positives on the named classes, which recall does not show directly.
- `MulticlassF1Score(average="macro")` is the mean of per-class F1, the definition
  [1911.03347](notes/1911.03347.md) recommends. It drops a class with no true and no predicted
  sample, so compute it on whole splits only.
- The teachers were pretrained on ImageNet-1k, and `val` is cut from Tiny-ImageNet's training
  images. If those are ImageNet training images, the teacher's own `val` score is optimistic.
  Confirm the origin of `val` and `test` before quoting a teacher baseline.

**ImageNet.** Report top-1 and top-5 on the full 50k val. Over 100 seeds, ResNet-50 (recipe A2,
300 epochs) has standard deviation 0.10 and range 0.48 (2110.00476, checked), so a single-seed
gain under about 0.3 is not evidence (ours). That spread was measured for ResNet-50 only.

**Reporting line for every table:** GPU name, torch and CUDA versions, input size, precision,
attention kernel, compiled or not, B*, seeds, epochs, steps. `manifest.json` already holds the
GPU name and torch version.

## In depth

### EVAL-01 Correct FLOPs for attention
Source: [flop_counter.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py),
and the installed `torch/nn/modules/activation.py` lines 1353-1447.

An operator with no registered formula and no decomposition counts as 0, without a warning.
Two cases affect our ViTs, which use `nn.MultiheadAttention` through torchvision:

1. **Fast path.** In eval mode, without gradients or autocast, and with an even number of
   heads, MHA calls `_native_multi_head_attention`. It is not in the registry, so the QKV and
   output projections and both attention products are lost. ViT-B/16 (12 heads) is affected:
   we expect 22.5 instead of 35.1 GFLOPs, 36% missing (ours, not run). `vit_ti` has 3 heads
   and escapes this one.
2. **CPU attention.** `_scaled_dot_product_flash_attention_for_cpu` is not in the 2.12.1
   registry, so attention products count 0 on a CPU. This appears to have happened already:
   `experiments/old_kd/kd_debug.ipynb` records 0.6948 GFLOPs for `vit_ti` on a CPU, exactly
   our total without them (0.7338 with them).

For a ViT with N tokens, width d, L layers, MLP ratio 4, patch p and C classes:

    FLOPs = L * (24 * N * d^2 + 4 * N^2 * d) + 2 * (N - 1) * 3 * p^2 * d + 2 * d * C

**Protocol.** One image, eval mode, `inference_mode`, fp32:

```python
torch.backends.mha.set_fastpath_enabled(False)  # restore the old value afterwards
with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as flops:
    model(example)
```

**Known values for T-09's test** (ours, from the formula; if the code disagrees, find out why):

| Model | N, d, L, p, C | FLOPs |
|---|---|---|
| `vit_ti`, 64 px | 65, 192, 12, 8, 11 | 733,754,496 |
| ViT-B/16, 224 px | 197, 768, 12, 16, 1000 | 35,127,656,448 |

**Pitfalls**
- Papers often print multiply-adds as FLOPs. The Misnomer paper's 17.63 G for ViT-B/16 is
  about half our 35.1 G. Convert before comparing.
- Norms, activations, softmax and resizing count 0.
- **Quantised:** the registry has no quantised operators, so the count can fall towards 0.
  Count the dense model before conversion, reuse that number and label it "operations".
- **Sparse:** formulas use shapes only, so masks change nothing. Report dense FLOPs, and
  effective FLOPs = sum over layers of FLOPs x (1 - sparsity), marked theoretical. Structured
  pruning that really removes channels is counted correctly.
- Teachers resize 64 px to 224 px internally, so state the backbone's input size.

### EVAL-02 Throughput at best batch size
Sources: [2308.09372](notes/2308.09372.md) (CUDA events, 1,000 forwards, best of several batch
sizes, checked), [timm benchmark.py](https://github.com/huggingface/pytorch-image-models/blob/main/benchmark.py)
(10 warm-up, 40 timed, synchronised, smaller batch on failure),
[PyTorch CUDA notes](https://docs.pytorch.org/docs/2.16/notes/cuda.html) (timing needs a sync).

    T(B) = n * B / t_window        B* = argmax_B T(B)

**Protocol for T-09** (window lengths, tolerances and stopping rules are our choice):

1. Copy the model, move it to the GPU, eval mode, `torch.inference_mode()`. Free the teacher,
   optimiser and loaders first: they reduce the largest batch that fits.
2. Input: `torch.rand(B, 3, H, W, device=device)`, created once per B. Loading is not timed.
3. For B = 1, 2, 4, ..., 1024:
   - 10 warm-up passes at this B, because kernel choice can depend on shape;
   - choose n so that a window lasts at least 0.5 s, and at least 10 passes;
   - `synchronize()`, start the clock, n passes, `synchronize()`, stop. Do this 5 times;
   - record the median, minimum and maximum images/s.
4. Stop at `torch.cuda.OutOfMemoryError`. Leave the `except` block before `empty_cache()`, since
   the traceback keeps tensors alive. Also stop once T(B) has been under 95% of the best for two
   sizes in a row.
5. B* is the smallest B within 2% of the best median.
6. Time B* again with 5 new windows and report that: the maximum of noisy values is biased up.

Return `throughput_img_s`, `throughput_batch` and `throughput_spread` = (max - min) / median,
and keep the whole curve as a table. If B* is 1024, say that the sweep hit its cap.

**Pitfalls**
- Sync around the window, not each pass: a sync per pass stops the CPU queueing work ahead.
- One GPU, no other process. Rerun if the spread exceeds 5%. The paper saw a standard deviation
  of 0.05% over 8 runs on an A100, so a large spread points to contention or heat.
- GPU rankings carry to another GPU (Spearman 0.96, RTX 3090 and A100) better than to a CPU
  (0.75), so never mix devices in a table. Submit all models of a table to one GPU type.
- **Quantised:** fake-quant adds work, so its speed says nothing about deployment. Report "n/a"
  until real int8 kernels run, and compare those with dense bf16, not only fp32.
- **Sparse:** masked weights run at dense speed. Only removed channels or a real sparse kernel
  can be faster, and 2110.12894 reports much smaller speed-ups than FLOP savings.
- `torch.compile` can change the ranking. Default to eager. If it is used, compile every row,
  and warm up at each B because a new shape can recompile.

**Test on a CPU:** the result is positive, B* is in the sweep, and the caller's model keeps its
mode and device. Do not assert speeds.

### EVAL-03 Peak GPU memory
Sources: [torch/cuda/memory.py](https://github.com/pytorch/pytorch/blob/main/torch/cuda/memory.py);
2308.09372 uses the same call, at batch 1.

**Protocol for T-09**, inside `inference_mode`, eval mode:

```python
before = torch.cuda.memory_allocated(device)  # teacher, optimiser, the original model
probe = copy.deepcopy(model).to(device)
x = torch.rand(B, 3, H, W, device=device)
for _ in range(3):  # lazy buffers, kernel choice
    probe(x)
torch.cuda.synchronize(device)
torch.cuda.reset_peak_memory_stats(device)
probe(x)
torch.cuda.synchronize(device)
peak = torch.cuda.max_memory_allocated(device) - before
```

- `peak` = weights + input + the largest set of live activations + workspaces. If the original
  model is on the GPU, its weights are in `before`, so they are not counted twice.
- Report B = 1 (smallest footprint), B = 64 (models at equal work) and B* (memory behind the
  quoted throughput). Never compare models at B* only, because B* differs between them.
- Return `peak_mem_mb_b1`, `peak_mem_mb_b64`, `peak_mem_mb_best`, with 1 MB = 1e6 bytes to match
  `size_mb`. One repeat is enough: 2308.09372 found negligible variation.
- Without CUDA, omit the keys. A 0 would land on the Pareto front.
- If B = 64 does not fit, record that rather than a smaller batch's value.

**Pitfalls**
- `max_memory_reserved` includes the allocator's cache, so it depends on what ran before.
  `nvidia-smi` adds the CUDA context too. Use neither as the headline.
- With gradients on, activations are kept for backward and the peak is a training figure.
- **Quantised:** weight-only int8 shrinks weights, not activations, so expect well under 4x at
  large B. Fake-quant saves nothing.
- **Sparse:** zeros still occupy memory, and masks add to it.

### EVAL-04 Nominal and stored size
Sources: PROMPT.md's definition; the installed `torch/nn/utils/prune.py`;
[torchao get_model_size_in_bytes](https://github.com/pytorch/ao/blob/main/torchao/utils.py).

    nominal = sum_t numel(t) * bits(t) / 8       stored = bytes the tensors occupy

Sum over unique parameters and persistent buffers, compared by identity so that tied weights
count once. `bits` is the declared width of a quantised weight, otherwise `8 * element_size()`.
Scales and zero points count at their own width.

| Case (expected, ours) | `torch.save` size | Nominal size |
|---|---|---|
| dense fp32 | right, plus about 0.1 MB (44.78 against 44.7 for `resnet18`) | right |
| fake-quant int8 | fp32 size: no saving visible | about 1/4 |
| int4 values in int8 storage | 2x too large | right |
| `torch.nn.utils.prune` | about 2x dense: keeps `weight_orig` and a same-shape mask | use the formulas below |

For n weights of b bits at sparsity s, state the storage format:

    bitmask: n * (1 + (1 - s) * b) bits, smaller than dense when s > 1 / b
    index:   n * (1 - s) * (b + i) bits, smaller than dense when s > i / (b + i)

With 32-bit indices the second needs s > 50% at fp32 and s > 80% at int8 (ours; row pointers
ignored). So pruning and quantisation savings do not simply multiply. Use the bitmask by default.

`get_model_size_in_bytes` unpacks torchao tensors, but counts int4 held in int8 as 8 bits and
shared tensors twice. torchao is not installed and would be a new dependency.

### EVAL-05 Fixed cost setting
- **Precision.** `inference_cost` runs in whatever dtype it is given, so record it. Report dense
  models in fp32 and in bf16. The baseline for int8 is dense bf16 on the same GPU.
- **Quality must match.** `Evaluator` never uses autocast, so today a bf16 or int8 cost would sit
  beside an fp32 score. Score each model in the form that was timed.
- **Attention kernel.** Turn the MHA fast path off when timing too, and use the default SDPA
  kernel, not MATH. Otherwise fp32 takes the fast path and autocast does not, so precision and
  kernel change together, and 3-head and 12-head ViTs run different code.
- **Flags to fix and record:** `cudnn.benchmark`, `cudnn.allow_tf32`,
  `get_float32_matmul_precision()`, channels-last or not.
- **Input size.** `resnet18` has a stride-1 stem at 64 px, so it costs 4.44 GFLOPs against 0.73
  for `vit_ti`, 6x more. Costs at 64 px do not carry over to 224 px.
- **Pareto front.** A model is on it if no other is at least as good on both axes and better on
  one. Treat quality differences within the seed interval as ties (ours).

**Where `inference_cost` departs from this protocol**

| Now (`lwfm/evaluation/benchmarks.py`) | Should be |
|---|---|
| FLOPs miss attention on the fast path and on a CPU | EVAL-01 |
| `gflops` covers the whole example batch, while papers give one image | divide by the batch, or require batch 1 |
| `size_mb` is the `torch.save` file | EVAL-04 |
| 10 warm-up, 50 timed: p95 rests on about 3 samples | EVAL-09 |
| no throughput, no memory | EVAL-02, EVAL-03 |
| no record of precision, device, batch or flags | return or log them |
| moves the caller's model, and `train(was_training)` puts every child in the root's mode | work on a copy |

Already right: sync on both sides, `inference_mode`, eval mode, discarded warm-up, median.

### EVAL-06 Paired seeds and image bootstrap
Source: [2103.03098](notes/2103.03098.md): pair the runs, and randomise every source of variation.

**The evaluation set alone is noisy** (ours; binomial, images independent). The standard error of
balanced accuracy, with named recall r and "other" recall r_o, is

    SE = (1/11) * sqrt(10 * r * (1 - r) / n_named + r_o * (1 - r_o) / n_other)

| Split | n_named, n_other | Worst-case SE (r = 0.5) |
|---|---|---|
| val | 150, 6000 | 1.2 points |
| test, assuming 50 images per folder | 50, 2000 | 2.0 points |

At worst, two unpaired models must differ by about 3.3 points on val (1.96 * sqrt(2) * SE). Rows
of one sweep may well be closer than that, so compare them pairwise.

**Protocol**
1. Same seeds in every arm. A seed already sets both initialisation and shuffling.
2. Per seed, take the difference d_i = method - baseline. Report the mean and standard deviation
   of d, and of each arm.
3. 95% interval: mean +- t * s / sqrt(k), where t / sqrt(k) is 2.48 for k = 3 and 1.24 for
   k = 5. Three seeds satisfy PROMPT.md, but five halve the interval; use five on Tiny-ImageNet,
   where runs are cheap.
4. For image noise, resample images within each class, the same images for both models, 1,000
   times, and take the percentile interval of the difference. This needs per-image predictions,
   which runs do not save today.
5. The winner of a one-seed sweep is biased up by selection. Confirm it on seeds that did not
   choose it, and rerun the baseline on those seeds.
6. All seeds share one split, so claims hold for that split. Vary the split's `seed` once for the
   headline result.

Compression after training is paired by construction: compress each seed's own checkpoint and
report the drop from it.

### EVAL-07 Equal budget and equal tuning
Sources: [2110.00476](notes/2110.00476.md), [2106.05237](notes/2106.05237.md),
[2106.10270](notes/2106.10270.md).

- **One recipe for all architectures misleads.** On ImageNet at 300 epochs, ResNet-50 against
  DeiT-S is 79.9 to 79.6 under recipe A2, but 79.2 to 80.4 under T2. Fix the recipe within an
  architecture, and choose it per architecture on the label-only baseline.
- **Longer training favours KD.** ResNet-50 student, BiT-M R152x2 teacher, ImageNet, from 300 to
  4,800 epochs: labels only 78.08 to 76.59, consistent teacher 80.08 to 81.58. A KD gain is
  therefore a function of budget. Report it at two budgets at least, and give the baseline its
  best one.
- **Tuning.** Give baseline and method the same number of LR and weight-decay trials. E1 gives KD
  12 settings and the baseline one, so its best KD row is favoured.
- **Hold fixed across arms:** batch size, steps, schedule, augmentation. Report GPU-hours as
  well, since the teacher's forward pass is not free.
- **Last weights in every arm.** Picking the best epoch on val adds another selection step.
- **YAML:** `optimizer.name`, `lr` and `weight_decay` must change with `student.name`, so tie them
  in the rows. `one_cycle` peaks at 2 x `lr` and `cosine` at `lr`: compare peaks, not `lr`.

### EVAL-08 Split the "other" class out
    named_recall = mean of recall over the 10 named classes
    other_recall = recall of "other"
    bal_acc = (10 * named_recall + other_recall) / 11

Class-weighted and plain losses put different priors into the logits: the CE here is always
weighted, and E1 varies the KD term's weighting. That can raise balanced accuracy and lower top-1
without better features. Report both recalls, and macro average precision
(`MulticlassAveragePrecision`) as a check that needs no decision rule. A gain in balanced accuracy
with flat average precision is probably mostly a prior shift (ours). Each is one torchmetrics
factory in `experiments/utils/runner.py`. The evaluator accepts only single-number metrics, so the
recalls need a small `Metric` that selects the classes.

### EVAL-09 Stable latency
Batch 1, fp32 and bf16, 50 warm-up passes, then 200 passes, each timed between two `synchronize()`
calls with `perf_counter`. Report the median and p95, not the mean, which a few system pauses can
dominate. Wall time includes Python's dispatch, as a user sees it; CUDA events measure the GPU
side only. Throughput is not 1 / latency. The quantised and sparse warnings of EVAL-02 apply.

### EVAL-10 Longer, stronger ViT recipe
Source: [2112.13492](notes/2112.13492.md), Tiny-ImageNet, all 200 classes, 64 px, from scratch, no
KD (recipe and Table 2 checked). AdamW, batch 128, weight decay 0.05, 10 of 100 epochs warm-up,
cosine, CutMix, Mixup, AutoAugment, random erasing 0.25, label smoothing 0.1, stochastic depth
0.1. The LR is 0.003 in the paper but 0.001 in the code, so sweep it. Top-1: ViT (2.8M) 57.07, with
the paper's two locality modules 61.07, ResNet-56 (0.9M) 58.77. That ViT has 9 layers and MLP ratio
2, so it is not our `vit_ti`.

| Student, ImageNet from scratch, 224 px | Epochs | Top-1 |
|---|---|---|
| ViT-Ti, DeiT recipe | 300 | 72.2 |
| ViT-Ti, A2 / A1 | 300 / 600 | 74.1 / 74.7 (checked) |
| ResNet-18, torchvision | not in our note | 69.8 (checked) |
| ResNet-18, A2 / A1 | 300 / 600 | 70.6 / 71.5 (checked) |

- **Our budget is small.** 25 epochs of 17,500 images is 1,700 steps, and 100 epochs is 6,800. The
  recipe above takes about 78,000 steps, and its released sampler makes about 3 passes per
  "epoch". Set budgets in steps, and expect `vit_ti` to be under-trained (ours).
- **First sweep, labels only (ours):** `vit_ti` with AdamW, peak LR {5e-4, 1e-3, 3e-3}, weight
  decay 0.05, cosine, 10% warm-up, at 100 and 400 epochs. `resnet18` with SGD, peak LR {0.05,
  0.1, 0.2}, weight decay 5e-4, at the same step counts.
- **Then augmentation:** Mixup 0.8 and CutMix 1.0, DeiT's values. Removing both cost DeiT-B 6.0
  points at 300 epochs. Stochastic depth, however, hurt ResNet-50 at 100 epochs (A3, 78.06 to
  77.57), so do not add every regulariser to a short run.
- **With KD,** the teacher must see the mixed image, and both arms need the same augmentation.
- **What is missing:** Mixup and CutMix act on batches, and `ImageData` has no batch transform.
  Mixed labels are soft targets, which the metrics and class-weighted losses need care with.
  `make_optimizer` also decays norms, biases and position embeddings, as the paper's code does.
