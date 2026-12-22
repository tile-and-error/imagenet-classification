"""Knowledge-distillation losses: plain `nn.Module`s on logits [B, C] or embeddings
[B, D], with labels [B] where needed. Bind them to names with a LossBinding, e.g.

    LossBinding("kd", KD(T=4), ["student.logits", "teacher.logits"])
    LossBinding("dkd", DKD(), ["student.logits", "teacher.logits", "targets.class"])
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def kl_over_batch(log_p_s: Tensor, p_t: Tensor, w: Tensor | None) -> Tensor:
    """KL(p_t || p_s) averaged over the batch: sum_i w_i KL_i / sum_i w_i with sample
    weights w [B], the plain mean without."""
    if w is None:
        return F.kl_div(log_p_s, p_t, reduction="batchmean")
    kl = F.kl_div(log_p_s, p_t, reduction="none").sum(1)  # one KL per sample
    return (w * kl).sum() / w.sum()


class KD(nn.Module):
    """Hinton KD: T^2 * KL(softmax(z_t / T) || softmax(z_s / T)), averaged over the
    batch. With per-class `weight`, each sample's KL is weighted by its true class's
    weight instead, so it also needs the labels."""

    weight: Tensor | None

    def __init__(self, T: float = 4.0, weight: Tensor | None = None):
        super().__init__()
        self.T = T
        self.weighted = weight is not None
        self.register_buffer("weight", weight)  # moves with .to(device)

    def forward(
        self,
        student_logits: Tensor,
        teacher_logits: Tensor,
        labels: Tensor | None = None,
    ) -> Tensor:
        T = self.T
        log_p_s = F.log_softmax(student_logits / T, 1)
        p_t = F.softmax(teacher_logits / T, 1)
        if self.weight is None:
            return T**2 * kl_over_batch(log_p_s, p_t, None)
        if labels is None:
            raise ValueError(
                "weighted KD needs the labels: bind it to targets.class too"
            )
        # Unweighted KD is dominated by a majority class (e.g. a large "other" class),
        # which students then learn to always predict. Class weights, as in weighted
        # CE, give each class an equal share
        return T**2 * kl_over_batch(log_p_s, p_t, self.weight[labels])


class DKD(nn.Module):
    """Decoupled KD (Zhao et al., 2022): T^2 * (alpha * TCKD + beta * NCKD), where
    TCKD matches the target class against all others, and NCKD matches the
    distribution over the non-target classes. Per-class `weight` weights each sample's
    terms by its true class's weight, as in KD."""

    weight: Tensor | None

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        T: float = 1.0,
        weight: Tensor | None = None,
    ):
        super().__init__()
        self.alpha, self.beta, self.T = alpha, beta, T
        self.register_buffer("weight", weight)  # moves with .to(device)

    def forward(
        self, student_logits: Tensor, teacher_logits: Tensor, labels: Tensor
    ) -> Tensor:
        T = self.T
        w = None if self.weight is None else self.weight[labels]
        gt = F.one_hot(labels, student_logits.shape[1]).bool()
        p_s = F.softmax(student_logits / T, 1)
        p_t = F.softmax(teacher_logits / T, 1)
        # Target vs everything else, as two-way distributions
        b_s = torch.stack([p_s[gt], 1 - p_s[gt]], 1).clamp_min(1e-12)
        b_t = torch.stack([p_t[gt], 1 - p_t[gt]], 1)
        tckd = kl_over_batch(b_s.log(), b_t, w)
        # Non-target classes only: -1e4 removes the target from both softmaxes
        nckd = kl_over_batch(
            F.log_softmax(student_logits / T - 1e4 * gt, 1),
            F.softmax(teacher_logits / T - 1e4 * gt, 1),
            w,
        )
        return T**2 * (self.alpha * tckd + self.beta * nckd)


def pearson(p: Tensor, q: Tensor, dim: int, eps: float = 1e-8) -> Tensor:
    """Pearson correlation of the probabilities p and q along `dim`, shrunk towards 0
    where either is nearly constant."""
    mean_p, mean_q = p.mean(dim), q.mean(dim)
    a, b = p - mean_p.unsqueeze(dim), q - mean_q.unsqueeze(dim)
    # The gradient grows as 1 / |a|, without limit as p becomes constant (e.g. a ViT's
    # zero-initialised head). The floor is relative to the mean because probabilities
    # scale as 1 / classes: a fixed one would also change ordinary values
    norm_a = a.norm(dim=dim).clamp_min(0.1 * mean_p)
    norm_b = b.norm(dim=dim).clamp_min(0.1 * mean_q)
    return (a * b).sum(dim) / (norm_a * norm_b + eps)


class DIST(nn.Module):
    """DIST (Huang et al., 2022): matches correlations rather than exact
    probabilities, across classes per sample (inter, weight beta) and across the
    batch per class (intra, weight gamma)."""

    def __init__(self, beta: float = 1.0, gamma: float = 1.0, T: float = 1.0):
        super().__init__()
        self.beta, self.gamma, self.T = beta, gamma, T

    def forward(self, student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
        p_s = F.softmax(student_logits / self.T, 1)
        p_t = F.softmax(teacher_logits / self.T, 1)
        inter = 1 - pearson(p_s, p_t, dim=1).mean()
        intra = 1 - pearson(p_s, p_t, dim=0).mean()
        return self.T**2 * (self.beta * inter + self.gamma * intra)


class EmbedCos(nn.Module):
    """1 - cos(h_s, h_t), averaged over the batch: matches the direction of the
    (projected) student embedding to the teacher's, whatever their norms."""

    def forward(self, student_embed: Tensor, teacher_embed: Tensor) -> Tensor:
        return 1 - F.cosine_similarity(student_embed, teacher_embed, dim=1).mean()


class EmbedMSE(nn.Module):
    """MSE between the (projected) student embedding and the teacher embedding
    standardised per dimension: (h_t - mean) / std, with mean and std usually taken
    over the training set."""

    mean: Tensor
    std: Tensor

    def __init__(self, mean: Tensor, std: Tensor):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, student_embed: Tensor, teacher_embed: Tensor) -> Tensor:
        return F.mse_loss(student_embed, (teacher_embed - self.mean) / self.std)
