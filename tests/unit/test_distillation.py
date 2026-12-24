import math
from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from lwfm.loss.losses import LossBinding, LossComposer
from lwfm.techniques.distillation import DIST, DKD, KD, EmbedCos, EmbedMSE

generator = torch.Generator().manual_seed(0)
Z_S = torch.randn(8, 5, generator=generator)  # student logits
Z_T = torch.randn(8, 5, generator=generator)  # teacher logits
Y = torch.randint(0, 5, (8,), generator=generator)


@pytest.mark.parametrize(
    "loss",
    [lambda z: KD()(z, z), lambda z: DKD()(z, z, Y), lambda z: DIST()(z, z)],
    ids=["kd", "dkd", "dist"],
)
def test_identical_logits_give_zero_loss(loss: Callable[[Tensor], Tensor]) -> None:
    assert loss(Z_S).item() == pytest.approx(0.0, abs=1e-5)


def test_kd_is_t_squared_times_the_kl_of_softened_outputs() -> None:
    T = 4.0
    p_t = F.softmax(Z_T / T, 1)
    kl = (p_t * (p_t.log() - F.log_softmax(Z_S / T, 1))).sum(1).mean()
    assert KD(T)(Z_S, Z_T).item() == pytest.approx(T**2 * kl.item(), rel=1e-5)


def test_weighted_kd_with_equal_weights_is_plain_kd() -> None:
    weighted = KD(weight=torch.ones(5))(Z_S, Z_T, Y)
    torch.testing.assert_close(weighted, KD()(Z_S, Z_T))


def test_weighted_kd_weights_each_sample_by_its_class() -> None:
    # Only class 0's samples count when the other classes weigh 0
    weight = torch.tensor([1.0, 0, 0, 0, 0])
    labels = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1])
    only_class_0 = KD()(Z_S[:2], Z_T[:2])
    torch.testing.assert_close(KD(weight=weight)(Z_S, Z_T, labels), only_class_0)


def test_weighted_kd_needs_the_labels() -> None:
    with pytest.raises(ValueError, match="labels"):
        KD(weight=torch.ones(5))(Z_S, Z_T)


# Two samples, T = 1. Row 0 (class 0) has p_s = (1/2, 1/4, 1/4), p_t = (1/4, 1/2, 1/4).
# Row 1 (class 1) has p_s = (1/4, 1/2, 1/4), p_t = (1/4, 1/4, 1/2).
P_S = torch.tensor([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25]])
P_T = torch.tensor([[0.25, 0.5, 0.25], [0.25, 0.25, 0.5]])
# Both samples give KL((1/4, 3/4) || (1/2, 1/2))
TCKD = 0.25 * math.log(1 / 2) + 0.75 * math.log(3 / 2)
# Both samples give KL((2/3, 1/3) || (1/2, 1/2))
NCKD = 2 / 3 * math.log(4 / 3) + 1 / 3 * math.log(2 / 3)


def test_dkd_has_a_known_value() -> None:
    loss = DKD(alpha=1.0, beta=2.0)(P_S.log(), P_T.log(), torch.tensor([0, 1]))
    assert loss.item() == pytest.approx(TCKD + 2 * NCKD, rel=1e-5)


def test_weighted_dkd_has_a_known_value() -> None:
    # Sample 1's teacher agrees with its student, so its KL is 0. With weights 1 and 3,
    # the loss is (1 * KL_0 + 3 * 0) / (1 + 3)
    teacher = torch.stack([P_T[0], P_S[1]]).log()
    dkd = DKD(alpha=1.0, beta=2.0, weight=torch.tensor([1.0, 3.0, 5.0]))
    loss = dkd(P_S.log(), teacher, torch.tensor([0, 1]))
    assert loss.item() == pytest.approx((TCKD + 2 * NCKD) / 4, rel=1e-5)


def test_weighted_dkd_with_equal_weights_is_plain_dkd() -> None:
    weighted = DKD(T=2.0, weight=torch.full((5,), 3.0))(Z_S, Z_T, Y)
    torch.testing.assert_close(weighted, DKD(T=2.0)(Z_S, Z_T, Y))


@pytest.mark.parametrize("loss_class", [DKD, DIST])
def test_the_two_terms_add_up(loss_class: type[DKD] | type[DIST]) -> None:
    # DKD(alpha, beta) and DIST(beta, gamma) are weighted sums of two terms
    first, second = loss_class(1.0, 0.0), loss_class(0.0, 1.0)
    args = (Z_S, Z_T, Y) if loss_class is DKD else (Z_S, Z_T)
    both = loss_class(1.0, 1.0)(*args)
    torch.testing.assert_close(both, first(*args) + second(*args))


def test_dist_has_a_known_value() -> None:
    # Centred, row 0 is (2, -1, -1) / 12 and (-1, 2, -1) / 12, with correlation -1/2,
    # and likewise row 1
    loss = DIST(beta=1.0, gamma=0.0)(P_S.log(), P_T.log())
    assert loss.item() == pytest.approx(1.5, rel=1e-5)


def test_dist_has_a_known_value_at_nearly_uniform_predictions() -> None:
    # Centred, a = (0.01, -0.01) and b = (0.25, -0.25). |a| = 0.014 is below the floor
    # of 0.1 * mean = 0.05, so the correlation is a.b / (0.05 |b|) = 0.2 * sqrt(2), not
    # 1
    student, teacher = torch.tensor([[0.51, 0.49]]), torch.tensor([[0.75, 0.25]])
    loss = DIST(beta=1.0, gamma=0.0)(student.log(), teacher.log())
    assert loss.item() == pytest.approx(1 - 0.2 * math.sqrt(2), rel=1e-5)


@pytest.mark.parametrize("num_classes", [11, 1000])
@pytest.mark.parametrize(("beta", "gamma"), [(1.0, 0.0), (0.0, 1.0)])
def test_dist_gradient_is_ordinary_at_uniform_predictions(
    beta: float, gamma: float, num_classes: int
) -> None:
    generator = torch.Generator().manual_seed(0)
    student, teacher = torch.randn(2, 8, num_classes, generator=generator)

    def gradient_norm(logits: Tensor) -> float:
        logits = logits.clone().requires_grad_()
        DIST(beta, gamma)(logits, teacher).backward()
        assert logits.grad is not None
        return logits.grad.norm().item()

    ratio = gradient_norm(torch.zeros_like(student)) / gradient_norm(student)
    assert 1 < ratio < 300


def test_embed_cos_matches_direction_only() -> None:
    h = torch.randn(4, 6, generator=generator)
    assert EmbedCos()(3 * h, h).item() == pytest.approx(0.0, abs=1e-6)  # any norm
    assert EmbedCos()(h, -h).item() == pytest.approx(2.0)  # opposite


def test_embed_mse_standardises_the_teacher_embedding() -> None:
    h_s, h_t = (
        torch.randn(4, 3, generator=generator),
        torch.randn(4, 3, generator=generator),
    )
    mean, std = torch.tensor([1.0, 0, -1]), torch.tensor([2.0, 1, 0.5])
    expected = F.mse_loss(h_s, (h_t - mean) / std)
    torch.testing.assert_close(EmbedMSE(mean, std)(h_s, h_t), expected)


def test_buffers_move_with_the_loss_composer() -> None:
    # The class weights and statistics are buffers, so composer.to(device) moves them
    kd = KD(weight=torch.ones(5))
    mse = EmbedMSE(torch.zeros(3), torch.ones(3))
    composer = LossComposer(
        [
            LossBinding("kd", kd, ["s.logits", "t.logits", "targets.class"]),
            LossBinding("mse", mse, ["s.embed", "t.embed"]),
        ]
    )
    assert set(composer.state_dict()) == {
        "loss_modules.0.weight",
        "loss_modules.1.mean",
        "loss_modules.1.std",
    }
