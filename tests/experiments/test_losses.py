"""The loss factories, on data whose class weights are easy to work out by hand."""

import math

import pytest
import torch

from experiments.utils.data.images import ImageData
from experiments.utils.training.losses import make_dkd
from lwfm.techniques.distillation import DKD


class FourLabels(ImageData):
    """Labels 0, 1, 2, 2, so the class weights 4 / (3 n_c) are 4/3, 4/3 and 2/3."""

    def __init__(self) -> None:
        self.num_classes = 3
        self.rows = {"train": [{"label": label} for label in "0122"]}


T = 2.0
LABELS = torch.tensor([0, 2])
STUDENT = torch.zeros(2, 3)  # predicts 1/3 each
# At T = 2 the teacher predicts (1/2, 3/8, 1/8), then agrees with the student
TEACHER = T * torch.tensor([[1 / 2, 3 / 8, 1 / 8], [1 / 3, 1 / 3, 1 / 3]]).log()

# The first image's terms; the second's are 0
TCKD = 0.5 * math.log((1 / 2) / (1 / 3)) + 0.5 * math.log((1 / 2) / (2 / 3))
NCKD = 0.75 * math.log((3 / 4) / (1 / 2)) + 0.25 * math.log((1 / 4) / (1 / 2))


@pytest.mark.parametrize(
    ("class_weighted", "share"),  # the first image's share of the batch
    [(False, 1 / 2), (True, (4 / 3) / (4 / 3 + 2 / 3))],
)
def test_make_dkd_has_a_known_value(class_weighted: bool, share: float) -> None:
    dkd = make_dkd(
        FourLabels(), alpha=1.0, beta=3.0, T=T, class_weighted=class_weighted
    )
    expected = torch.tensor(share * T**2 * (1.0 * TCKD + 3.0 * NCKD))
    torch.testing.assert_close(dkd(STUDENT, TEACHER, LABELS), expected)


def test_make_dkd_defaults_to_plain_dkd_at_t_1() -> None:
    # What experiments/kd/e2.yml relies on, as it sets only alpha and beta
    dkd = make_dkd(FourLabels(), alpha=0.5, beta=8.0)
    expected = DKD(alpha=0.5, beta=8.0, T=1.0)(STUDENT, TEACHER, LABELS)
    torch.testing.assert_close(dkd(STUDENT, TEACHER, LABELS), expected, rtol=0, atol=0)
