"""The settings each sweep tries on top of a task's YAML, with one trial per row and
seed.

A row sets `<entry>.<param>` values that exist in the YAML, and the rest stay as
written. Settings of a model that no row's losses use have no effect, so a sweep over
students can always set projector.in_dim and probe.in_features."""

from dataclasses import dataclass

from experiments.utils.models.teachers import TEACHERS
from lwfm.orchestration.hyperparameters import HyperparameterTable
from lwfm.util.hyperparameters import cartesian, grid, vstack


@dataclass(frozen=True)
class Sweep:
    rows: HyperparameterTable
    objective: str | None = None  # a val/ metric, if not the YAML's


# The KD settings that E2-E4 use. These are placeholders until E1 has run. Then copy its
# best row here, and nowhere else. BEST_WEIGHTED also sets DKD's class weights
BEST_CE, BEST_KD = 0.5, 0.5
BEST_T, BEST_WEIGHTED = 2.0, False

SWEEPS = {
    # Does the teacher's softened output help, and at which temperature and weight?
    "e1_logit_kd": Sweep(
        vstack(
            {  # baseline without a teacher signal
                "ce.weight": [1.0],
                "kd.weight": [0.0],
                "kd.T": [4.0],
                "kd.class_weighted": [False],
            },
            cartesian(
                {"ce.weight": [0.5, 0.1], "kd.weight": [0.5, 0.9]},
                grid({"kd.T": [1.0, 2.0, 4.0], "kd.class_weighted": [False, True]}),
            ),
        )
    ),
    # Is another logit loss better, and does that depend on the teacher? KD, DKD with
    # three betas and DIST, with a CNN and a ViT teacher (10 trials). E1's first row
    # is the baseline without a teacher.
    # - Teachers. For a ResNet-18 on ImageNet, DKD and DIST beat KD with a ResNet-34
    #   teacher (WKD, arXiv 2412.08139, tables 4 and 10). With other architectures it is
    #   mixed (OFA-KD, table 1). KD wins for Swin-T and Mixer-B/16, DIST for DeiT-T
    #   (70.64 against 70.22). resnet50 and vit_b16 have similar top-1 (80.9, 81.1);
    #   resnet34 (73.3) would mix architecture with teacher quality
    # - dkd.beta is the ImageNet range at T = 1. 8 is a CIFAR-100 value, for T = 4 and a
    #   20-epoch warm-up (DKD, arXiv 2203.08679, appendix A.2)
    # - dist.weight is the paper's beta = gamma = 2 with CE 1 (DIST, arXiv 2205.10536)
    # - Tuning is uneven. Once E1 has run, KD has the best of 12 settings, against 3 for
    #   DKD and 1 for DIST, and all 12 were tried with resnet50 only
    "e2_logit_losses": Sweep(
        cartesian(
            grid(
                {
                    "teacher.name": ["resnet50", "vit_b16"],
                    "kd.T": [BEST_T],
                    "kd.class_weighted": [BEST_WEIGHTED],
                    "dkd.class_weighted": [BEST_WEIGHTED],
                }
            ),
            {
                "ce.weight": [BEST_CE, 1.0, 1.0, 1.0, 1.0],
                "kd.weight": [BEST_KD, 0.0, 0.0, 0.0, 0.0],
                "dkd.weight": [0.0, 1.0, 1.0, 1.0, 0.0],
                "dkd.beta": [0.5, 0.5, 1.0, 2.0, 0.5],
                "dist.weight": [0.0, 0.0, 0.0, 0.0, 2.0],
            },
        )
    ),
    # Does matching features help? CE + cos, CE + MSE, KD + cos, cos only (without
    # labels the student's own logits stay untrained, so only the probe's score is fair)
    "e3_embedding_kd": Sweep(
        {
            "ce.weight": [1.0, 1.0, BEST_CE, 0.0],
            "kd.weight": [0.0, 0.0, BEST_KD, 0.0],
            "kd.T": [BEST_T] * 4,
            "kd.class_weighted": [BEST_WEIGHTED] * 4,
            "cos.weight": [1.0, 0.0, 1.0, 1.0],
            "mse.weight": [0.0, 1.0, 0.0, 0.0],
            "probe_ce.weight": [1.0] * 4,
        },
        objective="val/probe_bal_acc",
    ),
    # Which teacher is best, with E1's best KD?
    "e4_teachers": Sweep(
        cartesian(
            {
                "ce.weight": [BEST_CE],
                "kd.weight": [BEST_KD],
                "kd.T": [BEST_T],
                "kd.class_weighted": [BEST_WEIGHTED],
            },
            {"teacher.name": list(TEACHERS)},
        )
    ),
    # Every loss and student once, as baseline, KD, class-weighted KD, DKD,
    # class-weighted DKD, DIST, cos, MSE, cos with a ViT student
    "smoke": Sweep(
        {
            "ce.weight": [1.0, 0.1, 0.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "kd.weight": [0.0, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "kd.class_weighted": [False, False, True, *[False] * 6],
            "dkd.weight": [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            "dkd.class_weighted": [*[False] * 4, True, *[False] * 4],
            "dist.weight": [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
            "cos.weight": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            "mse.weight": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "probe_ce.weight": [1.0] * 9,
            "student.name": [*["resnet18"] * 8, "vit_ti"],
            "projector.in_dim": [*[512] * 8, 192],
            "probe.in_features": [*[512] * 8, 192],
        }
    ),
}
