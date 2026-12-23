"""Loss factories that need the data or a teacher; the rest are in lwfm.techniques."""

from torch import nn

from experiments.utils.data.images import ImageData
from experiments.utils.models.teachers import teacher_outputs
from lwfm.techniques.distillation import KD, EmbedMSE


def make_ce(data: ImageData) -> nn.Module:
    return nn.CrossEntropyLoss(weight=data.class_weights())


def make_kd(data: ImageData, *, T: float, class_weighted: bool) -> nn.Module:
    return KD(T, data.class_weights() if class_weighted else None)


def make_mse(data: ImageData, *, teacher: str) -> nn.Module:
    embed = teacher_outputs(data, teacher, "train")["embed"].double()
    return EmbedMSE(embed.mean(0).float(), embed.std(0).clamp_min(1e-6).float())
