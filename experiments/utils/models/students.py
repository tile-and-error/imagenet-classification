"""Students, trained from scratch at the dataset's image size."""

from torch import nn
from torchvision.models import (
    resnet18,
)
from torchvision.models.vision_transformer import VisionTransformer

from experiments.utils.data.images import ImageData
from experiments.utils.models.backbones import NORMALIZE, ResNetWithEmbed, ViTWithEmbed


def resnet18_student(num_classes: int, image_size: int) -> nn.Module:
    net = resnet18(num_classes=num_classes)
    if image_size <= 64:  # the standard stem would shrink 64 px to 16 px at once
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.register_module("maxpool", nn.Identity())
    return ResNetWithEmbed(net)


def vit_ti_student(num_classes: int, image_size: int) -> nn.Module:
    return ViTWithEmbed(  # DeiT-Tiny's shape
        VisionTransformer(
            image_size=image_size,
            patch_size=8 if image_size <= 64 else 16,
            num_layers=12,
            num_heads=3,
            hidden_dim=192,
            mlp_dim=768,
            num_classes=num_classes,
        )
    )


STUDENTS = {"resnet18": resnet18_student, "vit_ti": vit_ti_student}  # D = 512, 192


def make_student(data: ImageData, *, name: str) -> nn.Module:
    model = STUDENTS[name](data.num_classes, data.spec.image_size)
    return nn.Sequential(NORMALIZE, model)
