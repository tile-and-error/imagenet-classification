"""Networks that return {"logits": [B, C], "embed": [B, D]}, as every student and
teacher does."""

from collections.abc import Sequence
from typing import Protocol

import torch
from torch import Tensor, nn
from torchvision.models import (
    ResNet,
)
from torchvision.models.vision_transformer import VisionTransformer
from torchvision.transforms import v2

NORMALIZE = v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))  # ImageNet


class ResNetWithEmbed(nn.Module):
    def __init__(self, net: ResNet):
        super().__init__()
        self.net = net

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        n = self.net  # torchvision's ResNet.forward, stopping before fc
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        embed = torch.flatten(n.avgpool(x), 1)
        return {"logits": n.fc(embed), "embed": embed}


class ViTWithEmbed(nn.Module):
    def __init__(self, net: VisionTransformer):
        super().__init__()
        self.net = net

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        n = self.net  # torchvision's VisionTransformer.forward, stopping before heads
        x = n._process_input(x)
        x = torch.cat([n.class_token.expand(len(x), -1, -1), x], dim=1)
        embed = n.encoder(x)[:, 0]
        return {"logits": n.heads(embed), "embed": embed}


class DinoV2Backbone(Protocol):
    def get_intermediate_layers(
        self, x: Tensor, n: int, *, return_class_token: bool
    ) -> Sequence[tuple[Tensor, Tensor]]: ...


class DinoV2Classifier(Protocol):
    """The parts used of the torch.hub model, whose class can't be imported here."""

    backbone: DinoV2Backbone
    layers: int
    linear_head: nn.Module


class DinoV2WithEmbed(nn.Module):
    def __init__(self, net: DinoV2Classifier):
        super().__init__()
        self.net = net

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        # As the hub wrapper's forward: the head reads the class tokens of the last
        # `layers` blocks and the last block's mean patch token
        out = self.net.backbone.get_intermediate_layers(
            x, n=self.net.layers, return_class_token=True
        )
        cls = [c for _, c in out]
        head_in = torch.cat([*cls, out[-1][0].mean(1)], dim=1)
        return {"logits": self.net.linear_head(head_in), "embed": cls[-1]}
