"""Small trainable modules on the student's embed."""

from torch import Tensor, nn


def make_projector(*, in_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim))


class Probe(nn.Linear):
    def forward(self, input: Tensor) -> Tensor:
        return super().forward(input.detach())  # its loss never trains the student
