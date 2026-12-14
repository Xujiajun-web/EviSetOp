from __future__ import annotations

import torch
from torch import nn

from .blocks import ResidualBlock


class ResidualBottleneck(nn.Module):
    """Conventional 3D residual bottleneck."""

    def __init__(
        self,
        channels: int,
        blocks: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [ResidualBlock(channels, channels, dropout) for _ in range(blocks)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x
