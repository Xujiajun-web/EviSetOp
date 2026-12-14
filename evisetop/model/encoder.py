from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .blocks import ModalityResBlock


class ModalityAdapter(nn.Module):
    """A lightweight modality-specific residual correction after the shared stem."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.depthwise = nn.Conv3d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.pointwise = nn.Conv3d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.depthwise(torch.nn.functional.gelu(self.norm(x)))
        return x + self.pointwise(torch.nn.functional.gelu(update))


class ModalityStage(nn.Module):
    def __init__(
        self,
        channels: int,
        blocks: int,
        embedding_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                ModalityResBlock(channels, channels, embedding_dim, dropout)
                for _ in range(blocks)
            ]
        )

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, embedding)
        return x


class SharedModalityEncoder(nn.Module):
    """Apply one parameter-shared encoder to every present modality."""

    def __init__(
        self,
        num_modalities: int,
        base_channels: int,
        embedding_dim: int,
        blocks: tuple[int, int, int, int],
        dropout: float = 0.0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        channels = [base_channels * (2**index) for index in range(4)]
        self.channels = tuple(channels)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.checkpoint_preserve_rng_state = dropout > 0
        self.modality_embedding = nn.Embedding(num_modalities, embedding_dim)
        self.stem = nn.Conv3d(1, channels[0], 3, padding=1, bias=False)
        self.modality_adapters = nn.ModuleList(
            [ModalityAdapter(channels[0]) for _ in range(num_modalities)]
        )
        self.stages = nn.ModuleList(
            [
                ModalityStage(channels[index], blocks[index], embedding_dim, dropout)
                for index in range(4)
            ]
        )
        self.downsamples = nn.ModuleList(
            [
                nn.Conv3d(channels[index], channels[index + 1], 3, stride=2, padding=1)
                for index in range(3)
            ]
        )

    def forward(
        self,
        images: torch.Tensor,
        modality_ids: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        if images.ndim != 6:
            raise ValueError(f"Expected [B,K,1,D,H,W], got {tuple(images.shape)}")
        batch, count = images.shape[:2]
        flat_images = images.reshape(batch * count, *images.shape[2:])
        flat_ids = modality_ids.clamp_min(0).reshape(-1)
        embedding = self.modality_embedding(flat_ids)
        x = self.stem(flat_images)
        adapted = torch.empty_like(x)
        for modality_index, adapter in enumerate(self.modality_adapters):
            selected = flat_ids == modality_index
            adapted[selected] = adapter(x[selected])
        x = adapted
        outputs: list[torch.Tensor] = []
        for index, stage in enumerate(self.stages):
            if self.gradient_checkpointing and self.training:
                x = checkpoint(
                    stage,
                    x,
                    embedding,
                    use_reentrant=True,
                    preserve_rng_state=self.checkpoint_preserve_rng_state,
                )
            else:
                x = stage(x, embedding)
            outputs.append(x.reshape(batch, count, *x.shape[1:]))
            if index < len(self.downsamples):
                x = self.downsamples[index](x)
        return outputs, embedding.reshape(batch, count, -1)
