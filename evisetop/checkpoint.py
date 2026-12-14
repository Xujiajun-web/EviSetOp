from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig
from .model import EviSetOp


def load_model_checkpoint(
    path: str | Path,
    device: torch.device,
) -> tuple[EviSetOp, dict[str, Any]]:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if "model_config" not in checkpoint or "model_state" not in checkpoint:
        raise ValueError("Checkpoint does not contain model_config and model_state")
    model_config = ModelConfig.from_dict(checkpoint["model_config"])
    model = EviSetOp(model_config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    return model, checkpoint
