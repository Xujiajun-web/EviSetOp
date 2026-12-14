from __future__ import annotations

import torch

AMP_DTYPES = ("auto", "bf16", "fp16")


def resolve_amp_dtype(name: str, device: torch.device) -> torch.dtype:
    if name not in AMP_DTYPES:
        raise ValueError(f"amp_dtype must be one of {AMP_DTYPES}, got {name!r}")
    if name == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 AMP is not supported by this CUDA GPU")
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16
