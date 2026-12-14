from __future__ import annotations

import csv
import inspect
import os
import random
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().detach().cpu().clone(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [
            value.detach().cpu().clone() for value in torch.cuda.get_rng_state_all()
        ]
    return state


_OPTIONAL_CHECKPOINT_STATES = frozenset(
    {"optimizer_state", "scheduler_state", "scaler_state", "rng_state"}
)


def _coroutine_paths(
    value: Any,
    path: str,
    seen: set[int],
) -> list[tuple[str, Any]]:
    if inspect.iscoroutine(value):
        return [(path, value)]
    if isinstance(value, (str, bytes, bytearray, int, float, bool, type(None))):
        return []
    identity = id(value)
    if identity in seen:
        return []
    seen.add(identity)
    found: list[tuple[str, Any]] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            found.extend(_coroutine_paths(key, f"{path}.<key>", seen))
            found.extend(_coroutine_paths(item, f"{path}[{key!r}]", seen))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(_coroutine_paths(item, f"{path}[{index}]", seen))
    elif isinstance(value, (set, frozenset)):
        for index, item in enumerate(value):
            found.extend(_coroutine_paths(item, f"{path}.<set:{index}>", seen))
    return found


def prepare_checkpoint_payload(
    payload: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Remove corrupted optional runtime states while preserving model weights.

    A coroutine can never be a valid serialized training state. Critical model
    fields still fail loudly; an affected optimizer/scheduler/scaler/RNG state
    is omitted so inference checkpoints remain usable and training can continue.
    """

    prepared = dict(payload)
    warnings: list[str] = []
    for key, value in payload.items():
        found = _coroutine_paths(value, key, set())
        if not found:
            continue
        paths = ", ".join(path for path, _ in found)
        for _, coroutine in found:
            coroutine.close()
        if key not in _OPTIONAL_CHECKPOINT_STATES:
            raise TypeError(
                f"Cannot save checkpoint: coroutine found in critical field {paths}"
            )
        prepared.pop(key, None)
        warnings.append(f"omitted {key} because it contains coroutine(s): {paths}")
    if warnings:
        prepared["checkpoint_warnings"] = warnings
    return prepared, warnings


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_state = state["torch"]
    if not isinstance(torch_state, torch.Tensor):
        torch_state = torch.as_tensor(torch_state, dtype=torch.uint8)

    torch.set_rng_state(torch_state.detach().to(device="cpu", dtype=torch.uint8))
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [
            torch.as_tensor(value, dtype=torch.uint8).detach().cpu()
            for value in state["cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def validate_device_compatibility(device: torch.device) -> None:
    if device.type != "cuda":
        return
    capability = torch.cuda.get_device_capability(device)
    architecture = f"sm_{capability[0]}{capability[1]}"
    compiled_architectures = torch.cuda.get_arch_list()
    if capability >= (12, 0) and architecture not in compiled_architectures:
        raise RuntimeError(
            f"GPU {torch.cuda.get_device_name(device)} requires {architecture}, but "
            f"this PyTorch build provides {compiled_architectures}. Install a "
            "PyTorch >=2.7 wheel built with CUDA >=12.8 for RTX 50-series GPUs."
        )


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def append_csv(path: str | Path, row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return

    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        existing_rows = [
            {key: value for key, value in existing.items() if key is not None}
            for existing in reader
        ]
    new_fields = [key for key in row if key not in fieldnames]
    if new_fields:
        fieldnames.extend(new_fields)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(existing_rows)
            writer.writerow(row)
        os.replace(temporary, path)
        return

    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fieldnames).writerow(row)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def nonempty_subsets(items: Iterable[str]) -> list[tuple[str, ...]]:
    values = tuple(items)
    return [
        tuple(values[index] for index in range(len(values)) if mask & (1 << index))
        for mask in range(1, 1 << len(values))
    ]
