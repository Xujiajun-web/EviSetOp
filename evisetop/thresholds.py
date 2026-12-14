from __future__ import annotations

import json
from collections.abc import Sequence
from numbers import Real
from pathlib import Path

REGION_NAMES = ("WT", "TC", "ET")
DEFAULT_THRESHOLDS = (0.5, 0.5, 0.5)


def validate_region_thresholds(
    values: float | Sequence[float],
) -> tuple[float, float, float]:
    if isinstance(values, Real):
        thresholds = (float(values),) * 3
    else:
        thresholds = tuple(float(value) for value in values)
        if len(thresholds) != 3:
            raise ValueError("Expected exactly three thresholds ordered as WT TC ET")
    if not all(0.0 <= value <= 1.0 for value in thresholds):
        raise ValueError(f"Thresholds must lie in [0, 1], got {thresholds}")
    return thresholds


def load_thresholds(path: str | Path) -> tuple[float, float, float]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = (
        payload.get("thresholds", payload) if isinstance(payload, dict) else payload
    )
    if isinstance(values, dict):
        try:
            values = [values[name] for name in REGION_NAMES]
        except KeyError as error:
            raise ValueError(
                f"Threshold file must contain WT, TC and ET: {path}"
            ) from error
    return validate_region_thresholds(values)


def resolve_thresholds(
    scalar: float | None = None,
    values: Sequence[float] | None = None,
    path: str | Path | None = None,
) -> tuple[float, float, float]:
    specified = sum(option is not None for option in (scalar, values, path))
    if specified > 1:
        raise ValueError(
            "Use only one of a scalar threshold, three region thresholds, or a threshold file"
        )
    if path is not None:
        return load_thresholds(path)
    if values is not None:
        return validate_region_thresholds(values)
    if scalar is not None:
        return validate_region_thresholds(scalar)
    return DEFAULT_THRESHOLDS


def checkpoint_patch_size(
    checkpoint: dict[str, object],
    override: Sequence[int] | None,
) -> tuple[int, int, int]:
    if override is not None:
        patch_size = tuple(int(value) for value in override)
    else:
        experiment = checkpoint.get("experiment_config", {})
        stored = (
            experiment.get("patch_size", (96, 96, 96))
            if isinstance(experiment, dict)
            else (96, 96, 96)
        )
        patch_size = tuple(int(value) for value in stored)
    if len(patch_size) != 3 or any(
        value <= 0 or value % 8 != 0 for value in patch_size
    ):
        raise ValueError(
            f"Patch dimensions must be positive and divisible by 8, got {patch_size}"
        )
    return patch_size
