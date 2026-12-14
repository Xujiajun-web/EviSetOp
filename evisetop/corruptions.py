from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter

CORRUPTION_TYPES = (
    "gaussian_noise",
    "blur",
    "bias_field",
    "local_dropout",
    "slice_dropout",
    "contrast_degradation",
)
CORRUPTION_TYPE_TO_ID = {name: index + 1 for index, name in enumerate(CORRUPTION_TYPES)}
CLEAN_CORRUPTION_TYPE_ID = 0


@dataclass(frozen=True)
class CorruptionResult:
    image: np.ndarray
    quality: np.ndarray
    name: str
    severity: float
    normalized_quality: float = 1.0
    type_id: int = CLEAN_CORRUPTION_TYPE_ID


def _brain_mask(image: np.ndarray) -> np.ndarray:
    return np.abs(image) > 1e-6


@lru_cache(maxsize=16)
def _coordinate_grid(
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reuse immutable-by-convention grids for repeated patch corruptions."""

    return np.meshgrid(
        np.linspace(-1.0, 1.0, shape[0], dtype=np.float32),
        np.linspace(-1.0, 1.0, shape[1], dtype=np.float32),
        np.linspace(-1.0, 1.0, shape[2], dtype=np.float32),
        indexing="ij",
    )


def normalized_quality(name: str, raw_severity: float) -> float:
    """Map type-specific severity to synthetic acquisition quality in [0, 1]."""
    severity = float(np.clip(raw_severity, 0.0, 1.0))
    if name == "gaussian_noise":
        value = np.exp(-2.0 * severity)
    elif name == "blur":
        value = np.exp(-1.5 * severity)
    elif name == "bias_field":
        value = np.exp(-1.25 * severity)
    elif name in {"local_dropout", "slice_dropout"}:
        value = 1.0 - severity
    elif name == "contrast_degradation":
        value = np.exp(-1.75 * severity)
    else:
        raise ValueError(f"Unknown corruption type: {name!r}")
    return float(np.clip(value, 0.0, 1.0))


def apply_random_corruption(
    image: np.ndarray,
    rng: np.random.Generator,
    corruption_types: Sequence[str] = CORRUPTION_TYPES,
) -> CorruptionResult:
    """Apply a documented synthetic degradation and return its quality target.

    These transformations are stress-test augmentations, not claims of exact MRI
    acquisition physics. The returned target is a controlled supervision signal
    derived from the sampled severity.
    """

    choices = tuple(str(name) for name in corruption_types)
    if not choices or any(name not in CORRUPTION_TYPE_TO_ID for name in choices):
        raise ValueError(
            f"corruption_types must be a non-empty subset of {CORRUPTION_TYPES}"
        )
    image = image.astype(np.float32, copy=True)
    brain = _brain_mask(image)
    quality = np.ones_like(image, dtype=np.float32)
    severity = float(rng.uniform(0.25, 1.0))
    name = str(rng.choice(choices))
    scalar_quality = normalized_quality(name, severity)

    if name == "gaussian_noise":
        noise = rng.normal(0.0, 0.75 * severity, size=image.shape).astype(np.float32)
        image[brain] += noise[brain]
        quality[brain] = scalar_quality

    elif name == "blur":
        sigma = 0.4 + 1.8 * severity
        blurred = gaussian_filter(image, sigma=sigma).astype(np.float32)
        image[brain] = blurred[brain]
        image[~brain] = 0.0
        quality[brain] = scalar_quality

    elif name == "bias_field":
        zz, yy, xx = _coordinate_grid(tuple(int(v) for v in image.shape))
        direction = rng.normal(size=3).astype(np.float32)
        direction /= np.linalg.norm(direction) + 1e-6
        field = direction[0] * zz + direction[1] * yy + direction[2] * xx
        field = np.exp(0.55 * severity * field).astype(np.float32)
        image[brain] *= field[brain]
        quality[brain] = scalar_quality

    elif name == "contrast_degradation":
        if brain.any():
            mean = float(image[brain].mean())
            image[brain] = mean + (image[brain] - mean) * (1.0 - 0.85 * severity)
        quality[brain] = scalar_quality

    elif name == "slice_dropout":
        axis = int(rng.integers(0, 3))
        count = max(1, round(image.shape[axis] * (0.05 + 0.20 * severity)))
        start = int(rng.integers(0, max(1, image.shape[axis] - count + 1)))
        region_list = [slice(None)] * 3
        region_list[axis] = slice(start, start + count)
        region = tuple(region_list)
        local_brain = brain[region]
        local_image = image[region]
        local_image[local_brain] *= 1.0 - severity
        image[region] = local_image
        local_quality = quality[region]
        local_quality[local_brain] = scalar_quality
        quality[region] = local_quality

    else:
        shape = np.asarray(image.shape)
        fraction = rng.uniform(0.15, 0.40, size=3)
        extent = np.maximum(4, (shape * fraction).astype(int))
        start = np.asarray(
            [rng.integers(0, max(1, shape[i] - extent[i] + 1)) for i in range(3)]
        )
        stop = np.minimum(shape, start + extent)
        region = tuple(slice(int(start[i]), int(stop[i])) for i in range(3))
        attenuation = 1.0 - severity
        image[region] *= attenuation
        local_brain = brain[region]
        local_quality = quality[region]
        local_quality[local_brain] = scalar_quality
        quality[region] = local_quality

    if brain.any():
        scalar_quality = float(quality[brain].mean())
    return CorruptionResult(
        image=image,
        quality=quality,
        name=name,
        severity=severity,
        normalized_quality=scalar_quality,
        type_id=CORRUPTION_TYPE_TO_ID[name],
    )
