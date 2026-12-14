from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import nibabel as nib
import numpy as np

from .data import BRATS_MODALITIES, NPY_FORMAT_VERSION, brats_regions, normalize_nonzero


def load_raw_brats_case(
    case_dir: Path,
    modalities: Sequence[str] = BRATS_MODALITIES,
    require_label: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray | None, nib.Nifti1Image]:
    images: dict[str, np.ndarray] = {}
    reference: nib.Nifti1Image | None = None
    for modality in modalities:
        path = case_dir / f"{case_dir.name}_{modality}.nii.gz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing modality: {path}")
        nii = nib.load(str(path))
        array = np.asanyarray(nii.dataobj)
        if array.ndim != 3:
            raise ValueError(f"Expected a 3D image, got {array.shape}: {path}")
        if not bool(np.isfinite(array).all()):
            raise ValueError(f"Image contains NaN/Inf: {path}")
        if reference is None:
            reference = nii
        elif nii.shape != reference.shape or not np.allclose(
            nii.affine, reference.affine, atol=1e-4
        ):
            raise ValueError(f"Modalities are not aligned for {case_dir.name}: {path}")
        images[modality] = np.asarray(np.transpose(array, (2, 1, 0)), dtype=np.float32)

    assert reference is not None
    label_path = case_dir / f"{case_dir.name}_seg.nii.gz"
    raw_label: np.ndarray | None = None
    if label_path.is_file():
        label_nii = nib.load(str(label_path))
        if label_nii.shape != reference.shape or not np.allclose(
            label_nii.affine, reference.affine, atol=1e-4
        ):
            raise ValueError(f"Label is not aligned for {case_dir.name}")
        label_array = np.asanyarray(label_nii.dataobj)
        if not bool(np.isfinite(label_array).all()):
            raise ValueError(f"Label contains NaN/Inf: {label_path}")
        if not np.allclose(label_array, np.rint(label_array), atol=1e-6):
            raise ValueError(f"Label contains non-integer values: {label_path}")
        raw_label = np.asarray(
            np.transpose(np.rint(label_array), (2, 1, 0)), dtype=np.int16
        )
    elif require_label:
        raise FileNotFoundError(f"Missing label: {label_path}")
    return images, raw_label, reference


def compute_joint_3d_crop(
    images: dict[str, np.ndarray],
    margin: int = 5,
    multiple: int = 8,
    minimum_size: Sequence[int] = (96, 96, 96),
) -> tuple[slice, slice, slice]:
    if not images:
        raise ValueError("At least one modality is required")
    if margin < 0:
        raise ValueError("margin must be non-negative")
    if multiple < 1:
        raise ValueError("multiple must be at least 1")
    if len(minimum_size) != 3 or any(int(value) < 1 for value in minimum_size):
        raise ValueError("minimum_size must contain three positive integers")
    shapes = {tuple(image.shape) for image in images.values()}
    if len(shapes) != 1:
        raise ValueError(f"Cannot crop mismatched image shapes: {shapes}")
    spatial = next(iter(shapes))
    foreground = np.logical_or.reduce(
        [np.abs(image) > 1e-6 for image in images.values()]
    )
    coordinates = np.where(foreground)
    if coordinates[0].size == 0:
        raise ValueError("All modalities contain only background")

    crop: list[slice] = []
    for axis, (axis_coordinates, length, minimum) in enumerate(
        zip(coordinates, spatial, minimum_size)
    ):
        lower = int(axis_coordinates.min())
        upper = int(axis_coordinates.max()) + 1
        requested = max(upper - lower + 2 * margin, int(minimum))
        requested = min(
            int(length), ((requested + multiple - 1) // multiple) * multiple
        )
        if requested < upper - lower:
            raise ValueError(
                f"Axis {axis} foreground extent exceeds the available crop"
            )
        center = (lower + upper) / 2.0
        start = int(np.floor(center - requested / 2.0))
        start = min(max(0, start), int(length) - requested)
        stop = start + requested
        if not start <= lower < upper <= stop:
            raise RuntimeError(f"Axis {axis} crop does not contain foreground")
        crop.append(slice(start, stop))
    return tuple(crop)


def preprocess_case(
    case_dir: Path,
    output_dir: Path,
    modalities: Sequence[str] = BRATS_MODALITIES,
    margin: int = 5,
    multiple: int = 8,
    minimum_size: Sequence[int] = (96, 96, 96),
    clip: float = 5.0,
    require_label: bool = True,
    overwrite: bool = False,
) -> dict[str, object]:
    images, raw_label, reference = load_raw_brats_case(
        case_dir, modalities, require_label=require_label
    )
    for modality, image in images.items():
        values = image[np.abs(image) > 1e-6]
        if values.size == 0:
            raise ValueError(f"Empty modality for {case_dir.name}: {modality}")
        if float(values.std()) < 1e-6:
            raise ValueError(
                f"Near-constant nonzero modality for {case_dir.name}: {modality}"
            )
    crop = compute_joint_3d_crop(images, margin, multiple, minimum_size)
    normalized = [
        np.ascontiguousarray(normalize_nonzero(images[modality], clip=clip)[crop])
        for modality in modalities
    ]
    image_array = np.stack(normalized).astype(np.float32, copy=False)
    target = (
        np.ascontiguousarray(brats_regions(raw_label)[(slice(None),) + crop])
        if raw_label is not None
        else None
    )
    if raw_label is not None:
        full_count = int((raw_label > 0).sum())
        crop_count = int((raw_label[crop] > 0).sum())
        if full_count != crop_count:
            raise ValueError(
                f"Image-derived crop removes {full_count - crop_count} labeled "
                f"voxels for {case_dir.name}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "images": output_dir / "images.npy",
        "target": output_dir / "target.npy",
        "metadata": output_dir / "metadata.json",
    }
    expected_paths = [paths["images"], paths["metadata"]]
    if target is not None:
        expected_paths.append(paths["target"])
    existing = [path for path in expected_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Processed output already exists for {case_dir.name}: {existing[0]}; "
            "use --overwrite to replace it"
        )

    zooms_xyz = reference.header.get_zooms()[:3]
    original_shape_zyx = tuple(
        int(value) for value in next(iter(images.values())).shape
    )
    metadata: dict[str, object] = {
        "format": NPY_FORMAT_VERSION,
        "case_id": case_dir.name,
        "modalities": list(modalities),
        "image_layout": "K,D,H,W",
        "target_layout": "R,D,H,W",
        "regions": ["WT", "TC", "ET"],
        "normalized_nonzero_zscore": True,
        "normalization_clip": float(clip),
        "original_shape_zyx": list(original_shape_zyx),
        "cropped_shape_zyx": list(image_array.shape[-3:]),
        "crop_start_zyx": [int(axis.start) for axis in crop],
        "crop_stop_zyx": [int(axis.stop) for axis in crop],
        "affine": np.asarray(reference.affine, dtype=np.float64).tolist(),
        "spacing_zyx": [
            float(zooms_xyz[2]),
            float(zooms_xyz[1]),
            float(zooms_xyz[0]),
        ],
        "has_target": target is not None,
        "source_directory": str(case_dir.resolve()),
    }

    np.save(paths["images"], image_array, allow_pickle=False)
    if target is not None:
        np.save(
            paths["target"], target.astype(np.uint8, copy=False), allow_pickle=False
        )
    elif paths["target"].exists() and overwrite:
        paths["target"].unlink()
    paths["metadata"].write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata
