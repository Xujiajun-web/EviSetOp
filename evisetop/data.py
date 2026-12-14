from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, get_worker_info

from .corruptions import (
    CLEAN_CORRUPTION_TYPE_ID,
    CORRUPTION_TYPES,
    apply_random_corruption,
)
from .lattice import validate_lattice_masks

BRATS_MODALITIES = ("t1", "t1ce", "t2", "flair")
NPY_FORMAT_VERSION = "evisetop_npy_v1"


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    directory: Path
    images_path: Path
    target_path: Path | None
    metadata_path: Path


@dataclass
class FullCase:
    case_id: str
    images: dict[str, np.ndarray]
    target: np.ndarray | None
    raw_label: np.ndarray | None
    affine: np.ndarray
    header: nib.Nifti1Header
    spacing_zyx: tuple[float, float, float]
    original_shape_zyx: tuple[int, int, int]
    crop_slices_zyx: tuple[slice, slice, slice]


def assert_disjoint_case_ids(
    train_case_ids: Sequence[str],
    val_case_ids: Sequence[str],
) -> None:
    """Raise when patient identifiers occur in both train and validation."""

    overlap = sorted(set(train_case_ids) & set(val_case_ids))
    if overlap:
        raise RuntimeError(f"Train/validation patient overlap detected: {overlap}")


def discover_cases(
    data_root: str | Path,
    split: str,
    modalities: Sequence[str] = BRATS_MODALITIES,
    require_label: bool = True,
) -> list[CaseRecord]:
    split_dir = Path(data_root) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory does not exist: {split_dir}")

    records: list[CaseRecord] = []
    for case_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        images_path = case_dir / "images.npy"
        target_path = case_dir / "target.npy"
        metadata_path = case_dir / "metadata.json"
        if not images_path.is_file() or not metadata_path.is_file():
            continue
        if require_label and not target_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("format") != NPY_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported processed-data format in {metadata_path}: "
                f"{metadata.get('format')!r}"
            )
        stored_modalities = tuple(metadata.get("modalities", ()))
        if stored_modalities != tuple(modalities):
            raise ValueError(
                f"Modality order mismatch for {case_dir.name}: "
                f"stored={stored_modalities}, expected={tuple(modalities)}"
            )
        records.append(
            CaseRecord(
                case_id=case_dir.name,
                directory=case_dir,
                images_path=images_path,
                target_path=target_path if target_path.is_file() else None,
                metadata_path=metadata_path,
            )
        )
    if not records:
        raise RuntimeError(
            f"No processed {NPY_FORMAT_VERSION} cases found in {split_dir}. "
            "Run preprocess_npy.py before training or inference."
        )
    return records


def normalize_nonzero(image: np.ndarray, clip: float = 5.0) -> np.ndarray:
    image = image.astype(np.float32, copy=False)
    mask = image != 0
    output = np.zeros_like(image, dtype=np.float32)
    if not np.any(mask):
        return output
    values = image[mask]
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-6:
        std = 1.0
    output[mask] = np.clip((values - mean) / std, -clip, clip)
    return output


def brats_regions(label_zyx: np.ndarray) -> np.ndarray:
    label = label_zyx.astype(np.int16, copy=False)
    valid = np.isin(label, (0, 1, 2, 4))
    if not bool(valid.all()):
        unexpected = np.unique(label[~valid]).tolist()
        raise ValueError(f"Unexpected BraTS labels: {unexpected}")
    wt = label > 0
    tc = np.logical_or(label == 1, label == 4)
    et = label == 4

    return np.stack((wt, tc, et), axis=0).astype(np.uint8)


def restore_case_spatial(
    array: np.ndarray,
    case: FullCase,
    fill_value: float = 0,
) -> np.ndarray:
    """Paste a cropped array with arbitrary leading dimensions into full space."""

    if tuple(array.shape[-3:]) == case.original_shape_zyx:
        return array
    expected_crop_shape = tuple(
        int(axis.stop) - int(axis.start) for axis in case.crop_slices_zyx
    )
    if tuple(array.shape[-3:]) != expected_crop_shape:
        raise ValueError(
            f"Array shape {array.shape[-3:]} matches neither crop "
            f"{expected_crop_shape} nor original {case.original_shape_zyx}"
        )
    output = np.full(
        (*array.shape[:-3], *case.original_shape_zyx),
        fill_value,
        dtype=array.dtype,
    )
    prefix = (slice(None),) * (array.ndim - 3)
    output[prefix + case.crop_slices_zyx] = array
    return output


def load_full_case(
    record: CaseRecord,
) -> FullCase:
    metadata = json.loads(record.metadata_path.read_text(encoding="utf-8"))
    if metadata.get("format") != NPY_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported processed-data format for {record.case_id}: "
            f"{metadata.get('format')!r}"
        )
    if metadata.get("case_id") != record.case_id:
        raise ValueError(
            f"Case ID mismatch: directory={record.case_id}, "
            f"metadata={metadata.get('case_id')!r}"
        )
    modalities = tuple(str(value) for value in metadata["modalities"])
    image_array = np.load(record.images_path, allow_pickle=False)
    if image_array.dtype != np.float32:
        raise ValueError(
            f"{record.images_path} must be float32, got {image_array.dtype}"
        )
    cropped_shape = tuple(int(value) for value in metadata["cropped_shape_zyx"])
    expected_image_shape = (len(modalities), *cropped_shape)
    if image_array.shape != expected_image_shape:
        raise ValueError(
            f"Image shape mismatch for {record.case_id}: "
            f"{image_array.shape} != {expected_image_shape}"
        )
    images = {modality: image_array[index] for index, modality in enumerate(modalities)}

    target: np.ndarray | None = None
    if record.target_path is not None:
        target = np.load(record.target_path, allow_pickle=False)
        if target.dtype != np.uint8 or target.shape != (3, *cropped_shape):
            raise ValueError(
                f"Target must be uint8 [3,D,H,W] for {record.case_id}, "
                f"got dtype={target.dtype}, shape={target.shape}"
            )
    original_shape_zyx = tuple(int(value) for value in metadata["original_shape_zyx"])
    crop_start = tuple(int(value) for value in metadata["crop_start_zyx"])
    crop_stop = tuple(int(value) for value in metadata["crop_stop_zyx"])
    crop_slices = tuple(
        slice(start, stop) for start, stop in zip(crop_start, crop_stop)
    )
    if (
        len(original_shape_zyx) != 3
        or len(crop_slices) != 3
        or tuple(axis.stop - axis.start for axis in crop_slices) != cropped_shape
        or any(
            axis.start < 0 or axis.stop > length or axis.start >= axis.stop
            for axis, length in zip(crop_slices, original_shape_zyx)
        )
    ):
        raise ValueError(f"Invalid crop metadata for {record.case_id}")
    affine = np.asarray(metadata["affine"], dtype=np.float64)
    if affine.shape != (4, 4) or not bool(np.isfinite(affine).all()):
        raise ValueError(f"Invalid affine metadata for {record.case_id}")
    spacing_zyx = tuple(float(value) for value in metadata["spacing_zyx"])
    if len(spacing_zyx) != 3 or any(
        not np.isfinite(value) or value <= 0 for value in spacing_zyx
    ):
        raise ValueError(f"Invalid spacing metadata for {record.case_id}")
    header = nib.Nifti1Header()
    header.set_data_shape(tuple(reversed(original_shape_zyx)))
    header.set_zooms(tuple(reversed(spacing_zyx)))
    return FullCase(
        case_id=record.case_id,
        images=images,
        target=target,
        raw_label=None,
        affine=affine,
        header=header,
        spacing_zyx=spacing_zyx,
        original_shape_zyx=original_shape_zyx,
        crop_slices_zyx=crop_slices,
    )


def _extract_patch(
    array: np.ndarray, center: Sequence[int], size: Sequence[int]
) -> np.ndarray:
    spatial = np.asarray(array.shape[-3:])
    size_array = np.asarray(size)
    center_array = np.asarray(center)
    start = center_array - size_array // 2
    stop = start + size_array
    pad_before = np.maximum(0, -start)
    pad_after = np.maximum(0, stop - spatial)
    start = np.maximum(0, start)
    stop = np.minimum(spatial, stop)
    slices = tuple(slice(int(start[i]), int(stop[i])) for i in range(3))
    prefix = (slice(None),) * (array.ndim - 3)
    patch = array[prefix + slices]
    padding = [(0, 0)] * (array.ndim - 3) + [
        (int(pad_before[i]), int(pad_after[i])) for i in range(3)
    ]
    if any(before or after for before, after in padding):
        patch = np.pad(patch, padding, mode="constant")
    if tuple(patch.shape[-3:]) != tuple(size):
        raise RuntimeError(
            f"Patch extraction produced {patch.shape[-3:]}, expected {size}"
        )
    return patch


class BraTSPatchDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        records: Sequence[CaseRecord],
        patch_size: Sequence[int] = (96, 96, 96),
        samples_per_case: int = 8,
        foreground_probability: float = 0.7,
        corruption_probability: float = 0.0,
        corruption_types: Sequence[str] = CORRUPTION_TYPES,
        quality_reliability_gate: bool = False,
        spatial_reliability_gate: bool = True,
        precision_calibration: bool = False,
        modalities: Sequence[str] = BRATS_MODALITIES,
        cache: bool = True,
        cache_cases: int = 4,
        seed: int = 2026,
        augment: bool = True,
    ) -> None:
        self.records = list(records)
        self.patch_size = tuple(int(value) for value in patch_size)
        self.samples_per_case = int(samples_per_case)
        self.foreground_probability = float(foreground_probability)
        self.corruption_probability = float(corruption_probability)
        self.corruption_types = tuple(str(value) for value in corruption_types)
        self.quality_reliability_gate = bool(quality_reliability_gate)
        self.spatial_reliability_gate = bool(spatial_reliability_gate)
        self.precision_calibration = bool(precision_calibration)
        self.modalities = tuple(modalities)
        if len(self.modalities) != 4:
            raise ValueError("Lattice training requires exactly four modalities")
        self.cache = bool(cache)
        self.cache_cases = int(cache_cases) if self.cache else 0
        if self.cache_cases < 0:
            raise ValueError("cache_cases must be non-negative")
        self.seed = int(seed)
        self.augment = bool(augment)
        self._cache: OrderedDict[str, FullCase] = OrderedDict()

    def __len__(self) -> int:
        return len(self.records) * self.samples_per_case

    def _get_case(self, record: CaseRecord) -> FullCase:
        if self.cache and record.case_id in self._cache:
            self._cache.move_to_end(record.case_id)
            return self._cache[record.case_id]
        case = load_full_case(record)
        worker = get_worker_info()

        worker_count = 1 if worker is None else worker.num_workers
        local_cache_cases = (
            (self.cache_cases + worker_count - 1) // worker_count
            if self.cache_cases > 0
            else 0
        )
        if local_cache_cases > 0:
            self._cache[record.case_id] = case
            self._cache.move_to_end(record.case_id)
            while len(self._cache) > local_cache_cases:
                self._cache.popitem(last=False)
        return case

    def _sample_center(
        self, case: FullCase, rng: np.random.Generator
    ) -> tuple[int, int, int]:
        assert case.target is not None
        tumor = case.target[0] > 0
        brain = np.logical_or.reduce(
            [np.abs(case.images[modality]) > 1e-6 for modality in self.modalities]
        )
        candidate = (
            tumor
            if rng.random() < self.foreground_probability and tumor.any()
            else brain
        )
        flat = np.flatnonzero(candidate)
        if flat.size == 0:
            return tuple(int(value // 2) for value in candidate.shape)
        selected = int(flat[rng.integers(0, flat.size)])
        return tuple(
            int(value) for value in np.unravel_index(selected, candidate.shape)
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        epoch, sample_index = divmod(int(index), len(self))
        record = self.records[
            (sample_index // self.samples_per_case) % len(self.records)
        ]

        item_seed = (self.seed + sample_index * 104729 + epoch * 1000003) % (2**63 - 1)
        rng = np.random.default_rng(item_seed)
        case = self._get_case(record)
        assert case.target is not None
        center = self._sample_center(case, rng)
        selected = self.modalities

        images: list[np.ndarray] = []
        corruption_log: list[str] = []
        corruption_present: list[bool] = []
        corruption_severity: list[float] = []
        corruption_type_id: list[int] = []
        quality_scalar_targets: list[float] = []
        quality_maps: list[np.ndarray] = []
        quality_valid_masks: list[np.ndarray] = []
        brain_valid_masks: list[np.ndarray] = []
        for modality in selected:
            patch = _extract_patch(case.images[modality], center, self.patch_size)
            valid = (np.abs(patch) > 1e-6).astype(np.float32)
            if self.precision_calibration:
                brain_valid_masks.append(valid.astype(np.uint8, copy=False))
            if self.augment:
                scale = float(rng.uniform(0.9, 1.1))
                shift = float(rng.uniform(-0.1, 0.1))
                patch = patch.copy()
                patch[valid > 0] = patch[valid > 0] * scale + shift
            was_corrupted = rng.random() < self.corruption_probability
            severity = 0.0
            type_id = CLEAN_CORRUPTION_TYPE_ID
            scalar_quality = 1.0
            quality_map = np.ones_like(patch, dtype=np.float32)
            if was_corrupted:
                result = apply_random_corruption(patch, rng, self.corruption_types)
                patch = result.image
                corruption_log.append(f"{modality}:{result.name}:{result.severity:.3f}")
                severity = result.severity
                type_id = result.type_id
                scalar_quality = result.normalized_quality
                quality_map = result.quality
            images.append(patch[None])
            corruption_present.append(was_corrupted)
            corruption_severity.append(severity)
            corruption_type_id.append(type_id)
            quality_scalar_targets.append(scalar_quality)
            if self.quality_reliability_gate and self.spatial_reliability_gate:
                quality_maps.append(quality_map[None])
                quality_valid_masks.append(valid.astype(np.uint8, copy=False)[None])

        target = _extract_patch(case.target, center, self.patch_size)
        image_array = np.stack(images).astype(np.float32)
        quality_map_array = (
            np.stack(quality_maps).astype(np.float32) if quality_maps else None
        )
        quality_valid_array = (
            np.stack(quality_valid_masks).astype(np.uint8)
            if quality_valid_masks
            else None
        )
        brain_mask_array = (
            np.logical_or.reduce(brain_valid_masks)[None].astype(np.uint8)
            if brain_valid_masks
            else None
        )
        if self.augment:
            for spatial_axis in range(3):
                if rng.random() < 0.5:
                    image_array = np.flip(image_array, axis=spatial_axis + 2)
                    target = np.flip(target, axis=spatial_axis + 1)
                    if quality_map_array is not None:
                        quality_map_array = np.flip(
                            quality_map_array, axis=spatial_axis + 2
                        )
                        quality_valid_array = np.flip(
                            quality_valid_array, axis=spatial_axis + 2
                        )
                    if brain_mask_array is not None:
                        brain_mask_array = np.flip(
                            brain_mask_array, axis=spatial_axis + 1
                        )

            image_array = np.ascontiguousarray(image_array)
            target = np.ascontiguousarray(target)
            if quality_map_array is not None:
                quality_map_array = np.ascontiguousarray(quality_map_array)
                quality_valid_array = np.ascontiguousarray(quality_valid_array)
            if brain_mask_array is not None:
                brain_mask_array = np.ascontiguousarray(brain_mask_array)
        modality_ids = [self.modalities.index(modality) for modality in selected]
        cardinality = int(rng.choice((1, 2)))
        base_indices = rng.choice(4, size=cardinality, replace=False).tolist()
        absent = [value for value in range(4) if value not in base_indices]
        add_i, add_j = rng.choice(absent, size=2, replace=False).tolist()
        mask_s = torch.zeros(4, dtype=torch.bool)
        mask_s[base_indices] = True
        mask_si = mask_s.clone()
        mask_si[add_i] = True
        mask_sj = mask_s.clone()
        mask_sj[add_j] = True
        lattice_masks = torch.stack((mask_s, mask_si, mask_sj, mask_si | mask_sj))

        lattice_add_i, lattice_add_j = validate_lattice_masks(
            lattice_masks[None],
            torch.tensor([add_i], dtype=torch.long),
            torch.tensor([add_j], dtype=torch.long),
        )
        item: dict[str, Any] = {
            "images": torch.from_numpy(image_array),
            "modality_ids": torch.tensor(modality_ids, dtype=torch.long),
            "target": torch.from_numpy(target.astype(np.float32)),
            "case_id": case.case_id,
            "modalities": selected,
            "corruptions": tuple(corruption_log),
            "corruption_present": torch.tensor(corruption_present, dtype=torch.bool),
            "corruption_severity": torch.tensor(
                corruption_severity, dtype=torch.float32
            ),
            "corruption_type_id": torch.tensor(corruption_type_id, dtype=torch.long),
            "acquisition_quality_scalar_target": torch.tensor(
                quality_scalar_targets, dtype=torch.float32
            ),
            "lattice_masks": lattice_masks,
            "lattice_add_i": lattice_add_i[0],
            "lattice_add_j": lattice_add_j[0],
        }
        if quality_map_array is not None:
            item["acquisition_quality_map_target"] = torch.from_numpy(quality_map_array)
            item["quality_valid_mask"] = torch.from_numpy(quality_valid_array).bool()
        if brain_mask_array is not None:
            item["brain_mask"] = torch.from_numpy(brain_mask_array).bool()
        return item


class CaseWindowSampler(Sampler[int]):
    """Shuffle cases in bounded windows while keeping each window cache-resident."""

    def __init__(
        self,
        dataset: BraTSPatchDataset,
        case_window: int,
        seed: int = 2026,
    ) -> None:
        if case_window < 1:
            raise ValueError("case_window must be at least 1")
        self.dataset = dataset
        self.case_window = int(case_window)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 1000003)
        case_order = rng.permutation(len(self.dataset.records)).tolist()
        samples_per_case = self.dataset.samples_per_case
        for start in range(0, len(case_order), self.case_window):
            window = case_order[start : start + self.case_window]
            sample_orders = {
                case_index: rng.permutation(samples_per_case).tolist()
                for case_index in window
            }

            for sample_round in range(samples_per_case):
                for case_index in window:
                    sample_offset = sample_orders[case_index][sample_round]
                    sample_index = case_index * samples_per_case + sample_offset

                    yield self.epoch * len(self.dataset) + sample_index


def set_collate(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    batch_size = len(batch)
    max_modalities = max(item["images"].shape[0] for item in batch)
    _, channels, depth, height, width = batch[0]["images"].shape
    images = torch.zeros(
        batch_size, max_modalities, channels, depth, height, width, dtype=torch.float32
    )
    modality_ids = torch.zeros(batch_size, max_modalities, dtype=torch.long)
    set_mask = torch.zeros(batch_size, max_modalities, dtype=torch.bool)
    corruption_present = torch.zeros(batch_size, max_modalities, dtype=torch.bool)
    corruption_severity = torch.zeros(batch_size, max_modalities, dtype=torch.float32)
    corruption_type_id = torch.zeros(batch_size, max_modalities, dtype=torch.long)
    quality_scalar = torch.ones(batch_size, max_modalities, dtype=torch.float32)

    for batch_index, item in enumerate(batch):
        count = item["images"].shape[0]
        images[batch_index, :count] = item["images"]
        modality_ids[batch_index, :count] = item["modality_ids"]
        set_mask[batch_index, :count] = True
        if "corruption_present" in item:
            corruption_present[batch_index, :count] = item["corruption_present"]
            corruption_severity[batch_index, :count] = item["corruption_severity"]
            corruption_type_id[batch_index, :count] = item["corruption_type_id"]
            quality_scalar[batch_index, :count] = item[
                "acquisition_quality_scalar_target"
            ]

    result = {
        "images": images,
        "modality_ids": modality_ids,
        "set_mask": set_mask,
        "target": torch.stack([item["target"] for item in batch]),
        "case_id": [item["case_id"] for item in batch],
        "modalities": [item["modalities"] for item in batch],
        "corruptions": [item["corruptions"] for item in batch],
        "corruption_present": corruption_present,
        "corruption_severity": corruption_severity,
        "corruption_type_id": corruption_type_id,
        "acquisition_quality_scalar_target": quality_scalar,
    }
    if all("acquisition_quality_map_target" in item for item in batch):
        result["acquisition_quality_map_target"] = torch.stack(
            [item["acquisition_quality_map_target"] for item in batch]
        )
        result["quality_valid_mask"] = torch.stack(
            [item["quality_valid_mask"] for item in batch]
        )
    if all("brain_mask" in item for item in batch):
        result["brain_mask"] = torch.stack([item["brain_mask"] for item in batch])
    lattice_masks = torch.stack([item["lattice_masks"] for item in batch])

    explicit_i = [item.get("lattice_add_i") for item in batch]
    explicit_j = [item.get("lattice_add_j") for item in batch]
    add_i_arg = (
        None
        if any(value is None for value in explicit_i)
        else torch.as_tensor(explicit_i, dtype=torch.long)
    )
    add_j_arg = (
        None
        if any(value is None for value in explicit_j)
        else torch.as_tensor(explicit_j, dtype=torch.long)
    )
    lattice_add_i, lattice_add_j = validate_lattice_masks(
        lattice_masks, add_i_arg, add_j_arg
    )
    result["lattice_masks"] = lattice_masks
    result["lattice_add_i"] = lattice_add_i
    result["lattice_add_j"] = lattice_add_j
    return result
