from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from .amp import resolve_amp_dtype
from .data import FullCase, restore_case_spatial
from .model.composable import mean_brain_relative_precision_contribution
from .thresholds import validate_region_thresholds


def _scan_starts(length: int, patch: int, overlap: float) -> list[int]:
    if length <= patch:
        return [0]
    stride = max(1, round(patch * (1.0 - overlap)))
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def gaussian_importance_map(patch_size: Sequence[int]) -> torch.Tensor:
    axes = [torch.linspace(-1.0, 1.0, int(size)) for size in patch_size]
    zz, yy, xx = torch.meshgrid(*axes, indexing="ij")
    weight = torch.exp(-0.5 * (zz.square() + yy.square() + xx.square()) / (0.5**2))
    return weight.clamp_min(1e-3)[None, None]


def _pad_to_patch(
    images: torch.Tensor, patch_size: Sequence[int]
) -> tuple[torch.Tensor, tuple[slice, slice, slice]]:
    spatial = images.shape[-3:]
    padding: list[int] = []
    crop_slices: list[slice] = []
    for length, patch in reversed(list(zip(spatial, patch_size))):
        needed = max(0, int(patch) - int(length))
        before = needed // 2
        after = needed - before
        padding.extend((before, after))
    padded = F.pad(images, padding)

    for length, patch in zip(spatial, patch_size):
        needed = max(0, int(patch) - int(length))
        before = needed // 2
        crop_slices.append(slice(before, before + int(length)))
    return padded, tuple(crop_slices)


@torch.inference_mode()
def sliding_window_predict(
    model: torch.nn.Module,
    images: torch.Tensor,
    modality_ids: torch.Tensor,
    device: torch.device,
    patch_size: Sequence[int],
    overlap: float = 0.5,
    amp: bool = True,
    amp_dtype: str = "auto",
    subset_mask: torch.Tensor | None = None,
    return_confidence: bool = False,
    calibration_scales: Sequence[int] = (2, 3),
    calibration_log_precision_max: float = 12.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Return full-volume probabilities for images shaped [K,1,D,H,W]."""

    if images.ndim != 5:
        raise ValueError(f"Expected [K,1,D,H,W], got {tuple(images.shape)}")
    images, crop_slices = _pad_to_patch(images, patch_size)
    depth, height, width = images.shape[-3:]
    starts = [
        _scan_starts(depth, int(patch_size[0]), overlap),
        _scan_starts(height, int(patch_size[1]), overlap),
        _scan_starts(width, int(patch_size[2]), overlap),
    ]
    importance = gaussian_importance_map(patch_size).to(device)
    probability_sum = torch.zeros(
        1, 3, depth, height, width, dtype=torch.float32, device=device
    )
    weight_sum = torch.zeros(
        1, 1, depth, height, width, dtype=torch.float32, device=device
    )
    confidence_sum = torch.zeros(1, 3, dtype=torch.float32, device=device)
    confidence_weight = torch.zeros(1, 1, dtype=torch.float32, device=device)
    modality_ids = modality_ids[None].to(device)
    set_mask = (
        torch.ones_like(modality_ids, dtype=torch.bool)
        if subset_mask is None
        else subset_mask[None].to(device=device, dtype=torch.bool)
    )
    model.eval()
    autocast_enabled = amp and device.type == "cuda"
    autocast_dtype = resolve_amp_dtype(amp_dtype, device)
    empty_subset = not bool(set_mask.any())

    for z, y, x in product(*starts):
        patch = images[
            :,
            :,
            z : z + patch_size[0],
            y : y + patch_size[1],
            x : x + patch_size[2],
        ][None].to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_enabled,
        ):
            if empty_subset or return_confidence:
                encoded = model.encode_modalities(
                    patch, modality_ids, retain_pair_value=False
                )
                output = model.decode_subset(
                    encoded,
                    set_mask,
                    calibration_scales=calibration_scales,
                    calibration_log_precision_max=calibration_log_precision_max,
                )
            else:
                output = model(patch, modality_ids, set_mask)
        probabilities = output["probabilities"].float()
        if not bool(torch.isfinite(probabilities).all().item()):
            raise RuntimeError(
                "Non-finite probabilities detected during sliding-window inference at "
                f"window_start={(z, y, x)}; the checkpoint may be corrupted."
            )
        probability_sum[
            :,
            :,
            z : z + patch_size[0],
            y : y + patch_size[1],
            x : x + patch_size[2],
        ] += probabilities * importance
        weight_sum[
            :,
            :,
            z : z + patch_size[0],
            y : y + patch_size[1],
            x : x + patch_size[2],
        ] += importance
        if return_confidence:
            if "confidence" not in output:
                raise RuntimeError(
                    "return_confidence=True but calibration head is disabled"
                )
            brain_weight = (
                (patch.abs().sum(dim=(1, 2)) > 1e-6).float().sum().clamp_min(1.0)
            )
            confidence_sum += output["confidence"].float() * brain_weight
            confidence_weight += brain_weight

        del probabilities, output, patch
        if empty_subset or return_confidence:
            del encoded

    probability = (probability_sum / weight_sum.clamp_min(1e-6))[0]
    probability = probability[(slice(None),) + crop_slices]
    if return_confidence:
        return probability.cpu(), (confidence_sum / confidence_weight.clamp_min(1.0))[
            0
        ].cpu()
    return probability.cpu()


@torch.inference_mode()
def sliding_window_predict_subsets(
    model: torch.nn.Module,
    images: torch.Tensor,
    modality_ids: torch.Tensor,
    subset_masks: torch.Tensor,
    device: torch.device,
    patch_size: Sequence[int],
    overlap: float = 0.5,
    amp: bool = True,
    amp_dtype: str = "auto",
    query_batch_size: int = 1,
    return_confidence: bool = False,
    calibration_scales: Sequence[int] = (2, 3),
    calibration_log_precision_max: float = 12.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Predict several modality subsets while encoding each window only once.

    ``images`` contains every modality referenced by ``subset_masks`` and has
    shape ``[M,1,D,H,W]``. The return value is ``[Q,3,D,H,W]``. Query chunks
    limit decoder memory without invalidating the shared encoder/evidence cache.
    """

    if images.ndim != 5:
        raise ValueError(f"Expected [M,1,D,H,W], got {tuple(images.shape)}")
    if subset_masks.ndim != 2 or subset_masks.shape[1] != images.shape[0]:
        raise ValueError("subset_masks must have shape [Q,M] matching images")
    if query_batch_size < 1:
        raise ValueError("query_batch_size must be positive")

    images, crop_slices = _pad_to_patch(images, patch_size)
    depth, height, width = images.shape[-3:]
    starts = [
        _scan_starts(depth, int(patch_size[0]), overlap),
        _scan_starts(height, int(patch_size[1]), overlap),
        _scan_starts(width, int(patch_size[2]), overlap),
    ]
    query_count = subset_masks.shape[0]
    importance_cpu = gaussian_importance_map(patch_size)
    probability_sum = torch.zeros(
        query_count, 3, depth, height, width, dtype=torch.float32
    )
    weight_sum = torch.zeros(1, 1, depth, height, width, dtype=torch.float32)
    confidence_sum = torch.zeros(query_count, 3, dtype=torch.float32)
    confidence_weight = torch.zeros(query_count, 1, dtype=torch.float32)
    ids = modality_ids[None].to(device)
    masks = subset_masks.to(device=device, dtype=torch.bool)
    model.eval()
    autocast_enabled = amp and device.type == "cuda"
    autocast_dtype = resolve_amp_dtype(amp_dtype, device)

    for z, y, x in product(*starts):
        patch = images[
            :,
            :,
            z : z + patch_size[0],
            y : y + patch_size[1],
            x : x + patch_size[2],
        ][None].to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_enabled,
        ):
            encoded = model.encode_modalities(patch, ids, retain_pair_value=False)
            for start in range(0, query_count, query_batch_size):
                stop = min(query_count, start + query_batch_size)
                output = model.decode_subsets(
                    encoded,
                    masks[None, start:stop],
                    include_region_aux=False,
                    calibration_scales=calibration_scales,
                    calibration_log_precision_max=calibration_log_precision_max,
                )
                probabilities = output["lattice_probabilities"][0].float()
                if not bool(torch.isfinite(probabilities).all().item()):
                    raise RuntimeError(
                        "Non-finite probabilities detected during cached subset "
                        f"inference at window_start={(z, y, x)}"
                    )
                probability_sum[
                    start:stop,
                    :,
                    z : z + patch_size[0],
                    y : y + patch_size[1],
                    x : x + patch_size[2],
                ] += probabilities.cpu() * importance_cpu
                if return_confidence:
                    if "confidence" not in output:
                        raise RuntimeError(
                            "return_confidence=True but calibration head is disabled"
                        )
                    brain_weight = (
                        (patch.abs().sum(dim=(1, 2)) > 1e-6)
                        .float()
                        .sum()
                        .clamp_min(1.0)
                    )
                    confidence_sum[start:stop] += (
                        output["confidence"][0].float().cpu() * brain_weight.cpu()
                    )
                    confidence_weight[start:stop] += brain_weight.cpu()
                del probabilities, output
        weight_sum[
            :,
            :,
            z : z + patch_size[0],
            y : y + patch_size[1],
            x : x + patch_size[2],
        ] += importance_cpu

        del encoded, patch

    probability = probability_sum / weight_sum.clamp_min(1e-6)
    probability = probability[(slice(None), slice(None)) + crop_slices]
    if return_confidence:
        return probability, confidence_sum / confidence_weight.clamp_min(1.0)
    return probability


def case_input(
    case: FullCase,
    selected_modalities: Sequence[str],
    modality_order: Sequence[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    unknown = set(selected_modalities) - set(modality_order)
    if unknown:
        raise ValueError(f"Unknown modalities: {sorted(unknown)}")
    arrays = [case.images[modality][None] for modality in selected_modalities]
    images = torch.from_numpy(np.stack(arrays).astype(np.float32))
    ids = torch.tensor(
        [modality_order.index(modality) for modality in selected_modalities],
        dtype=torch.long,
    )
    return images, ids


@torch.inference_mode()
def sliding_window_edge_relative_precision_contribution(
    model: torch.nn.Module,
    images: torch.Tensor,
    modality_ids: torch.Tensor,
    source_mask: torch.Tensor,
    added_modality: int,
    device: torch.device,
    patch_size: Sequence[int],
    overlap: float = 0.5,
    amp: bool = True,
    amp_dtype: str = "auto",
    scales: tuple[int, ...] = (2, 3),
) -> torch.Tensor:
    """Return conditional relative precision contribution ``[3]``.

    This is an evidence-strength accounting diagnostic, not an observed or
    predicted segmentation-risk/Dice gain.
    """

    images, crop_slices = _pad_to_patch(images, patch_size)
    depth, height, width = images.shape[-3:]
    starts = [
        _scan_starts(depth, int(patch_size[0]), overlap),
        _scan_starts(height, int(patch_size[1]), overlap),
        _scan_starts(width, int(patch_size[2]), overlap),
    ]
    importance = gaussian_importance_map(patch_size).to(device)
    contribution_sum = torch.zeros(
        1, 3, depth, height, width, device=device, dtype=torch.float32
    )
    weight_sum = torch.zeros(
        1, 1, depth, height, width, device=device, dtype=torch.float32
    )
    ids = modality_ids[None].to(device)
    mask = source_mask[None].to(device)
    autocast_dtype = resolve_amp_dtype(amp_dtype, device)
    for z, y, x in product(*starts):
        patch = images[
            :,
            :,
            z : z + patch_size[0],
            y : y + patch_size[1],
            x : x + patch_size[2],
        ][None].to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=amp and device.type == "cuda",
        ):
            encoded = model.encode_modalities(patch, ids, retain_pair_value=False)
            edge = model.add_modality_to_subset(encoded, mask, added_modality)
        maps = [
            F.interpolate(
                edge["relative_precision_contribution"][scale].float().squeeze(2),
                size=tuple(int(v) for v in patch_size),
                mode="trilinear",
                align_corners=False,
            )
            for scale in scales
        ]
        contribution_patch = torch.stack(maps).mean(0)
        contribution_sum[
            :,
            :,
            z : z + patch_size[0],
            y : y + patch_size[1],
            x : x + patch_size[2],
        ] += contribution_patch * importance
        weight_sum[
            :,
            :,
            z : z + patch_size[0],
            y : y + patch_size[1],
            x : x + patch_size[2],
        ] += importance
        del contribution_patch, maps, edge, encoded, patch
    contribution = contribution_sum / weight_sum.clamp_min(1e-6)
    contribution = contribution[(slice(None), slice(None)) + crop_slices]
    brain = (images.abs().sum(dim=(0, 1)) > 1e-6)[crop_slices][None].to(
        device=device, non_blocking=device.type == "cuda"
    )
    return mean_brain_relative_precision_contribution(contribution[:, :, None], brain)[
        0
    ].cpu()


@torch.inference_mode()
def sliding_window_destination_edge_relative_precision_contributions(
    model: torch.nn.Module,
    images: torch.Tensor,
    modality_ids: torch.Tensor,
    device: torch.device,
    patch_size: Sequence[int],
    overlap: float = 0.5,
    amp: bool = True,
    amp_dtype: str = "auto",
    scales: tuple[int, ...] = (2, 3),
) -> torch.Tensor:
    """Return all destination-member relative contributions ``[K,3]``."""

    images, crop_slices = _pad_to_patch(images, patch_size)
    count = images.shape[0]
    depth, height, width = images.shape[-3:]
    starts = [
        _scan_starts(depth, int(patch_size[0]), overlap),
        _scan_starts(height, int(patch_size[1]), overlap),
        _scan_starts(width, int(patch_size[2]), overlap),
    ]
    importance = gaussian_importance_map(patch_size).to(device)
    contribution_sum = torch.zeros(
        count, 3, depth, height, width, device=device, dtype=torch.float32
    )
    weight_sum = torch.zeros(
        1, 1, depth, height, width, device=device, dtype=torch.float32
    )
    ids = modality_ids[None].to(device)
    autocast_dtype = resolve_amp_dtype(amp_dtype, device)
    for z, y, x in product(*starts):
        patch = images[
            :,
            :,
            z : z + patch_size[0],
            y : y + patch_size[1],
            x : x + patch_size[2],
        ][None].to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=amp and device.type == "cuda",
        ):
            encoded = model.encode_modalities(patch, ids, retain_pair_value=False)
            edge_maps: list[torch.Tensor] = []
            for added in range(count):
                source = torch.ones(1, count, dtype=torch.bool, device=device)
                source[:, added] = False
                edge = model.add_modality_to_subset(encoded, source, added)
                scale_maps = [
                    F.interpolate(
                        edge["relative_precision_contribution"][scale]
                        .float()
                        .squeeze(2),
                        size=tuple(int(v) for v in patch_size),
                        mode="trilinear",
                        align_corners=False,
                    )
                    for scale in scales
                ]
                edge_maps.append(torch.stack(scale_maps).mean(0)[0])
                del scale_maps, edge, source
        stacked_edge_maps = torch.stack(edge_maps)
        contribution_sum[
            :,
            :,
            z : z + patch_size[0],
            y : y + patch_size[1],
            x : x + patch_size[2],
        ] += stacked_edge_maps * importance[0]
        weight_sum[
            :,
            :,
            z : z + patch_size[0],
            y : y + patch_size[1],
            x : x + patch_size[2],
        ] += importance
        del stacked_edge_maps, edge_maps, encoded, patch
    contribution = contribution_sum / weight_sum.clamp_min(1e-6)
    contribution = contribution[(slice(None), slice(None)) + crop_slices]
    brain = (images.abs().sum(dim=(0, 1)) > 1e-6)[crop_slices]
    mask = brain[None, None].to(
        device=device,
        dtype=torch.float32,
        non_blocking=device.type == "cuda",
    )
    denominator = mask.sum(dim=(-3, -2, -1)).clamp_min(1.0)
    return ((contribution * mask).sum(dim=(-3, -2, -1)) / denominator).cpu()


@torch.inference_mode()
def sliding_window_predict_signed_impact(
    model: torch.nn.Module,
    images: torch.Tensor,
    modality_ids: torch.Tensor,
    lattice_masks: torch.Tensor,
    device: torch.device,
    patch_size: Sequence[int],
    overlap: float = 0.5,
    amp: bool = True,
    amp_dtype: str = "auto",
    lattice_add_i: torch.Tensor | int | None = None,
    lattice_add_j: torch.Tensor | int | None = None,
) -> torch.Tensor:
    """Predict compact conditional signed impact ``[4,3]`` for one volume.

    The function intentionally accepts no target, label or corruption metadata:
    inference uses only image/embedding/source-state/evidence-cache inputs.
    Segmentation probabilities are neither required nor modified.
    """

    if images.ndim != 5:
        raise ValueError(f"Expected [M,1,D,H,W], got {tuple(images.shape)}")
    if lattice_masks.ndim == 3:
        if lattice_masks.shape[0] != 1:
            raise ValueError("lattice_masks must describe one volume")
        masks = lattice_masks[0]
    elif lattice_masks.ndim == 2:
        masks = lattice_masks
    else:
        raise ValueError("lattice_masks must have shape [4,M] or [1,4,M]")
    if masks.shape != (4, images.shape[0]):
        raise ValueError("lattice_masks must have shape [4,M] matching images")

    images, _crop_slices = _pad_to_patch(images, patch_size)
    spatial = images.shape[-3:]
    starts = [
        _scan_starts(int(length), int(patch), overlap)
        for length, patch in zip(spatial, patch_size)
    ]
    ids = modality_ids[None].to(device)
    masks_batch = masks[None].to(device=device, dtype=torch.bool)
    add_i = (
        None if lattice_add_i is None else torch.as_tensor(lattice_add_i, device=device)
    )
    add_j = (
        None if lattice_add_j is None else torch.as_tensor(lattice_add_j, device=device)
    )
    model.eval()
    autocast_enabled = amp and device.type == "cuda"
    autocast_dtype = resolve_amp_dtype(amp_dtype, device)
    total = torch.zeros(4, 3, dtype=torch.float32, device=device)
    weight = 0.0

    patch_weight = float(gaussian_importance_map(patch_size).mean().item())
    for z, y, x in product(*starts):
        patch = images[
            :, :, z : z + patch_size[0], y : y + patch_size[1], x : x + patch_size[2]
        ][None].to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_enabled,
        ):
            if not hasattr(model, "forward_signed_impact"):
                raise RuntimeError("model does not expose conditional signed impact")
            impact = model.forward_signed_impact(patch, ids, masks_batch, add_i, add_j)[
                0
            ].float()
        if not bool(torch.isfinite(impact).all().item()):
            raise RuntimeError("Non-finite signed impact detected during inference")
        total += impact * patch_weight
        weight += patch_weight
        del impact, patch
    return (total / max(weight, 1e-8)).cpu()


def enforce_nested_regions(
    probability: np.ndarray,
    threshold: float | Sequence[float] = 0.5,
) -> np.ndarray:
    wt_threshold, tc_threshold, et_threshold = validate_region_thresholds(threshold)
    wt = probability[0] >= wt_threshold
    tc = np.logical_or(probability[1] >= tc_threshold, probability[2] >= et_threshold)
    wt = np.logical_or(wt, tc)
    et = probability[2] >= et_threshold
    return np.stack((wt, tc, et), axis=0)


def regions_to_brats_label(regions: np.ndarray) -> np.ndarray:
    wt, tc, et = regions.astype(bool)
    label = np.zeros(wt.shape, dtype=np.int16)
    label[wt] = 2
    label[tc] = 1
    label[et] = 4
    return label


def save_brats_prediction(
    probability: np.ndarray,
    case: FullCase,
    path: str | Path,
    threshold: float | Sequence[float] = 0.5,
) -> None:
    regions = enforce_nested_regions(probability, threshold)
    label_zyx = regions_to_brats_label(regions)
    label_zyx = restore_case_spatial(label_zyx, case)
    label_xyz = np.transpose(label_zyx, (2, 1, 0))
    header = case.header.copy()
    header.set_data_dtype(np.int16)

    output = nib.Nifti1Image(label_xyz.astype(np.int16), affine=None, header=header)
    output.set_sform(case.affine, code=2, update_affine=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(output, str(path))
