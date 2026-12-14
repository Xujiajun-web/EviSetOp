from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import torch
from torch.nn import functional as F

from .calibration import calibration_metrics, case_region_correctness_target


def soft_dice_loss(
    logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    """Region-averaged soft Dice loss with FP32 reductions."""

    logits = logits.float()
    target = target.float()
    probability = torch.sigmoid(logits)
    reduce_dims = (0, 2, 3, 4)
    intersection = (probability * target).sum(dim=reduce_dims)
    denominator = probability.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def per_sample_region_risk(
    logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    """Return Dice+BCE risk with shape ``[B,Q,R]``."""

    risk, _, _, _ = _per_sample_region_risk_components(logits, target, eps)
    return risk


def observed_model_risk_gain_from_risk(
    risk: torch.Tensor,
    target_clip: float | None = None,
    *,
    clip: float | None = None,
) -> torch.Tensor:
    """Build the four directed lattice gains from ``risk [B,4,3]``.

    The returned target is always detached.  Its sign is meaningful only as a
    model-risk difference for the sampled lattice context; it is not an
    absolute causal value of a modality.
    """

    if clip is not None:
        if target_clip is not None and float(target_clip) != float(clip):
            raise ValueError("Pass only one of target_clip and clip")
        target_clip = clip
    if risk.ndim != 3 or risk.shape[1] != 4 or risk.shape[2] != 3:
        raise ValueError("risk must have shape [B,4,3]")
    gain = torch.stack(
        (
            risk[:, 0] - risk[:, 1],
            risk[:, 0] - risk[:, 2],
            risk[:, 1] - risk[:, 3],
            risk[:, 2] - risk[:, 3],
        ),
        dim=1,
    ).detach()
    if target_clip is not None:
        if target_clip <= 0:
            raise ValueError("target_clip must be positive when provided")

        gain = gain.clamp(min=-float(target_clip), max=float(target_clip))
    return gain


def lattice_risk_and_observed_gain(
    logits: torch.Tensor,
    target: torch.Tensor,
    target_clip: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(risk [B,4,3], detached gain [B,4,3])`` in one risk pass."""

    if logits.ndim != 6 or logits.shape[1:3] != (4, 3):
        raise ValueError("lattice logits must have shape [B,4,3,D,H,W]")
    expanded_target = target[:, None].expand(
        target.shape[0], logits.shape[1], *target.shape[1:]
    )
    risk = per_sample_region_risk(logits, expanded_target)
    return risk, observed_model_risk_gain_from_risk(risk, target_clip)


def observed_model_risk_gain(
    logits: torch.Tensor,
    target: torch.Tensor,
    target_clip: float | None = None,
    *,
    clip: float | None = None,
) -> torch.Tensor:
    """Return only the detached four-edge target for public callers."""

    if clip is not None:
        if target_clip is not None and float(target_clip) != float(clip):
            raise ValueError("Pass only one of target_clip and clip")
        target_clip = clip
    _, gain = lattice_risk_and_observed_gain(logits, target, target_clip)
    return gain


def compute_observed_model_risk_gain(
    logits_or_risk: torch.Tensor,
    target: torch.Tensor | None = None,
    target_clip: float | None = None,
    *,
    clip: float | None = None,
) -> torch.Tensor:
    """Build the detached target from either risk or lattice logits.

    Passing ``risk [B,4,3]`` needs no target.  Passing lattice logits requires
    the segmentation target and performs exactly one per-sample risk pass.
    """

    if target is None:
        return observed_model_risk_gain_from_risk(
            logits_or_risk, target_clip, clip=clip
        )
    return observed_model_risk_gain(logits_or_risk, target, target_clip, clip=clip)


def observed_conditional_synergy_from_risk(
    risk: torch.Tensor,
    target_clip: float | None = None,
) -> torch.Tensor:
    """Return detached model-behaviour synergy ``[B,3]``.

    The four vertices must be ordered as ``S, S+i, S+j, S+i+j``.  This is a
    conditional risk-difference diagnostic of the whole model, not an
    absolute/causal quantity and not a claim that pair atoms are its sole
    source.
    """

    if risk.ndim != 3 or risk.shape[1:] != (4, 3):
        raise ValueError("risk must have shape [B,4,3]")
    synergy = (risk[:, 1] + risk[:, 2] - risk[:, 0] - risk[:, 3]).detach()
    if target_clip is not None:
        if target_clip <= 0:
            raise ValueError("target_clip must be positive when provided")
        synergy = synergy.clamp(-float(target_clip), float(target_clip))
    return synergy


def observed_conditional_synergy(
    logits: torch.Tensor,
    target: torch.Tensor,
    target_clip: float | None = None,
) -> torch.Tensor:
    """Compute the detached conditional synergy target from lattice logits."""

    if logits.ndim != 6 or logits.shape[1:3] != (4, 3):
        raise ValueError("lattice logits must have shape [B,4,3,D,H,W]")
    expanded_target = target[:, None].expand(
        target.shape[0], logits.shape[1], *target.shape[1:]
    )
    risk = per_sample_region_risk(logits, expanded_target)
    return observed_conditional_synergy_from_risk(risk, target_clip)


def compute_observed_conditional_synergy(
    logits_or_risk: torch.Tensor,
    target: torch.Tensor | None = None,
    target_clip: float | None = None,
) -> torch.Tensor:
    """Build observed conditional synergy from risk or lattice logits."""

    if target is None:
        return observed_conditional_synergy_from_risk(logits_or_risk, target_clip)
    return observed_conditional_synergy(logits_or_risk, target, target_clip)


def predicted_conditional_synergy_paths(
    signed_impact: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(via_j, via_i)`` from edges ``i|S,j|S,j|S+i,i|S+j``."""

    if signed_impact.ndim != 3 or signed_impact.shape[1:] != (4, 3):
        raise ValueError("signed_impact must have shape [B,4,3]")
    via_j = signed_impact[:, 2] - signed_impact[:, 1]
    via_i = signed_impact[:, 3] - signed_impact[:, 0]
    return via_j, via_i


def predicted_conditional_synergy_from_signed_impact(
    signed_impact: torch.Tensor,
) -> torch.Tensor:
    """Average the two exchange-symmetric conditional synergy paths."""

    via_j, via_i = predicted_conditional_synergy_paths(signed_impact)
    return 0.5 * (via_j + via_i)


def pair_synergy_calibration_loss(
    signed_impact: torch.Tensor,
    observed_synergy: torch.Tensor,
) -> torch.Tensor:
    """Align both signed-impact paths to one detached observed target."""

    via_j, via_i = predicted_conditional_synergy_paths(signed_impact)
    if observed_synergy.shape != via_j.shape:
        raise ValueError("observed_synergy must have shape [B,3]")
    target = observed_synergy.detach().float()
    return 0.5 * (
        F.smooth_l1_loss(via_j.float(), target)
        + F.smooth_l1_loss(via_i.float(), target)
    )


predicted_conditional_synergy = predicted_conditional_synergy_from_signed_impact
pair_synergy_loss = pair_synergy_calibration_loss


def signed_impact_calibration_loss(
    predicted_gain: torch.Tensor,
    observed_gain: torch.Tensor,
) -> torch.Tensor:
    """Smooth-L1 calibration objective for two ``[B,4,3]`` tensors."""

    if predicted_gain.ndim != 3 or predicted_gain.shape[1:] != (4, 3):
        raise ValueError("predicted_gain must have shape [B,4,3]")
    if observed_gain.shape != predicted_gain.shape:
        raise ValueError("observed_gain must match predicted_gain shape")
    return F.smooth_l1_loss(predicted_gain.float(), observed_gain.detach().float())


utility_calibration_loss = signed_impact_calibration_loss


def _per_sample_region_risk_components(
    logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute risk and its reusable components without duplicate voxel work."""

    logits = logits.float()
    target = target.float().expand_as(logits)
    probability = torch.sigmoid(logits)
    spatial = tuple(range(3, logits.ndim))
    intersection = (probability * target).sum(dim=spatial)
    denominator = probability.sum(dim=spatial) + target.sum(dim=spatial)
    dice = 1.0 - (2.0 * intersection + eps) / (denominator + eps)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(
        dim=spatial
    )
    return dice + bce, dice, bce, probability


def _auxiliary_dice_bce_loss(
    auxiliary: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Apply the existing Dice+BCE auxiliary objective at one scale."""

    leading_shape = auxiliary.shape[:-4]
    regions = auxiliary.shape[-4]
    resized_target = F.interpolate(
        target.float(), size=auxiliary.shape[-3:], mode="nearest"
    )
    expanded_target = resized_target.reshape(
        target.shape[0],
        *((1,) * (len(leading_shape) - 1)),
        regions,
        *auxiliary.shape[-3:],
    ).expand_as(auxiliary)
    flat_aux = auxiliary.reshape(-1, regions, *auxiliary.shape[-3:])
    flat_target = expanded_target.reshape_as(flat_aux)
    return soft_dice_loss(flat_aux, flat_target) + F.binary_cross_entropy_with_logits(
        flat_aux.float(), flat_target.float()
    )


def acquisition_quality_loss(
    predictions: Mapping[int, torch.Tensor],
    scalar_target: torch.Tensor,
    corruption_present: torch.Tensor,
    map_target: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    clean_corrupt_balance: bool = True,
) -> dict[str, torch.Tensor]:
    """Supervise synthetic acquisition quality only inside valid brain tissue."""

    if not predictions:
        zero = scalar_target.new_zeros(())
        return {
            key: zero
            for key in (
                "loss",
                "predicted_clean_mean",
                "predicted_corrupted_mean",
                "target_mean",
                "correlation",
            )
        }
    terms: list[torch.Tensor] = []
    logged_prediction: torch.Tensor | None = None
    for prediction in predictions.values():
        prediction = prediction.float()
        if prediction.ndim != 6 or prediction.shape[:3] != (*scalar_target.shape, 1):
            raise ValueError("quality prediction must have shape [B,M,1,D,H,W]")
        batch, modalities = scalar_target.shape
        if map_target is None:
            target = scalar_target[:, :, None, None, None, None].expand_as(prediction)
            mask = torch.ones_like(prediction, dtype=torch.bool)
        else:
            flat_target = map_target.float().reshape(
                batch * modalities, 1, *map_target.shape[-3:]
            )
            target = F.interpolate(
                flat_target,
                size=prediction.shape[-3:],
                mode="trilinear",
                align_corners=False,
            ).reshape_as(prediction)
            if valid_mask is None:
                raise ValueError("valid_mask is required with a spatial quality target")
            flat_valid = valid_mask.float().reshape(
                batch * modalities, 1, *valid_mask.shape[-3:]
            )
            mask = F.interpolate(flat_valid, size=prediction.shape[-3:], mode="nearest")
            mask = mask.reshape_as(prediction) > 0.5
        element = F.smooth_l1_loss(prediction, target, reduction="none")
        weights = torch.ones_like(element)
        if clean_corrupt_balance:
            corrupted = corruption_present.bool()
            clean = ~corrupted
            if bool(clean.any()) and bool(corrupted.any()):
                corrupt_voxels = mask & corrupted[:, :, None, None, None, None]
                clean_voxels = mask & clean[:, :, None, None, None, None]
                clean_count = clean_voxels.sum().clamp_min(1).float()
                corrupt_count = corrupt_voxels.sum().clamp_min(1).float()
                total = (clean_count + corrupt_count).detach()
                weights = torch.where(
                    corrupted[:, :, None, None, None, None],
                    0.5 * total / corrupt_count,
                    0.5 * total / clean_count,
                ).expand_as(element)
        effective = weights * mask
        terms.append((element * effective).sum() / effective.sum().clamp_min(1.0))
        if logged_prediction is None:
            denominator = mask.sum(dim=(-3, -2, -1)).clamp_min(1)
            logged_prediction = (prediction * mask).sum(dim=(-3, -2, -1)) / denominator
            logged_prediction = logged_prediction.squeeze(-1)
    assert logged_prediction is not None
    clean = ~corruption_present.bool()
    corrupted = corruption_present.bool()
    clean_mean = (
        logged_prediction[clean].mean()
        if bool(clean.any())
        else logged_prediction.new_zeros(())
    )
    corrupt_mean = (
        logged_prediction[corrupted].mean()
        if bool(corrupted.any())
        else logged_prediction.new_zeros(())
    )
    pred_flat = logged_prediction.flatten()
    target_flat = scalar_target.float().flatten()
    pred_centered = pred_flat - pred_flat.mean()
    target_centered = target_flat - target_flat.mean()
    denominator = torch.sqrt(
        pred_centered.square().sum() * target_centered.square().sum()
    )
    correlation = torch.where(
        denominator > 1e-8,
        (pred_centered * target_centered).sum() / denominator.clamp_min(1e-8),
        denominator.new_zeros(()),
    )
    return {
        "loss": torch.stack(terms).mean(),
        "predicted_clean_mean": clean_mean.detach(),
        "predicted_corrupted_mean": corrupt_mean.detach(),
        "target_mean": scalar_target.float().mean().detach(),
        "correlation": correlation.detach(),
    }


def compute_core_loss(
    output: dict[str, Any],
    target: torch.Tensor,
    region_slot_weight: float = 0.05,
    unary_aux_weight: float = 0.0,
    utility_calibration_loss_weight: float = 0.0,
    utility_target_clip: float | None = None,
    utility_loss_warmup_epochs: int = 0,
    epoch: int = 0,
    *,
    signed_impact_loss_weight: float | None = None,
    pair_synergy_loss_weight: float = 0.0,
    pair_synergy_target_clip: float | None = None,
    pair_synergy_warmup_epochs: int = 0,
    quality_loss_weight: float = 0.0,
    acquisition_quality_scalar_target: torch.Tensor | None = None,
    corruption_present: torch.Tensor | None = None,
    acquisition_quality_map_target: torch.Tensor | None = None,
    quality_valid_mask: torch.Tensor | None = None,
    quality_clean_corrupt_balance: bool = True,
    calibration_loss_weight: float = 0.0,
    brain_mask: torch.Tensor | None = None,
    calibration_num_bins: int = 15,
) -> dict[str, torch.Tensor]:
    """Subset segmentation plus optional unary and signed-impact supervision.

    ``utility_calibration_loss_weight`` is retained as the public experiment
    name for the signed-impact calibration objective.  The observed target is
    derived from the already-computed per-sample risk tensor, so sigmoid/Dice/
    BCE work is not repeated.
    """

    if signed_impact_loss_weight is not None:
        if utility_calibration_loss_weight not in (0.0, signed_impact_loss_weight):
            raise ValueError(
                "Pass only one of utility_calibration_loss_weight and "
                "signed_impact_loss_weight"
            )
        utility_calibration_loss_weight = float(signed_impact_loss_weight)
    if region_slot_weight < 0 or unary_aux_weight < 0:
        raise ValueError("auxiliary loss weights must be non-negative")
    if utility_calibration_loss_weight < 0:
        raise ValueError("utility_calibration_loss_weight must be non-negative")
    if utility_loss_warmup_epochs < 0:
        raise ValueError("utility_loss_warmup_epochs must be non-negative")
    if pair_synergy_loss_weight < 0:
        raise ValueError("pair_synergy_loss_weight must be non-negative")
    if pair_synergy_warmup_epochs < 0:
        raise ValueError("pair_synergy_warmup_epochs must be non-negative")
    if quality_loss_weight < 0:
        raise ValueError("quality_loss_weight must be non-negative")
    if calibration_loss_weight < 0:
        raise ValueError("calibration_loss_weight must be non-negative")

    logits = output["lattice_logits"]
    expanded_target = target[:, None].expand(
        target.shape[0], logits.shape[1], *target.shape[1:]
    )
    risks, _, per_sample_bce, probability = _per_sample_region_risk_components(
        logits, expanded_target
    )
    segmentation = risks.mean()

    with torch.no_grad():
        detached_probability = probability.detach()
        detached_target = expanded_target.detach().float()
        reduce_dims = (0, 1, 3, 4, 5)
        intersection = (detached_probability * detached_target).sum(dim=reduce_dims)
        denominator = detached_probability.sum(dim=reduce_dims) + detached_target.sum(
            dim=reduce_dims
        )
        dice = 1.0 - ((2.0 * intersection + 1e-5) / (denominator + 1e-5)).mean()
        bce = per_sample_bce.detach().mean()

    region_terms = []
    for auxiliary in output["region_aux_logits"].values():
        region_terms.append(_auxiliary_dice_bce_loss(auxiliary, target))
    region = torch.stack(region_terms).mean() if region_terms else logits.new_zeros(())
    unary_terms = [
        _auxiliary_dice_bce_loss(auxiliary, target)
        for auxiliary in output.get("unary_aux_logits", {}).values()
    ]
    unary = torch.stack(unary_terms).mean() if unary_terms else logits.new_zeros(())

    predicted_gain = output.get("signed_impact")
    observed_gain = (
        observed_model_risk_gain_from_risk(risks, utility_target_clip)
        if risks.ndim == 3 and risks.shape[1:] == (4, 3)
        else logits.new_zeros((logits.shape[0], 4, 3)).detach()
    )
    if predicted_gain is not None:
        if not isinstance(predicted_gain, torch.Tensor):
            raise TypeError("output['signed_impact'] must be a tensor")
        if predicted_gain.shape != (logits.shape[0], 4, 3):
            raise ValueError("signed_impact must have shape [B,4,3]")
        if logits.shape[1:3] != (4, 3):
            raise ValueError(
                "signed impact calibration requires four lattice logits with three regions"
            )
        signed_impact_loss = signed_impact_calibration_loss(
            predicted_gain, observed_gain
        )
        predicted_gain_mean = predicted_gain.detach().float().mean()
        observed_gain_mean = observed_gain.float().mean()
    else:
        signed_impact_loss = logits.new_zeros(())
        predicted_gain_mean = logits.new_zeros(())
        observed_gain_mean = observed_gain.float().mean()

    pair_synergy_enabled = (
        pair_synergy_loss_weight > 0 or "predicted_conditional_synergy" in output
    )
    observed_synergy = (
        observed_conditional_synergy_from_risk(risks, pair_synergy_target_clip)
        if pair_synergy_enabled and risks.ndim == 3 and risks.shape[1:] == (4, 3)
        else logits.new_zeros((logits.shape[0], 3)).detach()
    )
    if pair_synergy_enabled and predicted_gain is not None:
        via_j, via_i = predicted_conditional_synergy_paths(predicted_gain)
        predicted_synergy = 0.5 * (via_j + via_i)
        exposed_synergy = output.get("predicted_conditional_synergy")
        if exposed_synergy is not None:
            if not isinstance(exposed_synergy, torch.Tensor):
                raise TypeError(
                    "output['predicted_conditional_synergy'] must be a tensor"
                )
            if exposed_synergy.shape != predicted_synergy.shape:
                raise ValueError("predicted_conditional_synergy must have shape [B,3]")
        pair_synergy_loss = pair_synergy_calibration_loss(
            predicted_gain, observed_synergy
        )
        pair_synergy_path_gap = (via_j.detach() - via_i.detach()).abs().mean()
        predicted_synergy_mean = predicted_synergy.detach().float().mean()
        observed_synergy_mean = observed_synergy.float().mean()
    else:
        predicted_synergy = logits.new_zeros((logits.shape[0], 3))
        pair_synergy_loss = logits.new_zeros(())
        pair_synergy_path_gap = logits.new_zeros(())
        predicted_synergy_mean = logits.new_zeros(())
        observed_synergy_mean = observed_synergy.float().mean()

    if utility_loss_warmup_epochs:
        warmup_factor = min(
            1.0,
            max(0.0, float(epoch)) / float(utility_loss_warmup_epochs),
        )
    else:
        warmup_factor = 1.0
    effective_utility_weight = utility_calibration_loss_weight * warmup_factor
    if pair_synergy_warmup_epochs:
        pair_warmup_factor = min(
            1.0,
            max(0.0, float(epoch)) / float(pair_synergy_warmup_epochs),
        )
    else:
        pair_warmup_factor = 1.0
    effective_pair_synergy_weight = pair_synergy_loss_weight * pair_warmup_factor
    quality_predictions = output.get("quality_predictions", {})
    if quality_predictions:
        if acquisition_quality_scalar_target is None or corruption_present is None:
            raise ValueError("quality predictions require structured quality targets")
        quality = acquisition_quality_loss(
            quality_predictions,
            acquisition_quality_scalar_target,
            corruption_present,
            acquisition_quality_map_target,
            quality_valid_mask,
            quality_clean_corrupt_balance,
        )
    else:
        if quality_loss_weight > 0:
            raise ValueError(
                "quality_loss_weight>0 but output has no quality predictions"
            )
        zero = logits.new_zeros(())
        quality = {
            key: zero
            for key in (
                "loss",
                "predicted_clean_mean",
                "predicted_corrupted_mean",
                "target_mean",
                "correlation",
            )
        }
    confidence = output.get("confidence")
    if confidence is not None:
        if brain_mask is None:
            raise ValueError("confidence calibration requires a brain_mask")
        if confidence.shape != (logits.shape[0], logits.shape[1], logits.shape[2]):
            raise ValueError("confidence must have shape [B,Q,R]")
        correctness_target = case_region_correctness_target(
            probability, target, brain_mask
        )
        bounded_confidence = confidence.float().clamp(1e-6, 1.0 - 1e-6)
        calibration_loss = -(
            correctness_target * bounded_confidence.log()
            + (1.0 - correctness_target) * torch.log1p(-bounded_confidence)
        ).mean()
        calibration = calibration_metrics(
            confidence, correctness_target, calibration_num_bins
        )
        confidence_mean = confidence.detach().float().mean()
        confidence_std = confidence.detach().float().std(unbiased=False)
    else:
        if calibration_loss_weight > 0:
            raise ValueError("calibration_loss_weight>0 but output has no confidence")
        correctness_target = logits.new_zeros(
            (logits.shape[0], logits.shape[1], logits.shape[2])
        ).detach()
        calibration_loss = logits.new_zeros(())
        calibration = {
            key: logits.new_zeros(()) for key in ("brier", "nll", "ece", "aurc")
        }
        confidence_mean = logits.new_zeros(())
        confidence_std = logits.new_zeros(())
    if predicted_gain is None and utility_calibration_loss_weight > 0:
        warnings.warn(
            "utility calibration loss is enabled but output has no signed_impact head",
            UserWarning,
            stacklevel=2,
        )
    if predicted_gain is None and pair_synergy_loss_weight > 0:
        warnings.warn(
            "pair synergy loss is enabled but output has no signed_impact head",
            UserWarning,
            stacklevel=2,
        )
    total = (
        segmentation
        + region_slot_weight * region
        + unary_aux_weight * unary
        + effective_utility_weight * signed_impact_loss
        + effective_pair_synergy_weight * pair_synergy_loss
        + quality_loss_weight * quality["loss"]
        + calibration_loss_weight * calibration_loss
    )
    return {
        "total": total,
        "segmentation": segmentation.detach(),
        "dice_loss": dice.detach(),
        "bce": bce.detach(),
        "region_slot": region.detach(),
        "unary_aux": unary.detach(),
        "signed_impact_loss": signed_impact_loss.detach(),
        "predicted_gain_mean": predicted_gain_mean.detach(),
        "observed_gain_mean": observed_gain_mean.detach(),
        "predicted_observed_gain_pearson": logits.new_zeros(()),
        "observed_model_risk_gain": observed_gain,
        "pair_synergy_loss": pair_synergy_loss.detach(),
        "quality_loss": quality["loss"].detach(),
        "predicted_quality_clean_mean": quality["predicted_clean_mean"],
        "predicted_quality_corrupted_mean": quality["predicted_corrupted_mean"],
        "quality_target_mean": quality["target_mean"],
        "quality_target_correlation": quality["correlation"],
        "calibration_loss": calibration_loss.detach(),
        "confidence_mean": confidence_mean,
        "confidence_std": confidence_std,
        "calibration_ece": calibration["ece"].detach(),
        "calibration_brier": calibration["brier"].detach(),
        "calibration_nll": calibration["nll"].detach(),
        "calibration_aurc": calibration["aurc"].detach(),
        "calibration_correctness_target": correctness_target.detach(),
        "predicted_synergy_mean": predicted_synergy_mean.detach(),
        "observed_synergy_mean": observed_synergy_mean.detach(),
        "pair_synergy_path_gap": pair_synergy_path_gap.detach(),
        "predicted_observed_synergy_pearson": logits.new_zeros(()),
        "predicted_conditional_synergy": predicted_synergy.detach(),
        "observed_conditional_synergy": observed_synergy,
    }


__all__ = [
    "acquisition_quality_loss",
    "compute_core_loss",
    "compute_observed_conditional_synergy",
    "compute_observed_model_risk_gain",
    "lattice_risk_and_observed_gain",
    "observed_conditional_synergy",
    "observed_conditional_synergy_from_risk",
    "observed_model_risk_gain",
    "observed_model_risk_gain_from_risk",
    "pair_synergy_calibration_loss",
    "pair_synergy_loss",
    "per_sample_region_risk",
    "predicted_conditional_synergy",
    "predicted_conditional_synergy_from_signed_impact",
    "predicted_conditional_synergy_paths",
    "signed_impact_calibration_loss",
    "soft_dice_loss",
    "utility_calibration_loss",
]
