from __future__ import annotations

import torch


def _select(
    confidence: torch.Tensor,
    correctness: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    confidence = confidence.detach().float()
    correctness = correctness.detach().float()
    if confidence.shape != correctness.shape:
        raise ValueError("confidence and correctness must have identical shapes")
    valid = torch.isfinite(confidence) & torch.isfinite(correctness)
    if mask is not None:
        valid &= mask.to(device=valid.device, dtype=torch.bool).expand_as(valid)
    confidence = confidence[valid].clamp(0.0, 1.0)
    correctness = correctness[valid].clamp(0.0, 1.0)
    if confidence.numel() == 0:
        raise ValueError("calibration metric has no valid elements")
    return confidence, correctness


def brier_score(
    confidence: torch.Tensor,
    correctness: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    confidence, correctness = _select(confidence, correctness, mask)
    return (confidence - correctness).square().mean()


def confidence_nll(
    confidence: torch.Tensor,
    correctness: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    confidence, correctness = _select(confidence, correctness, mask)
    confidence = confidence.clamp(eps, 1.0 - eps)
    return -(
        correctness * confidence.log() + (1.0 - correctness) * torch.log1p(-confidence)
    ).mean()


def expected_calibration_error(
    confidence: torch.Tensor,
    correctness: torch.Tensor,
    num_bins: int = 15,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if num_bins < 1:
        raise ValueError("num_bins must be positive")
    confidence, correctness = _select(confidence, correctness, mask)
    indices = torch.clamp((confidence * num_bins).long(), max=num_bins - 1)
    ece = confidence.new_zeros(())
    for index in range(num_bins):
        selected = indices == index
        if bool(selected.any()):
            fraction = selected.float().mean()
            ece = (
                ece
                + fraction
                * (correctness[selected].mean() - confidence[selected].mean()).abs()
            )
    return ece


def selective_risk_curve(
    confidence: torch.Tensor,
    correctness: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return coverage and risk when retaining samples by descending confidence."""

    confidence, correctness = _select(confidence, correctness, mask)
    order = torch.argsort(confidence, descending=True, stable=True)
    error = 1.0 - correctness[order]
    count = torch.arange(1, error.numel() + 1, device=error.device, dtype=error.dtype)
    return count / float(error.numel()), error.cumsum(0) / count


def area_under_risk_coverage_curve(
    confidence: torch.Tensor,
    correctness: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    _, risk = selective_risk_curve(confidence, correctness, mask)

    return risk.mean()


def calibration_metrics(
    confidence: torch.Tensor,
    correctness: torch.Tensor,
    num_bins: int = 15,
    mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    return {
        "brier": brier_score(confidence, correctness, mask),
        "nll": confidence_nll(confidence, correctness, mask),
        "ece": expected_calibration_error(confidence, correctness, num_bins, mask),
        "aurc": area_under_risk_coverage_curve(confidence, correctness, mask),
    }


def case_region_correctness_target(
    probabilities: torch.Tensor,
    target: torch.Tensor,
    brain_mask: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Detached mean decision correctness for every case/query/region.

    ``probabilities`` is ``[B,Q,R,D,H,W]``, target is ``[B,R,D,H,W]`` and
    brain_mask is ``[B,1,D,H,W]``. Ground truth is consumed only here, never by
    the model forward path.
    """

    if probabilities.ndim != 6 or target.ndim != 5 or brain_mask.ndim != 5:
        raise ValueError("invalid probability/target/brain-mask dimensions")
    with torch.no_grad():
        truth = target[:, None].bool().expand_as(probabilities)
        correct = (probabilities.detach() >= threshold) == truth
        mask = (
            brain_mask[:, None]
            .bool()
            .expand(
                probabilities.shape[0],
                probabilities.shape[1],
                probabilities.shape[2],
                *probabilities.shape[-3:],
            )
        )
        denominator = mask.sum(dim=(-3, -2, -1)).clamp_min(1)

        numerator = (correct & mask).sum(dim=(-3, -2, -1))
        return numerator.float() / denominator


def brain_voxel_calibration_inputs(
    confidence: torch.Tensor,
    probabilities: torch.Tensor,
    target: torch.Tensor,
    brain_mask: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Broadcast case-region confidence for optional brain-voxel reporting."""

    with torch.no_grad():
        correctness = (
            (probabilities.detach() >= threshold)
            == target[:, None].bool().expand_as(probabilities)
        ).float()
        expanded_confidence = confidence[..., None, None, None].expand_as(probabilities)
        mask = brain_mask[:, None].bool().expand_as(probabilities)
    return expanded_confidence, correctness, mask


__all__ = [
    "area_under_risk_coverage_curve",
    "brain_voxel_calibration_inputs",
    "brier_score",
    "calibration_metrics",
    "case_region_correctness_target",
    "confidence_nll",
    "expected_calibration_error",
    "selective_risk_curve",
]
