from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ValidationMasks = dict[str, list[list[int]]]


def validation_masks_fingerprint(masks: ValidationMasks) -> str:
    """Return a stable identifier for checkpoint/protocol compatibility checks."""

    canonical = json.dumps(
        masks, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _mask_strata(num_modalities: int) -> tuple[list[list[int]], ...]:
    """Return single, double and high-cardinality modality-mask strata."""

    if num_modalities != 4:
        raise ValueError("Fixed stratified validation currently expects 4 modalities")
    strata: list[list[list[int]]] = [[], [], []]
    for encoded in range(1, 1 << num_modalities):
        mask = [(encoded >> index) & 1 for index in range(num_modalities)]
        cardinality = sum(mask)
        stratum_index = 0 if cardinality == 1 else 1 if cardinality == 2 else 2
        strata[stratum_index].append(mask)
    return tuple(strata)


def _balanced_sequence(
    candidates: Sequence[list[int]],
    count: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Sample a reproducible sequence whose candidate counts differ by at most one."""

    quotient, remainder = divmod(count, len(candidates))
    sequence = [list(mask) for mask in candidates for _ in range(quotient)]
    remainder_indices = rng.permutation(len(candidates))[:remainder]
    sequence.extend(list(candidates[int(index)]) for index in remainder_indices)
    if sequence:
        order = rng.permutation(len(sequence))
        sequence = [sequence[int(index)] for index in order]
    return sequence


def generate_fixed_validation_masks(
    case_ids: Sequence[str],
    *,
    num_modalities: int,
    seed: int,
    masks_per_case: int,
) -> ValidationMasks:
    """Generate deterministic masks, balanced independently within each stratum."""

    if masks_per_case < 3:
        raise ValueError("masks_per_case must be at least 3")
    ordered_case_ids = sorted(str(case_id) for case_id in case_ids)
    if len(ordered_case_ids) != len(set(ordered_case_ids)):
        raise ValueError("Validation case IDs must be unique")

    strata = _mask_strata(num_modalities)
    rng = np.random.default_rng(seed)

    slot_strata = [slot % len(strata) for slot in range(masks_per_case)]
    assignments: list[list[list[int]]] = []
    for slot, stratum_index in enumerate(slot_strata):
        assignments.append(
            _balanced_sequence(strata[stratum_index], len(ordered_case_ids), rng)
        )

    return {
        case_id: [list(assignments[slot][case_index]) for slot in range(masks_per_case)]
        for case_index, case_id in enumerate(ordered_case_ids)
    }


def validate_fixed_validation_masks(
    masks: object,
    case_ids: Sequence[str],
    *,
    num_modalities: int,
    masks_per_case: int,
) -> ValidationMasks:
    """Validate a persisted protocol before it is used for model selection."""

    if not isinstance(masks, dict):
        raise TypeError("val_fixed_masks.json must contain a JSON object")
    expected_ids = {str(case_id) for case_id in case_ids}
    actual_ids = {str(case_id) for case_id in masks}
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise ValueError(
            "Validation cases do not match val_fixed_masks.json: "
            f"missing={missing}, extra={extra}"
        )

    validated: ValidationMasks = {}
    for case_id in sorted(expected_ids):
        case_masks = masks[case_id]
        if not isinstance(case_masks, list) or len(case_masks) != masks_per_case:
            raise ValueError(
                f"{case_id} must have exactly {masks_per_case} validation masks"
            )
        validated_case_masks: list[list[int]] = []
        for slot, raw_mask in enumerate(case_masks):
            if (
                not isinstance(raw_mask, list)
                or len(raw_mask) != num_modalities
                or any(value not in (0, 1) for value in raw_mask)
            ):
                raise ValueError(
                    f"Invalid validation mask for {case_id} at slot {slot}: {raw_mask}"
                )
            mask = [int(value) for value in raw_mask]
            cardinality = sum(mask)
            expected_stratum = slot % 3
            valid_cardinality = (
                cardinality == 1
                if expected_stratum == 0
                else cardinality == 2
                if expected_stratum == 1
                else cardinality in (3, 4)
            )
            if not valid_cardinality:
                raise ValueError(
                    f"Validation mask for {case_id} at slot {slot} is in the wrong "
                    f"stratum: {mask}"
                )
            validated_case_masks.append(mask)
        validated[case_id] = validated_case_masks
    return validated


def load_or_create_fixed_validation_masks(
    path: str | Path,
    case_ids: Sequence[str],
    *,
    num_modalities: int,
    seed: int,
    masks_per_case: int,
) -> tuple[ValidationMasks, bool]:
    """Load an existing protocol, or generate and persist it exactly once."""

    path = Path(path)
    if path.is_file():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return (
            validate_fixed_validation_masks(
                loaded,
                case_ids,
                num_modalities=num_modalities,
                masks_per_case=masks_per_case,
            ),
            False,
        )

    generated = generate_fixed_validation_masks(
        case_ids,
        num_modalities=num_modalities,
        seed=seed,
        masks_per_case=masks_per_case,
    )
    generated = validate_fixed_validation_masks(
        generated,
        case_ids,
        num_modalities=num_modalities,
        masks_per_case=masks_per_case,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(generated, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return generated, True
