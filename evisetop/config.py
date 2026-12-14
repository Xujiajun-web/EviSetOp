from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VAL_MASK_SEED = 2026
VAL_MASKS_PER_CASE = 3


@dataclass
class ModelConfig:
    """Configuration for the single retained EviSetOp architecture."""

    modalities: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")
    num_regions: int = 3
    base_channels: int = 24
    embedding_dim: int = 32
    region_slots: int = 3
    pair_evidence_scale: float = 0.5
    pair_evidence_scales: tuple[int, ...] = (0, 1, 2, 3)
    pair_chunk_size: int = 2
    precision_floor: float = 1e-4
    encoder_blocks: tuple[int, ...] = (1, 2, 2, 2)
    bottleneck_blocks: int = 2
    bottleneck_channels: int = 128
    dropout: float = 0.0
    gradient_checkpointing: bool = False
    hierarchical_head: bool = True
    unary_functional_anchoring: bool = False

    signed_impact_head: bool = False
    impact_scales: tuple[int, ...] = (2, 3)
    impact_backprop_to_evidence: bool = False
    pair_synergy_calibration: bool = False

    quality_reliability_gate: bool = False
    spatial_reliability_gate: bool = True
    quality_gate_scales: tuple[int, ...] = (0, 1, 2, 3)
    quality_supervision_scales: tuple[int, ...] = (2, 3)

    precision_calibration: bool = False

    def __post_init__(self) -> None:
        if len(self.modalities) != 4:
            raise ValueError("The current evidence lattice expects four modalities")
        if self.region_slots != self.num_regions:
            raise ValueError("region_slots must equal num_regions")
        if self.pair_evidence_scale < 0:
            raise ValueError("pair_evidence_scale must be non-negative")
        if self.precision_floor <= 0:
            raise ValueError("precision_floor must be positive")
        if any(scale < 0 or scale >= 4 for scale in self.pair_evidence_scales):
            raise ValueError("pair_evidence_scales contains an invalid scale")
        if len(set(self.pair_evidence_scales)) != len(self.pair_evidence_scales):
            raise ValueError("pair_evidence_scales must not contain duplicates")
        if self.pair_chunk_size < 1:
            raise ValueError("pair_chunk_size must be positive")
        if not self.impact_scales:
            raise ValueError("impact_scales must contain at least one scale")
        if any(scale not in (2, 3) for scale in self.impact_scales):
            raise ValueError(
                "impact_scales currently supports only encoder scales 2 and 3"
            )
        if len(set(self.impact_scales)) != len(self.impact_scales):
            raise ValueError("impact_scales must not contain duplicates")
        if self.pair_synergy_calibration and not self.signed_impact_head:
            raise ValueError(
                "pair_synergy_calibration=True requires signed_impact_head=True"
            )
        for name, scales in (
            ("quality_gate_scales", self.quality_gate_scales),
            ("quality_supervision_scales", self.quality_supervision_scales),
        ):
            if any(scale < 0 or scale >= 4 for scale in scales):
                raise ValueError(f"{name} contains an invalid scale")
            if len(set(scales)) != len(scales):
                raise ValueError(f"{name} must not contain duplicates")
        if self.quality_reliability_gate and not self.quality_gate_scales:
            raise ValueError(
                "quality_gate_scales cannot be empty when the gate is enabled"
            )
        if any(
            scale not in self.quality_gate_scales
            for scale in self.quality_supervision_scales
        ):
            raise ValueError("quality_supervision_scales must be gated scales")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ModelConfig:
        values = dict(values)
        retained = {field.name for field in cls.__dataclass_fields__.values()}
        values = {key: value for key, value in values.items() if key in retained}
        for key in (
            "modalities",
            "encoder_blocks",
            "pair_evidence_scales",
            "impact_scales",
            "quality_gate_scales",
            "quality_supervision_scales",
        ):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)


@dataclass
class ExperimentConfig:
    """Training configuration for the streamlined core model."""

    data_root: str = "DATA_NPY"
    output_dir: str = "runs/evisetop_core"
    seed: int = 2026
    device: str = "auto"
    patch_size: tuple[int, int, int] = (96, 96, 96)
    samples_per_case: int = 8
    cache_cases: int = 4
    foreground_probability: float = 0.7
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    log_every: int = 50
    num_workers: int = 2
    epochs: int = 150
    learning_rate: float = 2e-4
    weight_decay: float = 1e-5
    grad_clip: float = 12.0
    amp: bool = True
    amp_dtype: str = "auto"
    validate_every: int = 10

    validation_combinations: str = "fixed"
    val_mask_seed: int = VAL_MASK_SEED
    val_masks_per_case: int = VAL_MASKS_PER_CASE
    sliding_overlap: float = 0.5
    corruption_probability: float = 0.0
    corruption_types: tuple[str, ...] = (
        "gaussian_noise",
        "blur",
        "bias_field",
        "local_dropout",
        "slice_dropout",
        "contrast_degradation",
    )
    quality_loss_weight: float = 0.0
    quality_clean_corrupt_balance: bool = True
    calibration_loss_weight: float = 0.0
    calibration_precision_backprop: bool = False
    calibration_scales: tuple[int, ...] = (2, 3)
    calibration_num_bins: int = 15
    calibration_log_precision_max: float = 12.0
    region_slot_loss_weight: float = 0.05
    unary_aux_loss_weight: float = 0.0
    utility_calibration_loss_weight: float = 0.0
    utility_target_clip: float | None = None
    utility_loss_warmup_epochs: int = 0
    pair_synergy_loss_weight: float = 0.0
    pair_synergy_target_clip: float | None = None
    pair_synergy_warmup_epochs: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self) -> None:
        if self.region_slot_loss_weight < 0:
            raise ValueError("region_slot_loss_weight must be non-negative")
        if self.unary_aux_loss_weight < 0:
            raise ValueError("unary_aux_loss_weight must be non-negative")
        if self.utility_calibration_loss_weight < 0:
            raise ValueError("utility_calibration_loss_weight must be non-negative")
        if self.utility_target_clip is not None and self.utility_target_clip <= 0:
            raise ValueError("utility_target_clip must be positive when provided")
        if self.utility_loss_warmup_epochs < 0:
            raise ValueError("utility_loss_warmup_epochs must be non-negative")
        if self.pair_synergy_loss_weight < 0:
            raise ValueError("pair_synergy_loss_weight must be non-negative")
        if (
            self.pair_synergy_target_clip is not None
            and self.pair_synergy_target_clip <= 0
        ):
            raise ValueError("pair_synergy_target_clip must be positive when provided")
        if self.pair_synergy_warmup_epochs < 0:
            raise ValueError("pair_synergy_warmup_epochs must be non-negative")
        if (
            self.pair_synergy_loss_weight > 0
            and not self.model.pair_synergy_calibration
        ):
            raise ValueError(
                "pair_synergy_loss_weight>0 requires pair_synergy_calibration=True"
            )
        if not 0 <= self.corruption_probability <= 1:
            raise ValueError("corruption_probability must be in [0,1]")
        if self.quality_loss_weight < 0:
            raise ValueError("quality_loss_weight must be non-negative")
        from .corruptions import CORRUPTION_TYPES

        if not self.corruption_types or any(
            name not in CORRUPTION_TYPES for name in self.corruption_types
        ):
            raise ValueError("corruption_types contains an unsupported type")
        if self.quality_loss_weight > 0 and not self.model.quality_reliability_gate:
            raise ValueError(
                "quality_loss_weight>0 requires quality_reliability_gate=True"
            )
        if self.calibration_loss_weight < 0:
            raise ValueError("calibration_loss_weight must be non-negative")
        if self.calibration_loss_weight > 0 and not self.model.precision_calibration:
            raise ValueError(
                "calibration_loss_weight>0 requires precision_calibration=True"
            )
        if not self.calibration_scales or any(
            scale not in (2, 3) for scale in self.calibration_scales
        ):
            raise ValueError("calibration_scales supports only scales 2 and 3")
        if len(set(self.calibration_scales)) != len(self.calibration_scales):
            raise ValueError("calibration_scales must not contain duplicates")
        if self.calibration_num_bins < 1:
            raise ValueError("calibration_num_bins must be positive")
        if self.calibration_log_precision_max <= 0:
            raise ValueError("calibration_log_precision_max must be positive")
        if self.validation_combinations not in {"fixed", "all", "full"}:
            raise ValueError("validation_combinations must be fixed, all or full")
        if self.val_masks_per_case < 3:
            raise ValueError(
                "val_masks_per_case must be at least 3 for stratified validation"
            )
        if (
            self.model.signed_impact_head
            and self.utility_calibration_loss_weight == 0
            and self.pair_synergy_loss_weight == 0
        ):
            warnings.warn(
                "signed_impact_head is enabled but both calibration loss weights are "
                "zero; signed impact and pair synergy are uncalibrated and should not "
                "be treated as valid diagnostics",
                UserWarning,
                stacklevel=2,
            )
        if self.model.precision_calibration and self.calibration_loss_weight == 0:
            warnings.warn(
                "precision_calibration is enabled but calibration_loss_weight is zero; "
                "confidence is uncalibrated until the head is trained",
                UserWarning,
                stacklevel=2,
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ExperimentConfig:
        values = dict(values)
        retained = {field.name for field in cls.__dataclass_fields__.values()}
        values = {key: value for key, value in values.items() if key in retained}
        values["patch_size"] = tuple(values.get("patch_size", (96, 96, 96)))
        values["corruption_types"] = tuple(
            values.get(
                "corruption_types",
                (
                    "gaussian_noise",
                    "blur",
                    "bias_field",
                    "local_dropout",
                    "slice_dropout",
                    "contrast_degradation",
                ),
            )
        )
        values["calibration_scales"] = tuple(values.get("calibration_scales", (2, 3)))
        values["model"] = ModelConfig.from_dict(values.get("model", {}))
        return cls(**values)
