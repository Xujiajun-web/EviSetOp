from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from evisetop.amp import AMP_DTYPES, resolve_amp_dtype
from evisetop.calibration import calibration_metrics, case_region_correctness_target
from evisetop.config import ExperimentConfig
from evisetop.data import (
    BraTSPatchDataset,
    CaseWindowSampler,
    assert_disjoint_case_ids,
    discover_cases,
    load_full_case,
    set_collate,
)
from evisetop.inference import (
    case_input,
    enforce_nested_regions,
    sliding_window_predict_subsets,
)
from evisetop.losses import compute_core_loss
from evisetop.model import EviSetOp
from evisetop.utils import (
    append_csv,
    atomic_torch_save,
    capture_rng_state,
    count_parameters,
    prepare_checkpoint_payload,
    resolve_device,
    restore_rng_state,
    set_determinism,
    validate_device_compatibility,
)
from evisetop.validation import (
    ValidationMasks,
    load_or_create_fixed_validation_masks,
    validation_masks_fingerprint,
)

VAL_FIXED_MASK_FILENAME = "val_fixed_masks.json"
BEST_SCORE_PROTOCOL = "fixed_stratified_masks_v1"


def _dice_score(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = prediction.astype(bool, copy=False)
    target = target.astype(bool, copy=False)
    denominator = int(prediction.sum()) + int(target.sum())
    if denominator == 0:
        return 1.0
    intersection = int(np.logical_and(prediction, target).sum())
    return float(2.0 * intersection / denominator)


def _pearson_correlation(
    predicted: torch.Tensor, observed: torch.Tensor
) -> float | None:
    first = predicted.detach().float().cpu().reshape(-1).numpy()
    second = observed.detach().float().cpu().reshape(-1).numpy()
    finite = np.isfinite(first) & np.isfinite(second)
    first = first[finite]
    second = second[finite]
    if first.size < 2:
        return None
    first = first - first.mean()
    second = second - second.mean()
    denominator = float(np.sqrt(np.dot(first, first) * np.dot(second, second)))
    if denominator <= 0 or not np.isfinite(denominator):
        return None
    value = float(np.dot(first, second) / denominator)
    return value if np.isfinite(value) else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train streamlined EviSetOp")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--patch-size", type=int, nargs=3)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--region-slot-loss-weight", type=float)
    parser.add_argument("--unary-aux-loss-weight", type=float)
    parser.add_argument("--utility-calibration-loss-weight", type=float)
    parser.add_argument("--utility-target-clip", type=float)
    parser.add_argument("--utility-loss-warmup-epochs", type=int)
    parser.add_argument("--pair-synergy-loss-weight", type=float)
    parser.add_argument("--pair-synergy-target-clip", type=float)
    parser.add_argument("--pair-synergy-warmup-epochs", type=int)
    parser.add_argument("--quality-loss-weight", type=float)
    parser.add_argument("--calibration-loss-weight", type=float)
    parser.add_argument(
        "--calibration-precision-backprop", action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--precision-calibration", action=argparse.BooleanOptionalAction
    )
    parser.add_argument("--calibration-scales", type=int, nargs="+", choices=(2, 3))
    parser.add_argument("--calibration-num-bins", type=int)
    parser.add_argument("--calibration-log-precision-max", type=float)
    parser.add_argument("--corruption-probability", type=float)
    parser.add_argument("--corruption-types", nargs="+")
    parser.add_argument(
        "--quality-reliability-gate", action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--spatial-reliability-gate", action=argparse.BooleanOptionalAction
    )
    parser.add_argument("--validate-every", type=int)
    parser.add_argument("--val-mask-seed", type=int)
    parser.add_argument("--val-masks-per-case", type=int)
    parser.add_argument("--device")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=AMP_DTYPES)
    parser.add_argument(
        "--gradient-checkpointing", action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--unary-functional-anchoring", action=argparse.BooleanOptionalAction
    )
    parser.add_argument("--signed-impact-head", action=argparse.BooleanOptionalAction)
    parser.add_argument(
        "--impact-backprop-to-evidence", action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--pair-synergy-calibration", action=argparse.BooleanOptionalAction
    )
    parser.add_argument("--impact-scales", type=int, nargs="+", choices=(2, 3))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--skip-validation", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    resume_header = (
        torch.load(args.resume, map_location="cpu", weights_only=False)
        if args.resume
        else None
    )
    if args.config:
        config = ExperimentConfig.load(args.config)
    elif resume_header and "experiment_config" in resume_header:
        config = ExperimentConfig.from_dict(resume_header["experiment_config"])
    else:
        config = ExperimentConfig()
    for name in (
        "data_root",
        "output_dir",
        "epochs",
        "batch_size",
        "gradient_accumulation_steps",
        "num_workers",
        "learning_rate",
        "region_slot_loss_weight",
        "unary_aux_loss_weight",
        "utility_calibration_loss_weight",
        "utility_target_clip",
        "utility_loss_warmup_epochs",
        "pair_synergy_loss_weight",
        "pair_synergy_target_clip",
        "pair_synergy_warmup_epochs",
        "quality_loss_weight",
        "calibration_loss_weight",
        "calibration_num_bins",
        "calibration_log_precision_max",
        "corruption_probability",
        "validate_every",
        "val_mask_seed",
        "val_masks_per_case",
        "device",
        "amp_dtype",
    ):
        value = getattr(args, name, None)
        if value is not None:
            setattr(config, name, value)
    if args.patch_size is not None:
        config.patch_size = tuple(args.patch_size)
    if args.gradient_checkpointing is not None:
        config.model.gradient_checkpointing = args.gradient_checkpointing
    if args.unary_functional_anchoring is not None:
        config.model.unary_functional_anchoring = args.unary_functional_anchoring
    signed_impact_head = getattr(args, "signed_impact_head", None)
    if signed_impact_head is not None:
        config.model.signed_impact_head = signed_impact_head
    impact_backprop = getattr(args, "impact_backprop_to_evidence", None)
    if impact_backprop is not None:
        config.model.impact_backprop_to_evidence = impact_backprop
    pair_synergy_calibration = getattr(args, "pair_synergy_calibration", None)
    if pair_synergy_calibration is not None:
        config.model.pair_synergy_calibration = pair_synergy_calibration
    impact_scales = getattr(args, "impact_scales", None)
    if impact_scales is not None:
        config.model.impact_scales = tuple(impact_scales)
    if args.corruption_types is not None:
        config.corruption_types = tuple(args.corruption_types)
    if args.quality_reliability_gate is not None:
        config.model.quality_reliability_gate = args.quality_reliability_gate
    if args.spatial_reliability_gate is not None:
        config.model.spatial_reliability_gate = args.spatial_reliability_gate
    if args.precision_calibration is not None:
        config.model.precision_calibration = args.precision_calibration
    if args.calibration_precision_backprop is not None:
        config.calibration_precision_backprop = args.calibration_precision_backprop
    if args.calibration_scales is not None:
        config.calibration_scales = tuple(args.calibration_scales)
    if args.no_amp:
        config.amp = False
    if any(size % 8 != 0 for size in config.patch_size):
        raise ValueError("Every patch dimension must be divisible by 8")
    if config.batch_size < 1 or config.gradient_accumulation_steps < 1:
        raise ValueError("Batch and accumulation sizes must be positive")
    if (
        config.region_slot_loss_weight < 0
        or config.unary_aux_loss_weight < 0
        or config.utility_calibration_loss_weight < 0
        or config.pair_synergy_loss_weight < 0
        or config.quality_loss_weight < 0
        or config.calibration_loss_weight < 0
    ):
        raise ValueError("Auxiliary loss weights must be non-negative")
    if config.utility_target_clip is not None and config.utility_target_clip <= 0:
        raise ValueError("utility_target_clip must be positive when provided")
    if config.utility_loss_warmup_epochs < 0:
        raise ValueError("utility_loss_warmup_epochs must be non-negative")
    if (
        config.pair_synergy_target_clip is not None
        and config.pair_synergy_target_clip <= 0
    ):
        raise ValueError("pair_synergy_target_clip must be positive when provided")
    if config.pair_synergy_warmup_epochs < 0:
        raise ValueError("pair_synergy_warmup_epochs must be non-negative")

    config.model.__post_init__()
    if (
        config.pair_synergy_loss_weight > 0
        and not config.model.pair_synergy_calibration
    ):
        raise ValueError(
            "pair_synergy_loss_weight>0 requires pair_synergy_calibration=True"
        )
    if config.quality_loss_weight > 0 and not config.model.quality_reliability_gate:
        raise ValueError("quality_loss_weight>0 requires quality_reliability_gate=True")
    if config.calibration_loss_weight > 0 and not config.model.precision_calibration:
        raise ValueError(
            "calibration_loss_weight>0 requires precision_calibration=True"
        )
    if not config.calibration_scales or any(
        scale not in (2, 3) for scale in config.calibration_scales
    ):
        raise ValueError("calibration_scales supports only scales 2 and 3")
    if config.calibration_num_bins < 1:
        raise ValueError("calibration_num_bins must be positive")
    if config.calibration_log_precision_max <= 0:
        raise ValueError("calibration_log_precision_max must be positive")
    if config.epochs < 1 or config.validate_every < 1:
        raise ValueError("Epoch counts must be positive")
    if config.val_masks_per_case < 3:
        raise ValueError("val_masks_per_case must be at least 3")

    config.validation_combinations = "fixed"
    return config


def move_batch(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    non_blocking = device.type == "cuda"
    for key in (
        "images",
        "modality_ids",
        "set_mask",
        "target",
        "lattice_masks",
        "lattice_add_i",
        "lattice_add_j",
        "corruption_present",
        "corruption_severity",
        "corruption_type_id",
        "acquisition_quality_scalar_target",
        "acquisition_quality_map_target",
        "quality_valid_mask",
        "brain_mask",
    ):
        if key in batch:
            batch[key] = batch[key].to(device, non_blocking=non_blocking)
    return batch


@torch.inference_mode()
def validate(
    model: EviSetOp,
    records: list,
    config: ExperimentConfig,
    device: torch.device,
    fixed_masks: ValidationMasks,
) -> dict[str, float | int | str]:
    validation_started = time.perf_counter()
    scores: list[np.ndarray] = []
    combination_scores: dict[str, list[np.ndarray]] = {}
    calibration_confidences: list[torch.Tensor] = []
    calibration_targets: list[torch.Tensor] = []
    inference_count = 0
    for case_index, record in enumerate(records, start=1):
        case = load_full_case(record)
        assert case.target is not None
        images, modality_ids = case_input(
            case, config.model.modalities, config.model.modalities
        )
        case_masks = fixed_masks[case.case_id]
        subset_masks = torch.tensor(case_masks, dtype=torch.bool)
        prediction_output = sliding_window_predict_subsets(
            model,
            images,
            modality_ids,
            subset_masks,
            device,
            config.patch_size,
            config.sliding_overlap,
            config.amp,
            amp_dtype=config.amp_dtype,
            query_batch_size=3,
            return_confidence=config.model.precision_calibration,
            calibration_scales=config.calibration_scales,
            calibration_log_precision_max=config.calibration_log_precision_max,
        )
        if config.model.precision_calibration:
            probabilities, confidences = prediction_output
        else:
            probabilities = prediction_output
            confidences = None
        inference_count += len(case_masks)
        brain = np.logical_or.reduce(
            [np.abs(case.images[name]) > 1e-6 for name in config.model.modalities]
        )
        for query_index, (mask, probability) in enumerate(
            zip(case_masks, probabilities)
        ):
            combination = tuple(
                modality
                for modality, is_present in zip(config.model.modalities, mask)
                if is_present
            )
            prediction = enforce_nested_regions(probability.numpy(), 0.5)
            dice = np.asarray(
                [
                    _dice_score(prediction[index], case.target[index])
                    for index in range(3)
                ],
                dtype=np.float64,
            )
            scores.append(dice)
            combination_scores.setdefault("+".join(combination), []).append(dice)
            if confidences is not None:
                calibration_targets.append(
                    case_region_correctness_target(
                        probability[None, None],
                        torch.from_numpy(case.target.astype(np.float32))[None],
                        torch.from_numpy(brain[None])[None],
                    )[0, 0]
                )
                calibration_confidences.append(confidences[query_index])
        if case_index % 5 == 0 or case_index == len(records):
            print(
                f"validation_progress={case_index}/{len(records)} "
                f"elapsed={(time.perf_counter() - validation_started) / 60.0:.1f}m",
                flush=True,
            )
    mean = np.mean(np.stack(scores), axis=0)
    combination_means = {
        name: float(np.mean(np.stack(values)))
        for name, values in combination_scores.items()
    }
    worst_name, worst = min(combination_means.items(), key=lambda item: item[1])
    val_score = float(mean.mean())
    result = {
        "val_dice_WT": float(mean[0]),
        "val_dice_TC": float(mean[1]),
        "val_dice_ET": float(mean[2]),
        "val_score": val_score,
        "val_dice_mean": val_score,
        "val_dice_worst_combination": worst,
        "val_dice_worst_combination_name": worst_name,
        "val_inference_count": inference_count,
    }
    if calibration_confidences:
        confidence_tensor = torch.stack(calibration_confidences)
        target_tensor = torch.stack(calibration_targets)
        values = calibration_metrics(
            confidence_tensor, target_tensor, config.calibration_num_bins
        )
        result.update(
            {
                "val_confidence_mean": float(confidence_tensor.mean()),
                "val_confidence_std": float(confidence_tensor.std(unbiased=False)),
                "val_calibration_ece": float(values["ece"]),
                "val_calibration_brier": float(values["brier"]),
                "val_calibration_nll": float(values["nll"]),
                "val_calibration_aurc": float(values["aurc"]),
            }
        )
    return result


def main() -> None:
    args = parse_args()
    config = build_config(args)
    set_determinism(config.seed)
    device = resolve_device(config.device)
    validate_device_compatibility(device)
    output_dir = Path(config.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save(output_dir / "config.json")

    train_records = discover_cases(config.data_root, "train", config.model.modalities)
    val_records = discover_cases(config.data_root, "val", config.model.modalities)
    assert_disjoint_case_ids(
        [record.case_id for record in train_records],
        [record.case_id for record in val_records],
    )

    fixed_val_masks: ValidationMasks = {}
    val_masks_fingerprint: str | None = None
    if not args.skip_validation:
        fixed_val_masks, masks_created = load_or_create_fixed_validation_masks(
            output_dir / VAL_FIXED_MASK_FILENAME,
            [record.case_id for record in val_records],
            num_modalities=len(config.model.modalities),
            seed=config.val_mask_seed,
            masks_per_case=config.val_masks_per_case,
        )
        val_masks_fingerprint = validation_masks_fingerprint(fixed_val_masks)
        mask_action = "generated" if masks_created else "loaded"
        print(
            f"validation_masks={mask_action} "
            f"path={output_dir / VAL_FIXED_MASK_FILENAME} "
            f"order={list(config.model.modalities)} seed={config.val_mask_seed} "
            f"masks_per_case={config.val_masks_per_case} "
            f"expected_inferences={len(val_records) * config.val_masks_per_case}",
            flush=True,
        )
    dataset = BraTSPatchDataset(
        train_records,
        patch_size=config.patch_size,
        samples_per_case=config.samples_per_case,
        foreground_probability=config.foreground_probability,
        corruption_probability=config.corruption_probability,
        corruption_types=config.corruption_types,
        quality_reliability_gate=config.model.quality_reliability_gate,
        spatial_reliability_gate=config.model.spatial_reliability_gate,
        precision_calibration=config.model.precision_calibration,
        modalities=config.model.modalities,
        cache_cases=config.cache_cases,
        seed=config.seed,
    )
    sampler = CaseWindowSampler(
        dataset, case_window=config.cache_cases, seed=config.seed
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=set_collate,
        persistent_workers=config.num_workers > 0,
    )

    model = EviSetOp(config.model).to(device)
    if (
        config.model.signed_impact_head
        and config.utility_calibration_loss_weight == 0
        and config.pair_synergy_loss_weight == 0
    ):
        print(
            "warning: signed_impact_head is enabled with both calibration "
            "loss weights zero; signed impact and pair synergy are not valid "
            "calibrated diagnostics until a calibrated checkpoint is trained",
            flush=True,
        )
    optimizer_kwargs = {
        "lr": config.learning_rate,
        "weight_decay": config.weight_decay,
    }
    if device.type == "cuda":
        optimizer_kwargs["fused"] = True
    try:
        optimizer = AdamW(model.parameters(), **optimizer_kwargs)
    except (TypeError, RuntimeError):
        optimizer_kwargs.pop("fused", None)
        optimizer = AdamW(model.parameters(), **optimizer_kwargs)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))
    amp_enabled = config.amp and device.type == "cuda"
    amp_dtype = resolve_amp_dtype(config.amp_dtype, device)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=amp_enabled and amp_dtype == torch.float16
    )
    start_epoch = 0
    best_score = -math.inf

    if args.resume:
        checkpoint_data = torch.load(
            args.resume, map_location=device, weights_only=False
        )
        model.load_state_dict(checkpoint_data["model_state"])
        optimizer.load_state_dict(checkpoint_data["optimizer_state"])
        scheduler.load_state_dict(checkpoint_data["scheduler_state"])
        scaler.load_state_dict(checkpoint_data["scaler_state"])
        restore_rng_state(checkpoint_data.get("rng_state"))
        start_epoch = int(checkpoint_data["epoch"]) + 1
        if args.skip_validation:
            val_masks_fingerprint = checkpoint_data.get("val_masks_fingerprint")
        if checkpoint_data.get("best_score_protocol") == BEST_SCORE_PROTOCOL and (
            args.skip_validation
            or checkpoint_data.get("val_masks_fingerprint") == val_masks_fingerprint
        ):
            best_score = float(checkpoint_data.get("best_score", -math.inf))
        else:
            print(
                "checkpoint warning: reset best_score because the resumed "
                "checkpoint used a different validation protocol",
                flush=True,
            )

    print(
        f"architecture={model.architecture_version} parameters={count_parameters(model):,} "
        f"pair_scales={config.model.pair_evidence_scales} device={device}",
        flush=True,
    )
    started = time.perf_counter()
    for epoch in range(start_epoch, config.epochs):
        sampler.set_epoch(epoch)
        model.train()
        epoch_started = time.perf_counter()
        previous_step_finished = epoch_started
        data_wait_seconds = 0.0
        totals: dict[str, float] = {}
        epoch_predicted_gains: list[torch.Tensor] = []
        epoch_observed_gains: list[torch.Tensor] = []
        epoch_predicted_synergies: list[torch.Tensor] = []
        epoch_observed_synergies: list[torch.Tensor] = []
        optimizer.zero_grad(set_to_none=True)
        for step, raw_batch in enumerate(loader, start=1):
            batch_ready = time.perf_counter()
            data_wait_seconds += batch_ready - previous_step_finished
            batch = move_batch(raw_batch, device)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ):
                output = model.forward_lattice(
                    batch["images"],
                    batch["modality_ids"],
                    batch["lattice_masks"],
                    compact_training_output=True,
                    include_unary_aux=(
                        config.model.unary_functional_anchoring
                        and config.unary_aux_loss_weight > 0
                    ),
                    include_signed_impact=config.model.signed_impact_head,
                    lattice_add_i=batch.get("lattice_add_i"),
                    lattice_add_j=batch.get("lattice_add_j"),
                    calibration_scales=config.calibration_scales,
                    calibration_log_precision_max=config.calibration_log_precision_max,
                    calibration_precision_backprop=config.calibration_precision_backprop,
                )
                losses = compute_core_loss(
                    output,
                    batch["target"],
                    config.region_slot_loss_weight,
                    config.unary_aux_loss_weight,
                    config.utility_calibration_loss_weight,
                    config.utility_target_clip,
                    config.utility_loss_warmup_epochs,
                    epoch,
                    pair_synergy_loss_weight=config.pair_synergy_loss_weight,
                    pair_synergy_target_clip=config.pair_synergy_target_clip,
                    pair_synergy_warmup_epochs=config.pair_synergy_warmup_epochs,
                    quality_loss_weight=config.quality_loss_weight,
                    acquisition_quality_scalar_target=batch.get(
                        "acquisition_quality_scalar_target"
                    ),
                    corruption_present=batch.get("corruption_present"),
                    acquisition_quality_map_target=batch.get(
                        "acquisition_quality_map_target"
                    ),
                    quality_valid_mask=batch.get("quality_valid_mask"),
                    quality_clean_corrupt_balance=config.quality_clean_corrupt_balance,
                    calibration_loss_weight=config.calibration_loss_weight,
                    brain_mask=batch.get("brain_mask"),
                    calibration_num_bins=config.calibration_num_bins,
                )
                scaled_loss = losses["total"] / config.gradient_accumulation_steps
            if not bool(torch.isfinite(losses["total"])):
                raise RuntimeError(f"Non-finite loss at epoch={epoch + 1}, step={step}")
            scaler.scale(scaled_loss).backward()
            should_step = step % config.gradient_accumulation_steps == 0 or step == len(
                loader
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            for name, value in losses.items():
                if value.ndim == 0:
                    totals[name] = totals.get(name, 0.0) + float(value.detach())
            if "signed_impact" in output:
                epoch_predicted_gains.append(
                    output["signed_impact"].detach().float().cpu()
                )
                epoch_observed_gains.append(
                    losses["observed_model_risk_gain"].detach().float().cpu()
                )
            if config.model.pair_synergy_calibration and "signed_impact" in output:
                epoch_predicted_synergies.append(
                    losses["predicted_conditional_synergy"].float().cpu()
                )
                epoch_observed_synergies.append(
                    losses["observed_conditional_synergy"].float().cpu()
                )
            should_log = step % config.log_every == 0 or step == len(loader)

            del scaled_loss, losses, output, batch, raw_batch
            previous_step_finished = time.perf_counter()
            if should_log:
                elapsed = previous_step_finished - epoch_started
                print(
                    f"epoch={epoch + 1}/{config.epochs} step={step}/{len(loader)} "
                    f"steps_per_s={step / max(elapsed, 1e-8):.3f} "
                    f"data_wait_ms={1000.0 * data_wait_seconds / step:.1f} "
                    f"loss={totals['total'] / step:.4f} "
                    f"seg={totals['segmentation'] / step:.4f} "
                    f"region={totals['region_slot'] / step:.4f} "
                    f"unary={totals['unary_aux'] / step:.4f} "
                    f"signed_impact_loss={totals['signed_impact_loss'] / step:.4f} "
                    f"predicted_gain_mean={totals['predicted_gain_mean'] / step:.4f} "
                    f"observed_gain_mean={totals['observed_gain_mean'] / step:.4f} "
                    f"pair_synergy_loss={totals['pair_synergy_loss'] / step:.4f} "
                    f"predicted_synergy_mean={totals['predicted_synergy_mean'] / step:.4f} "
                    f"observed_synergy_mean={totals['observed_synergy_mean'] / step:.4f} "
                    f"pair_synergy_path_gap={totals['pair_synergy_path_gap'] / step:.4f} "
                    f"quality_loss={totals['quality_loss'] / step:.4f}"
                    f" q_clean={totals['predicted_quality_clean_mean'] / step:.4f}"
                    f" q_corrupt={totals['predicted_quality_corrupted_mean'] / step:.4f}"
                    f" q_target={totals['quality_target_mean'] / step:.4f}"
                    f" q_corr={totals['quality_target_correlation'] / step:.4f}",
                    f" calibration_loss={totals['calibration_loss'] / step:.4f}"
                    f" confidence_mean={totals['confidence_mean'] / step:.4f}"
                    f" confidence_std={totals['confidence_std'] / step:.4f}"
                    f" ECE={totals['calibration_ece'] / step:.4f}"
                    f" Brier={totals['calibration_brier'] / step:.4f}"
                    f" NLL={totals['calibration_nll'] / step:.4f}"
                    f" AURC={totals['calibration_aurc'] / step:.4f}",
                    flush=True,
                )
        scheduler.step()
        if epoch_predicted_gains and epoch_observed_gains:
            predicted_epoch = torch.cat(epoch_predicted_gains, dim=0)
            observed_epoch = torch.cat(epoch_observed_gains, dim=0)
            epoch_pearson = (
                _pearson_correlation(predicted_epoch, observed_epoch)
                if predicted_epoch.shape[0] > 1
                else None
            )
        else:
            epoch_pearson = None
        if epoch_predicted_synergies and epoch_observed_synergies:
            predicted_synergy_epoch = torch.cat(epoch_predicted_synergies, dim=0)
            observed_synergy_epoch = torch.cat(epoch_observed_synergies, dim=0)
            synergy_pearson = _pearson_correlation(
                predicted_synergy_epoch, observed_synergy_epoch
            )
        else:
            synergy_pearson = None
        row: dict[str, float | int | str | None] = {
            "epoch": epoch,
            **{
                f"train_{name}": value / max(1, len(loader))
                for name, value in totals.items()
            },
            "train_predicted_observed_gain_pearson": epoch_pearson,
            "train_predicted_observed_synergy_pearson": synergy_pearson,
        }
        if epoch_predicted_gains and epoch_observed_gains:
            row["train_predicted_gain_mean"] = float(predicted_epoch.mean())
            row["train_observed_gain_mean"] = float(observed_epoch.mean())
        should_validate = not args.skip_validation and (
            (epoch + 1) % config.validate_every == 0 or epoch == config.epochs - 1
        )
        is_best = False
        if should_validate:
            print(
                f"Validation start Epoch={epoch + 1} cases={len(val_records)} "
                f"masks_per_case={config.val_masks_per_case}",
                flush=True,
            )
            row.update(validate(model, val_records, config, device, fixed_val_masks))
            score = float(row["val_score"])

            if score > best_score:
                best_score = score
                is_best = True
            row["saved_best_checkpoint"] = int(is_best)
        payload = {
            "architecture_version": model.architecture_version,
            "epoch": epoch,
            "best_score": best_score,
            "best_score_protocol": BEST_SCORE_PROTOCOL,
            "val_masks_fingerprint": val_masks_fingerprint,
            "model_config": config.model.__dict__,
            "experiment_config": config.to_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "rng_state": capture_rng_state(),
        }
        payload, warnings = prepare_checkpoint_payload(payload)
        for warning in warnings:
            print(f"checkpoint warning: {warning}", flush=True)
        if is_best:
            atomic_torch_save(payload, output_dir / "best.pt")
        atomic_torch_save(payload, output_dir / "latest.pt")
        append_csv(output_dir / "history.csv", row)
        if should_validate:
            print(
                f"Validation Epoch={epoch + 1} "
                f"val_score={float(row['val_score']):.6f} "
                f"Dice_WT={float(row['val_dice_WT']):.6f} "
                f"Dice_TC={float(row['val_dice_TC']):.6f} "
                f"Dice_ET={float(row['val_dice_ET']):.6f} "
                f"inferences={int(row['val_inference_count'])} "
                f"saved_best_checkpoint={'yes' if is_best else 'no'}",
                flush=True,
            )
        print(
            f"epoch={epoch + 1} best={best_score:.4f} "
            f"elapsed={(time.perf_counter() - started) / 60:.1f}m",
            flush=True,
        )


if __name__ == "__main__":
    main()
