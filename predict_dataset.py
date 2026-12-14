from __future__ import annotations

import argparse
from pathlib import Path

import torch

from evisetop.checkpoint import load_model_checkpoint
from evisetop.data import discover_cases, load_full_case
from evisetop.inference import (
    case_input,
    save_brats_prediction,
    sliding_window_predict,
    sliding_window_predict_subsets,
)
from evisetop.thresholds import checkpoint_patch_size, resolve_thresholds
from evisetop.utils import (
    nonempty_subsets,
    resolve_device,
    validate_device_compatibility,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate dataset predictions without computing evaluation metrics"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--modalities", default="all")
    parser.add_argument("--all-combinations", action="store_true")
    parser.add_argument("--patch-size", type=int, nargs=3)
    parser.add_argument("--overlap", type=float)
    threshold_group = parser.add_mutually_exclusive_group()
    threshold_group.add_argument("--threshold", type=float)
    threshold_group.add_argument(
        "--thresholds", type=float, nargs=3, metavar=("WT", "TC", "ET")
    )
    threshold_group.add_argument("--thresholds-file", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--query-batch-size", type=int, default=1)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    validate_device_compatibility(device)
    model, checkpoint = load_model_checkpoint(args.checkpoint, device)
    patch_size = checkpoint_patch_size(checkpoint, args.patch_size)
    experiment_config = checkpoint.get("experiment_config", {})
    stored_overlap = (
        experiment_config.get("sliding_overlap", 0.5)
        if isinstance(experiment_config, dict)
        else 0.5
    )
    overlap = float(args.overlap if args.overlap is not None else stored_overlap)
    thresholds = resolve_thresholds(
        args.threshold, args.thresholds, args.thresholds_file
    )
    modalities = tuple(model.config.modalities)
    records = discover_cases(
        args.data_root, args.split, modalities, require_label=False
    )
    if args.max_cases is not None:
        records = records[: args.max_cases]

    if args.all_combinations:
        combinations = nonempty_subsets(modalities)
    elif args.modalities == "all":
        combinations = [modalities]
    else:
        selected = tuple(
            value.strip() for value in args.modalities.split(",") if value.strip()
        )
        invalid = sorted(set(selected) - set(modalities))
        if not selected or invalid:
            raise ValueError(
                f"Invalid modalities {invalid or selected}; available={list(modalities)}"
            )
        combinations = [selected]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for case_index, record in enumerate(records, start=1):
        case = load_full_case(record)
        if len(combinations) == 1:
            images, ids = case_input(case, combinations[0], modalities)
            probabilities = sliding_window_predict(
                model,
                images,
                ids,
                device,
                patch_size,
                overlap,
                not args.no_amp,
            )[None]
        else:
            images, ids = case_input(case, modalities, modalities)
            subset_masks = torch.tensor(
                [
                    [modality in combination for modality in modalities]
                    for combination in combinations
                ],
                dtype=torch.bool,
            )
            probabilities = sliding_window_predict_subsets(
                model,
                images,
                ids,
                subset_masks,
                device,
                patch_size,
                overlap,
                not args.no_amp,
                query_batch_size=args.query_batch_size,
            )

        for combination, probability in zip(combinations, probabilities):
            output_path = (
                args.output_dir / "_".join(combination) / f"{case.case_id}_seg.nii.gz"
            )
            save_brats_prediction(probability.numpy(), case, output_path, thresholds)
        print(f"prediction_progress={case_index}/{len(records)} case={case.case_id}")

    print(f"Saved predictions to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
