from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from evisetop.checkpoint import load_model_checkpoint
from evisetop.data import (
    CaseRecord,
    load_full_case,
    restore_case_spatial,
)
from evisetop.inference import case_input, save_brats_prediction, sliding_window_predict
from evisetop.thresholds import checkpoint_patch_size, resolve_thresholds
from evisetop.utils import resolve_device, validate_device_compatibility


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict one BraTS case")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--case-dir",
        type=Path,
        required=True,
        help="Processed case directory containing images.npy and metadata.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modalities", default="all")
    parser.add_argument("--patch-size", type=int, nargs=3)
    parser.add_argument("--overlap", type=float)
    threshold_group = parser.add_mutually_exclusive_group()
    threshold_group.add_argument(
        "--threshold",
        type=float,
        help="One manual threshold shared by WT, TC and ET",
    )
    threshold_group.add_argument(
        "--thresholds",
        type=float,
        nargs=3,
        metavar=("WT", "TC", "ET"),
        help="Three manual region thresholds",
    )
    threshold_group.add_argument(
        "--thresholds-file",
        type=Path,
        help="JSON containing WT, TC and ET thresholds",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-probabilities", type=Path)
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
        scalar=args.threshold,
        values=args.thresholds,
        path=args.thresholds_file,
    )
    all_modalities = model.config.modalities
    case_id = args.case_dir.name
    metadata_path = args.case_dir / "metadata.json"
    images_path = args.case_dir / "images.npy"
    target_path = args.case_dir / "target.npy"
    record = CaseRecord(
        case_id=case_id,
        directory=args.case_dir,
        images_path=images_path,
        target_path=target_path if target_path.is_file() else None,
        metadata_path=metadata_path,
    )
    missing_files = [
        str(path)
        for path in (record.images_path, record.metadata_path)
        if not path.is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Expected processed case files are missing: "
            f"{missing_files}. Run preprocess_npy.py first."
        )
    case = load_full_case(record)
    selected = (
        tuple(case.images)
        if args.modalities == "all"
        else tuple(value.strip() for value in args.modalities.split(","))
    )
    missing_modalities = sorted(set(selected) - set(case.images))
    if missing_modalities:
        raise ValueError(
            f"Selected modalities are absent from the processed case: "
            f"{missing_modalities}; available={list(case.images)}"
        )
    images, ids = case_input(case, selected, all_modalities)
    prediction_output = sliding_window_predict(
        model,
        images,
        ids,
        device,
        patch_size,
        overlap,
        not args.no_amp,
    )
    probability_tensor = prediction_output
    probability = probability_tensor.numpy()
    save_brats_prediction(probability, case, args.output, thresholds)
    if args.save_probabilities:
        full_probability = restore_case_spatial(probability, case)
        args.save_probabilities.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.save_probabilities,
            WT=full_probability[0],
            TC=full_probability[1],
            ET=full_probability[2],
            modalities=np.asarray(selected),
        )
    print(f"Saved prediction to {args.output.resolve()}")


if __name__ == "__main__":
    main()
