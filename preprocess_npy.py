from __future__ import annotations

import argparse
import json
from pathlib import Path

from evisetop.data import BRATS_MODALITIES, NPY_FORMAT_VERSION
from evisetop.preprocessing import preprocess_case


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert registered BraTS NIfTI cases to cropped EviSetOp NPY data"
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=("train", "val", "test"))
    parser.add_argument(
        "--modalities",
        nargs="+",
        choices=BRATS_MODALITIES,
        default=BRATS_MODALITIES,
        help="Modalities present in every source case; training data should use all four",
    )
    parser.add_argument("--crop-margin", type=int, default=5)
    parser.add_argument("--crop-multiple", type=int, default=8)
    parser.add_argument(
        "--minimum-size",
        type=int,
        nargs=3,
        default=(96, 96, 96),
        metavar=("D", "H", "W"),
        help="Minimum cropped size; normally match the training patch size",
    )
    parser.add_argument("--normalization-clip", type=float, default=5.0)
    parser.add_argument(
        "--allow-missing-labels",
        action="store_true",
        help="Prediction-only: permit cases without a segmentation label",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if args.crop_margin < 0:
        raise ValueError("--crop-margin must be non-negative")
    if args.crop_multiple < 1:
        raise ValueError("--crop-multiple must be at least 1")
    if args.normalization_clip <= 0:
        raise ValueError("--normalization-clip must be positive")
    if args.log_every < 1:
        raise ValueError("--log-every must be at least 1")

    manifest: dict[str, object] = {
        "format": NPY_FORMAT_VERSION,
        "input_root": str(input_root),
        "output_root": str(output_root),
        "modalities": list(args.modalities),
        "crop_margin": args.crop_margin,
        "crop_multiple": args.crop_multiple,
        "minimum_size": list(args.minimum_size),
        "normalization_clip": args.normalization_clip,
        "allow_missing_labels": args.allow_missing_labels,
        "splits": {},
    }
    total = 0
    for split in args.splits:
        source_split = input_root / split
        if not source_split.is_dir():
            raise FileNotFoundError(f"Missing source split: {source_split}")
        case_dirs = sorted(path for path in source_split.iterdir() if path.is_dir())
        if not case_dirs:
            raise RuntimeError(f"No case directories found in {source_split}")
        output_split = output_root / split
        source_names = {path.name for path in case_dirs}
        stale = (
            sorted(
                path.name
                for path in output_split.iterdir()
                if path.is_dir() and path.name not in source_names
            )
            if output_split.is_dir()
            else []
        )
        if stale:
            raise RuntimeError(
                f"Processed split {output_split} contains cases absent from the "
                f"source split: {stale[:5]}. Use a new output root or move those "
                "directories explicitly; they are not deleted automatically."
            )
        split_cases: list[dict[str, object]] = []
        for index, case_dir in enumerate(case_dirs, start=1):
            metadata = preprocess_case(
                case_dir,
                output_root / split / case_dir.name,
                modalities=args.modalities,
                margin=args.crop_margin,
                multiple=args.crop_multiple,
                minimum_size=args.minimum_size,
                clip=args.normalization_clip,
                require_label=not args.allow_missing_labels,
                overwrite=args.overwrite,
            )
            split_cases.append(
                {
                    "case_id": case_dir.name,
                    "original_shape_zyx": metadata["original_shape_zyx"],
                    "cropped_shape_zyx": metadata["cropped_shape_zyx"],
                    "crop_start_zyx": metadata["crop_start_zyx"],
                    "crop_stop_zyx": metadata["crop_stop_zyx"],
                }
            )
            total += 1
            if index == 1 or index % args.log_every == 0 or index == len(case_dirs):
                print(
                    f"split={split} converted={index}/{len(case_dirs)} "
                    f"case={case_dir.name} "
                    f"shape={metadata['original_shape_zyx']}->"
                    f"{metadata['cropped_shape_zyx']}",
                    flush=True,
                )
        manifest["splits"][split] = split_cases

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"preprocessing_complete cases={total} output={output_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
