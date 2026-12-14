from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from evisetop.data import (
    BRATS_MODALITIES,
    NPY_FORMAT_VERSION,
    discover_cases,
    load_full_case,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only audit of preprocessed EviSetOp NPY data"
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=("train", "val", "test"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--fail-on-warning", action="store_true")
    return parser.parse_args()


def inspect_record(record: object) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    try:
        case = load_full_case(record)
        assert case.target is not None
        stacked = np.stack([case.images[name] for name in BRATS_MODALITIES])
        if not bool(np.isfinite(stacked).all()):
            issues.append(
                {
                    "level": "error",
                    "code": "nonfinite_images",
                    "message": "images.npy contains NaN/Inf",
                }
            )
        if not bool(np.isin(case.target, (0, 1)).all()):
            issues.append(
                {
                    "level": "error",
                    "code": "nonbinary_target",
                    "message": "target.npy must contain only 0 and 1",
                }
            )
        nonzero = stacked != 0
        modality_stats = {}
        for index, modality in enumerate(BRATS_MODALITIES):
            values = stacked[index][nonzero[index]]
            modality_stats[modality] = {
                "nonzero_voxels": int(values.size),
                "mean_nonzero": float(values.mean()) if values.size else None,
                "std_nonzero": float(values.std()) if values.size else None,
                "min": float(stacked[index].min()),
                "max": float(stacked[index].max()),
            }
            if not values.size:
                issues.append(
                    {
                        "level": "error",
                        "code": "empty_modality",
                        "message": modality,
                    }
                )
            elif (
                abs(float(values.mean())) > 5e-4
                or abs(float(values.std()) - 1.0) > 5e-3
            ):
                issues.append(
                    {
                        "level": "warning",
                        "code": "unexpected_normalization",
                        "message": (
                            f"{modality}: mean={values.mean():.5f}, "
                            f"std={values.std():.5f}"
                        ),
                    }
                )
        nested = bool(
            np.logical_and(
                case.target[2] <= case.target[1], case.target[1] <= case.target[0]
            ).all()
        )
        if not nested:
            issues.append(
                {
                    "level": "error",
                    "code": "non_nested_target",
                    "message": "Expected ET <= TC <= WT",
                }
            )
        report: dict[str, Any] = {
            "case_id": case.case_id,
            "directory": str(record.directory),
            "original_shape_zyx": list(case.original_shape_zyx),
            "cropped_shape_zyx": list(stacked.shape[-3:]),
            "crop_start_zyx": [int(axis.start) for axis in case.crop_slices_zyx],
            "crop_stop_zyx": [int(axis.stop) for axis in case.crop_slices_zyx],
            "spacing_zyx": list(case.spacing_zyx),
            "modalities": modality_stats,
            "region_voxels": {
                "WT": int(case.target[0].sum()),
                "TC": int(case.target[1].sum()),
                "ET": int(case.target[2].sum()),
            },
            "issues": issues,
        }
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        report = {
            "case_id": getattr(record, "case_id", "unknown"),
            "directory": str(getattr(record, "directory", "")),
            "issues": [
                {
                    "level": "error",
                    "code": "load_failure",
                    "message": repr(error),
                }
            ],
        }
    report["status"] = (
        "error"
        if any(item["level"] == "error" for item in report["issues"])
        else "warning"
        if report["issues"]
        else "ok"
    )
    return report


def main() -> None:
    args = parse_args()
    if args.log_every < 1:
        raise ValueError("--log-every must be at least 1")
    data_root = args.data_root.expanduser().resolve()
    output = (
        args.output.expanduser().resolve()
        if args.output
        else Path.cwd() / "processed_data_audit.json"
    )
    reports: list[dict[str, Any]] = []
    global_issues: list[dict[str, str]] = []
    seen_ids: dict[str, list[str]] = {}

    for split in args.splits:
        try:
            records = discover_cases(data_root, split, BRATS_MODALITIES)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            global_issues.append(
                {
                    "level": "error",
                    "code": "split_discovery_failure",
                    "message": f"{split}: {error}",
                }
            )
            print(f"split={split} ERROR {error}", flush=True)
            continue
        print(f"split={split} cases={len(records)}", flush=True)
        split_reports: list[dict[str, Any]] = []
        for index, record in enumerate(records, start=1):
            report = inspect_record(record)
            report["split"] = split
            reports.append(report)
            split_reports.append(report)
            seen_ids.setdefault(record.case_id, []).append(split)
            if index % args.log_every == 0 or index == len(records):
                counts = Counter(item["status"] for item in split_reports)
                print(
                    f"progress split={split} checked={index}/{len(records)} "
                    f"ok={counts['ok']} warning={counts['warning']} "
                    f"error={counts['error']}",
                    flush=True,
                )

    for case_id, splits in seen_ids.items():
        if len(set(splits)) > 1:
            global_issues.append(
                {
                    "level": "error",
                    "code": "split_leakage_case_id",
                    "message": f"case_id={case_id}, splits={sorted(set(splits))}",
                }
            )
    counts = Counter(report["status"] for report in reports)
    error_count = sum(
        item["level"] == "error" for report in reports for item in report["issues"]
    ) + sum(item["level"] == "error" for item in global_issues)
    warning_count = sum(
        item["level"] == "warning" for report in reports for item in report["issues"]
    )
    result = {
        "format": NPY_FORMAT_VERSION,
        "data_root": str(data_root),
        "splits": list(args.splits),
        "read_only": True,
        "summary": {
            "cases": len(reports),
            "ok_cases": counts["ok"],
            "warning_cases": counts["warning"],
            "error_cases": counts["error"],
            "errors": error_count,
            "warnings": warning_count,
        },
        "global_issues": global_issues,
        "cases": reports,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"audit_complete cases={len(reports)} errors={error_count} "
        f"warnings={warning_count} report={output}",
        flush=True,
    )
    if error_count or (args.fail_on_warning and warning_count):
        sys.exit(1)


if __name__ == "__main__":
    main()
