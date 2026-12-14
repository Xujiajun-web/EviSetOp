# EviSetOp Core

EviSetOp Core is the main implementation of EviSetOp for BraTS segmentation under arbitrary missing-modality settings. The repository includes data preprocessing, model training, single-case inference, and dataset-level batch inference, but does not include the evaluation metrics reported in the paper.

## Method

Each available MRI modality is processed by a parameter-shared, four-scale 3D encoder to produce region-specific unary values and evidence strengths. Unordered modality pairs provide symmetric pairwise evidence. For any non-empty modality subset `S`:

```text
N(S) = N0 + sum N(m) + beta * sum N(i,j)
P(S) = P0 + sum P(m) + beta * sum P(i,j)
z(S) = N(S) / P(S)
```

The resulting state `z(S)` is processed through state projection, a mean-feature residual connection, and a 3D decoder to generate probability maps for WT, TC, and ET.

Optional components include the acquisition-quality reliability gate, precision-to-confidence calibration, conditional signed modality impact, and pair-synergy calibration. The final experimental configuration is provided in `configs/default.json`.

## Installation

Python 3.10 or later is required.

```bash
pip install -r requirements.txt
```

## Data Preparation

The preprocessed dataset should follow the directory structure below:

```text
DATA_NPY/
  train/<case_id>/{images.npy,target.npy,metadata.json}
  val/<case_id>/{images.npy,target.npy,metadata.json}
  test/<case_id>/{images.npy,target.npy,metadata.json}
```

To preprocess and inspect the dataset, run:

```bash
python preprocess_npy.py --input-root <BRATS_ROOT> --output-root <DATA_NPY>
python inspect_data.py --data-root <DATA_NPY>
```

The `test` split may omit `target.npy`. Before training, update `data_root` and `output_dir` in `configs/default.json` to the appropriate local paths.

## Training

To train the model, run:

```bash
python train.py --config configs/default.json
```

To resume training from an existing checkpoint:

```bash
python train.py --config configs/default.json --resume runs/evisetop_core/last.pt
```

During training, validation is performed using fixed, stratified modality masks. The checkpoint achieving the highest mean Dice score across WT, TC, and ET is saved as `best.pt`.

This validation Dice score is used exclusively for checkpoint selection and does not replace the independent evaluation protocol adopted in the paper.

## Prediction

### Single-Case Inference

To generate a segmentation prediction for an individual case:

```bash
python predict.py \
  --checkpoint runs/evisetop_core/best.pt \
  --case-dir <DATA_NPY>/test/<CASE_ID> \
  --output outputs/<CASE_ID>_seg.nii.gz \
  --modalities all
```

### Dataset-Level Batch Inference

To generate NIfTI segmentation predictions for all 15 non-empty modality combinations:

```bash
python predict_dataset.py \
  --checkpoint runs/evisetop_core/best.pt \
  --data-root <DATA_NPY> \
  --split test \
  --output-dir outputs/predictions \
  --all-combinations
```

Use `--threshold 0.5` to specify a uniform segmentation threshold, or `--thresholds WT TC ET` to specify individual thresholds for the three tumor regions.

## Evaluation Policy

This repository intentionally excludes implementations of Dice, HD95, and aggregate evaluation statistics.

The `predict_dataset.py` script exclusively generates segmentation predictions without accessing ground-truth labels or computing evaluation metrics.

For quantitative evaluation, please use an independent evaluation implementation consistent with the protocol described in the paper, including the maximum HD95 penalty rule for empty predictions.

## Repository Layout

```text
configs/default.json       Final experimental configuration
evisetop/model/            Encoder, evidence operator, and decoder
evisetop/losses.py         Training objectives
evisetop/data.py           Dataset and lattice-mask sampling
evisetop/inference.py      Sliding-window inference and NIfTI output
preprocess_npy.py          BraTS data preprocessing
train.py                   Training entry point
predict.py                 Single-case inference
predict_dataset.py         Dataset-level inference without metric computation
```