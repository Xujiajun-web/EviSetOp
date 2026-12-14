# EviSetOp Core

EviSetOp Core 是用于 BraTS 任意缺失模态分割的主线实现。代码包含数据预处理、训练、单病例推理和数据集批量推理，不包含论文指标计算。

## Method

每个可用 MRI 模态经过参数共享的四尺度 3D encoder，产生区域 unary value 和 evidence strength。无序模态对提供对称 pair evidence。对于任意非空模态子集 `S`：

```text
N(S) = N0 + sum N(m) + beta * sum N(i,j)
P(S) = P0 + sum P(m) + beta * sum P(i,j)
z(S) = N(S) / P(S)
```

`z(S)` 经 state projection、mean-feature residual 和 3D decoder 生成 WT、TC 和 ET 概率图。可选分支包括 acquisition-quality reliability gate、precision-to-confidence calibration、conditional signed modality impact 和 pair-synergy calibration。最终实验参数见 `configs/default.json`。

## Installation

Python 3.10 或更高版本：

```bash
pip install -r requirements.txt
```

## Data preparation

```text
DATA_NPY/
  train/<case_id>/{images.npy,target.npy,metadata.json}
  val/<case_id>/{images.npy,target.npy,metadata.json}
  test/<case_id>/{images.npy,target.npy,metadata.json}
```

```bash
python preprocess_npy.py --input-root <BRATS_ROOT> --output-root <DATA_NPY>
python inspect_data.py --data-root <DATA_NPY>
```

`test` 集可以不包含 `target.npy`。训练前请将 `configs/default.json` 中的 `data_root` 和 `output_dir` 改为实际路径。

## Training

```bash
python train.py --config configs/default.json
```

恢复训练：

```bash
python train.py --config configs/default.json --resume runs/evisetop_core/last.pt
```

训练使用固定分层的 validation modality masks，并按 WT/TC/ET 平均 Dice 保存 `best.pt`。这一 Dice 仅用于选择 checkpoint，不代替论文的独立评估流程。

## Prediction

单病例推理：

```bash
python predict.py \
  --checkpoint runs/evisetop_core/best.pt \
  --case-dir <DATA_NPY>/test/<CASE_ID> \
  --output outputs/<CASE_ID>_seg.nii.gz \
  --modalities all
```

批量生成全部 15 个非空模态组合的 NIfTI 预测：

```bash
python predict_dataset.py \
  --checkpoint runs/evisetop_core/best.pt \
  --data-root <DATA_NPY> \
  --split test \
  --output-dir outputs/predictions \
  --all-combinations
```

可用 `--threshold 0.5` 设置统一阈值，或用 `--thresholds WT TC ET` 分别设置三个区域阈值。

## Evaluation policy

本仓库故意不提供 Dice、HD95 或汇总统计实现。`predict_dataset.py` 只生成预测，不读取标签、不计算指标。请使用与论文一致的独立评估代码，包括对空预测的 HD95 最大惩罚规则。

## Repository layout

```text
configs/default.json       final experiment configuration
evisetop/model/            encoder, evidence operator and decoder
evisetop/losses.py         training objectives
evisetop/data.py           dataset and lattice-mask sampling
evisetop/inference.py      sliding-window inference and NIfTI output
preprocess_npy.py          BraTS preprocessing
train.py                   training entry point
predict.py                 single-case prediction
predict_dataset.py         dataset prediction without metrics
```
