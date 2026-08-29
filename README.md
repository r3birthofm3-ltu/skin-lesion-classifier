# Skin Lesion Classifier (HAM10000 / ISIC)

A deep learning pipeline for multi-class skin lesion classification, built in PyTorch and trained on the HAM10000/ISIC dataset. Compares a ResNet18 transfer-learning approach against a custom CNN baseline, with a focus on handling severe class imbalance.

## Problem

Classify dermatoscopic images into 7 diagnostic categories:

| Code | Class |
|------|-------|
| MEL | Melanoma |
| NV | Melanocytic nevus |
| BCC | Basal cell carcinoma |
| AKIEC | Actinic keratosis / intraepithelial carcinoma |
| BKL | Benign keratosis |
| DF | Dermatofibroma |
| VASC | Vascular lesion |

The dataset is heavily imbalanced (NV dominates), which shapes most of the design decisions below.

## Approach

- **Data pipeline**: custom `LesionDataset` with lazy image loading and in-memory caching to keep epoch times reasonable without loading the full dataset into RAM upfront.
- **Class imbalance**: `WeightedRandomSampler` for balanced batch sampling (see `docs/notes.md` for the bug history — an early version was sampling incorrectly).
- **Normalization**: global per-channel mean/std computed on the training set (~0.589 mean / ~0.217 std) rather than ImageNet defaults.
- **Architectures compared**:
  - `ResNet18` (transfer learning, pretrained backbone)
  - `SimpleBNConv` (custom CNN baseline with batch norm)
- **Optimizers compared**: Adam vs. SGD, evaluated primarily on **UAR (Unweighted Average Recall)** rather than accuracy, since accuracy is misleading under class imbalance.
- **Experiment tracking**: [Weights & Biases](https://wandb.ai) for run comparison, metrics, and confusion matrices.

## Results

| Model | Optimizer | UAR | Notes |
|-------|-----------|-----|-------|
| ResNet18 | Adam | _fill in_ | |
| ResNet18 | SGD | _fill in_ | |
| SimpleBNConv | Adam | _fill in_ | baseline |

_(Replace with your actual numbers — pull straight from the wandb run summary.)_

## Project structure

```
skin-lesion-classifier/
├── src/
│   ├── dataset.py       # LesionDataset: lazy loading + caching
│   ├── sampler.py       # WeightedRandomSampler setup
│   ├── model.py          # ResNet18 / SimpleBNConv definitions
│   ├── train.py          # training loop
│   └── evaluate.py       # metrics, UAR, confusion matrix
├── notebooks/
│   └── exploration.ipynb # original EDA / experimentation notebook
├── results/               # sample outputs, confusion matrices, wandb screenshots
├── data/                  # not tracked in git — see below
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/<your-username>/skin-lesion-classifier.git
cd skin-lesion-classifier
pip install -r requirements.txt
```

Download HAM10000 from the [ISIC Archive](https://challenge.isic-archive.com/data/) and place it under `data/` (see `data/README.md` for expected layout — this folder is gitignored since the dataset is large).

## Training

```bash
python src/train.py --arch resnet18 --optimizer adam --epochs 30
```

## Deployment (in progress)

Exploring a `FastAPI` inference endpoint containerized with `Docker`, with `GitHub Actions` for CI. See the `deploy` branch.

## Hardware note

Training on AMD iGPUs (e.g. Ryzen PRO with Radeon 740M) hits ROCm compatibility issues for CNN workloads on Windows — `torch-directml` is a working alternative in that environment.
