# 🌩️ NIMBUS: A Benchmark for Long-Lead Precipitation Forecasting

NIMBUS is a **multimodal benchmark for long-lead precipitation forecasting**.  
It integrates **ground-based radar observations**, **geostationary satellite measurements**, and **numerical weather prediction (NWP)** data under a unified spatiotemporal setting.

<p align="center">
  <img src="./assets/mainfigure.png" width="800"><br>
  <em>Overview of the NIMBUS benchmark for multimodal precipitation forecasting.</em>
</p>

---

## 📦 Dataset Overview

| Modality | Symbol | Source | Variables / Channels | Resolution | Context |
|----------|--------|--------|----------------------|------------|---------|
| Radar | `R` | HSP | Rain rate (1) | 0.5 km | Target |
| Satellite | `S` | GK2A | IR10.5, WV6.9 (2) | 2 km | ×2 |
| NWP | `N` | RDAPS | T, RH, U, V @ 500/850 hPa (8) | 12 km | ×2 |

- All modalities are spatially aligned to the same center location and resized to **224 × 224** after preprocessing.
- Radar values are encoded into an **8-bit representation** using piecewise normalization.
- All raw data were collected from the **Korea Meteorological Administration (KMA) API Hub**: https://apihub.kma.go.kr

## 📥 Dataset Preparation

Run all commands inside the `./data` directory.
Before running the full pipeline, you can inspect sample data using the provided Jupyter notebook: [`sample_visualization.ipynb`](./data/sample_visualization.ipynb)
### 1. Download


We recommend downloading the dataset using the Hugging Face Hub CLI.

```bash
pip install -U huggingface_hub

hf download nimbus494/NIMBUS
  --repo-type dataset \
  --local-dir . \
  --include "*.tar"
```
For faster and more stable downloads, you may optionally log in to Hugging Face before downloading:
```bash
hf auth login
```
Alternatively, you can download the dataset manually from: https://huggingface.co/datasets/nimbus494/NIMBUS/tree/main

### 2. Directory Structure

After extraction, your `data/` directory should look like:

~~~text
data/
├── hsp/
├── nwp_500/
├── nwp_850/
├── sat/
├── train_timestamps.npz
└── test_timestamps.npz
~~~



## 🔄 Task Setting in Dataloader

The dataloader follows the `in10_out60` setting for long-lead precipitation forecasting.  
Each sample consists of past multimodal inputs and future radar precipitation targets.

### 1. Forecasting Setup

For each sequence, the dataloader loads:

- **Radar input**: 6 frames at 10-minute intervals
- **Satellite input**: 6 frames at 1-hour intervals
- **NWP input**: 6 frames at 1-hour intervals

The target is:

- **Radar output**: 6 frames at 1-hour intervals, up to 6 hours ahead

### 2. Dataset Split

The dataset is split by year:

| Split | Period | Samples |
|-------|--------|---------|
| Train / Val | 2021.05 ~ 2024.12 | 7,284 |
| Test | 2025 | 2,105 |

Total: **9,389 precipitation sequences**

### 3. Timestamp Index Files

Input-output pairs are constructed using timestamp index files:

- `train_timestamps.npz`
- `test_timestamps.npz`

Each index file contains:

- `input_start_ts`: start time of the input sequence
- `output_start_ts`: start time of the target sequence

### 4. Loading Notes

- Radar timestamps are in **KST**, while satellite and NWP timestamps are in **UTC**.
- Radar and NWP inputs are vertically flipped during loading.
- Only sequences with continuous precipitation are selected.

## ⚙️ Environment Setup

Install the required packages:

~~~bash
pip install tqdm torchdiffeq timm torchmetrics
~~~



## 🚀 Training

We provide a **3D U-Net-based training framework** supporting:

- 🌐 Multimodal variants: `R` / `RS` / `RN` / `RSN`
- 🧩 Fusion strategies: `add` / `concat` / `multi-encoder`
- 🧠 Model variants: `Dilated Convolution` / `Large Kernel Convolution` / `MaxViT`


## 🏃‍♂️ Run Training

~~~bash
# base model
python3 train.py --modality rsn

# With MaxViT Variant
python3 train.py --modality rsn --variants maxvit

# With Multi-Encoder Fusion
python3 train.py --modality rsn --fusion me
~~~

