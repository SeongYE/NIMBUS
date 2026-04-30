# 🌩️ NIMBUS: A Benchmark for Long-Lead Precipitation Forecasting

<p align="center">
  <img src="./assets/mainfigure.png" width="800"><br>
  <em>Overview of the NIMBUS benchmark for multimodal precipitation forecasting.</em>
</p>

---

## 📦 Dataset Preparation

📂 Run all commands inside `./data`

### 1. Download

~~~bash
bash download.sh
~~~

or download manually from:  
👉 https://zenodo.org/records/19879186

### 2. Extract

~~~bash
bash extract_tar.sh
~~~

### 3. Directory Structure

After extraction, your `data/` directory should look like:

~~~text
data/
├── hsp
├── nwp_500
├── ...
├── train_timestamps.npz
~~~

📖 For more details, see:  
`./data/README.md`

---

## ⚙️ Environment Setup

~~~bash
pip install tqdm matplotlib torchdiffeq timm scikit-image pandas torchmetrics
~~~

---

## 🚀 Training

We provide a **3D U-Net-based training framework** supporting:

- 🌐 Multimodal inputs (Radar / Satellite / NWP)
- 🧩 Fusion strategies  
  - `add`  
  - `concat`  
  - `multi-encoder`
- 🧠 Model variants  
  - Dilated Convolution  
  - Large Kernel Convolution  
  - MaxViT
- 🗺️ Flexible spatial context settings (coming soon)

---

### 🏃‍♂️ Run Training

#### ✅ Base model (RSN)
You can run experiments with different modality combinations: 
`r`, `rs`, `rn`, and `rsn`, where each letter represents a data source 
(`r`: Radar, `s`: Satellite, `n`: NWP).

~~~bash
python3 train.py --modality rsn
~~~

#### ⚡ With MaxViT variant

~~~bash
python3 train.py --modality rsn --variants maxvit
~~~

#### 🔀 Multi-encoder fusion

~~~bash
python3 train.py --modality rsn --fusion me
~~~

---
