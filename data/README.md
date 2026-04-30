# NIMBUS Dataset

This dataset provides multimodal inputs for precipitation forecasting, including radar, satellite, and numerical weather prediction data.

## 1. Data Overview

- **Radar (HSP)**
  - Path: `hsp/`
  - Shape: (224, 224)

- **Satellite**
  - Path: `sat/`
  - Shape: (2, 224, 224)
  - Channels: IR105, WV069

- **UM (NWP)**
  - Paths: `nwp_500/`, `nwp_850/`
  - Shape: (4, 224, 224) each
  - Variables: Temperature, U component of wind, V component of wind, Relative humidity

---

## 2. Task Configuration (in10_out60)

- Input:
  - Radar: 6 frames (10-min interval)
  - Satellite: 6 frames (1-hour interval)
  - UM: 6 frames (1-hour interval)

- Output:
  - Radar: 6 frames (60-min interval)

---

## 3. Data Shapes

- `x_radar`: (6, 1, 224, 224)  
- `x_sat`: (6, 2, 224, 224)  
- `x_um`: (6, 8, 224, 224)  
- `y`: (6, 1, 224, 224)

---

## 4. Index Files

- `train_timestamps.npz`
- `test_timestamps.npz`

Each contains:
- `input_start_ts`
- `output_start_ts`

---

## 5. Notes

- Radar timestamps are in **KST**
- Satellite and UM timestamps are in **UTC**
- Radar is vertically flipped during loading

---

## 6. Extraction

To extract the dataset:

```bash
bash extract_tar.sh
