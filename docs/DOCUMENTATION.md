# Technical Documentation

**Stress Detection from Wearable Biometric Data Using Deep Learning**

[← Back to README](../README.md) · [Ελληνικά](../README.el.md)

This document describes the data, preprocessing, models, training procedure, evaluation protocols, demo interface and results of the project. It summarizes the methodology of the accompanying thesis *"Biometric Analysis from Wearables for Detecting Stress, Fatigue & Mental Health Indicators with Deep Learning"* (University of Western Macedonia, 2026).

## Contents

1. [Overview](#1-overview)
2. [Datasets](#2-datasets)
3. [Preprocessing pipeline](#3-preprocessing-pipeline)
4. [Feature extraction](#4-feature-extraction)
5. [Models](#5-models)
6. [Training and evaluation](#6-training-and-evaluation)
7. [Running the pipeline](#7-running-the-pipeline)
8. [Cross-dataset evaluation](#8-cross-dataset-evaluation)
9. [Ablation study](#9-ablation-study)
10. [Demo / RAG interface](#10-demo--rag-interface)
11. [Visualizations and interpretability](#11-visualizations-and-interpretability)
12. [Reproducibility](#12-reproducibility)
13. [Results](#13-results)
14. [Limitations](#14-limitations)
15. [Future work](#15-future-work)

---

## 1. Overview

**Goal:** classify fixed-length windows of wrist-worn sensor data as **stress (1)** or **non-stress (0)**, and give a physiological explanation of each prediction.

**Research questions**
- Which physiological signals are most informative for detecting stress?
- How can signals from different sensors be combined (sensor fusion) to improve classification?
- How well do models generalize to **new people** (cross-subject) and to **a different dataset** (cross-dataset)?

**Pipeline at a glance**

```
Raw E4 signals (ACC, BVP, EDA, TEMP)
        │
        ▼
Resample to 64 Hz ─► align labels ─► filter ─► min–max normalize
        │
        ▼
60 s windows (majority-vote label) ─► overlapping sub-windows (step 0.25 s)
        │
        ├──► FFT per sub-window ─► averaged spectrum (210 bins per signal)
        └──► Engineered features (HRV, EDA, TEMP, ACC)
        │
        ▼
Baseline CNN  |  Transformer  |  Fusion CNN (FFT + engineered)
        │
        ▼
LOSO evaluation on WESAD  ·  Cross-dataset test on Stress-Predict  ·  Ablation  ·  Demo
```

---

## 2. Datasets

### 2.1 WESAD (training / cross-subject evaluation)

WESAD (Wearable Stress and Affect Detection, Schmidt et al., ICMI 2018) contains data from **15 participants** (12 male, 3 female, mean age 27.5 ± 2.4). Of the 17 people recorded, two (S1, S12) were discarded because of sensor malfunction, so subject IDs are **S2–S11 and S13–S17**.

Two devices were worn:

| Device | Location | Signals | Sampling rate |
|---|---|---|---|
| RespiBAN Professional | Chest | ECG, EDA, EMG, RESP, TEMP, ACC | 700 Hz |
| **Empatica E4** | Wrist (non-dominant) | **BVP** 64 Hz, **EDA** 4 Hz, **TEMP** 4 Hz, **ACC** 32 Hz | — |

**This project uses only the Empatica E4 wrist signals**, so that the models can be applied to the wrist-only Stress-Predict dataset.

**Study protocol:** a 20-minute neutral baseline (reading), an amusement condition (11 funny video clips, ≈392 s), the Trier Social Stress Test (TSST: a 5-minute speech in front of a panel plus 5 minutes of mental arithmetic) followed by rest, and guided meditation (≈7 min). Participants also completed questionnaires (PANAS, STAI, SAM, SSSQ).

**Labels used:** in the WESAD label array, `1 = baseline`, `2 = stress`, `3 = amusement`, `4 = meditation`; `0` and `5–7` are transient or undefined. Labels `0, 4, 5, 6, 7` are removed and the rest are mapped to binary:

| Original | Binary |
|---|---|
| 1 baseline | 0 |
| 2 stress | 1 |
| 3 amusement | 0 |

**Source:** Kaggle mirror `orvile/wesad-wearable-stress-affect-detection-dataset` (version 1), downloaded with `kagglehub`. Expected location:

```
wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD/
├── S2/
│   ├── S2.pkl            # synchronized signals + labels (used by the pipeline)
│   ├── S2_quest.csv
│   ├── S2_readme.txt
│   ├── S2_respiban.txt
│   └── S2_E4_Data/       # raw E4 CSV export
├── S3/ … S17/
└── wesad_readme.pdf
```

### 2.2 Stress-Predict (cross-dataset evaluation)

Stress-Predict (Iqbal et al., *Sensors* 2022) contains Empatica E4 recordings from **35 participants** (S01–S35) during a stress-inducing protocol. Respiratory rate is estimated from PPG with the algorithm of Iqbal et al. (*J. Med. Biol. Eng.* 2022).

```
Stress-Predict-Dataset-main/
├── Processed_data/
│   ├── Improved_All_Combined_hr_rsp_binary.csv   # used for labels
│   ├── Questionnaires_scores.xlsx
│   └── Time_logs.xlsx
└── Raw_data/
    └── S01/ … S35/   # ACC.csv, BVP.csv, EDA.csv, TEMP.csv, HR.csv, IBI.csv, info.txt, tags_SXX.csv
```

It is used **only for testing**; models never see it during training.

### 2.3 Downloading

```bash
python download_datasets.py                  # both datasets, into the project folder
python download_datasets.py --only wesad     # or --only stress-predict
python download_datasets.py --root <folder>  # different destination
python download_datasets.py --force          # re-download
```

If Kaggle asks for credentials, create an API token at <https://www.kaggle.com/settings> and save it as `~/.kaggle/kaggle.json`.

---

## 3. Preprocessing pipeline

The core preprocessing is implemented by a `Subject` class plus loading and segmentation functions. It is deterministic and applied identically to every subject.

### 3.1 Loading and resampling
1. Each subject's `S{id}.pkl` is loaded and the wrist signals are extracted at their native rates (BVP 64 Hz, ACC 32 Hz, EDA 4 Hz, TEMP 4 Hz).
2. All signals are **resampled to 64 Hz** for time alignment across modalities.
3. Labels (originally 700 Hz) are aligned to the signals by **forward filling**.

### 3.2 Filtering

| Signal | CNN pipeline (Butterworth) |
|---|---|
| ACC | Low-pass, 10 Hz cut-off |
| BVP | Band-pass 0.5–8 Hz |
| EDA | Band-pass 0.05–1 Hz (keeps tonic and phasic components) |
| TEMP | Band-pass 0.01–0.5 Hz |

For engineered features, BVP is band-passed at 0.7–4.5 Hz to isolate the cardiac component, and EDA is decomposed into tonic and phasic components (NeuroKit2).

**The Transformer pipeline applies no filtering**: its input is already in the frequency domain, and the attention mechanism learns which frequency components matter. This also gave better results experimentally.

### 3.3 Label cleaning and normalization
- Irrelevant states are removed and labels are binarized (see §2.1).
- **Min–max normalization per subject and per channel** to the range [0, 1], to reduce between-subject differences in scale. This is used for the LOSO experiments.
- The **cross-dataset pipeline** (final models in `Utility/Train/` and their evaluation) skips the per-subject min–max step and instead uses **z-score normalization with the WESAD training mean and standard deviation**, saved to `.pkl` files and reused unchanged on Stress-Predict (§8).

### 3.4 Segmentation (multi-level windowing)
1. **Main windows:** non-overlapping **60 s** windows (3,840 samples per channel at 64 Hz). Each window gets the **majority-vote** label of its samples.
2. **Sub-windows:** inside each 60 s window, overlapping sub-windows with a **0.25 s step** and a duration that depends on the signal:

| Signal | Sub-window length | Reason |
|---|---|---|
| ACC (x, y, z) | 7 s | Captures short motion patterns |
| BVP | 30 s | Cardiovascular dynamics |
| EDA | 30 s | Electrodermal responses at medium time scales |
| TEMP | 35 s | Slow temperature changes |

The resulting arrays have shape `(windows × channels × timesteps)`. Signals can also be filtered by device (e.g. E4 only) for restricted-sensor experiments.

---

## 4. Feature extraction

### 4.1 Spectral (FFT) features
For each sub-window a Fast Fourier Transform is computed and the magnitude spectrum is taken. The spectral components are sorted by descending power and averaged over all sub-windows of the 60 s window, keeping the **first 210 components per signal**. This gives a fixed-size spectral representation per modality and window, i.e. a matrix of shape `(signals × 210)`.

The FFT features are computed on the fly by each training, tuning and demo script when it loads the data; they aren't saved to disk.

### 4.2 Engineered (hand-crafted) features
The feature set:

| Modality | Features |
|---|---|
| **BVP (HRV)** — 7 | mean RR, SDNN, RMSSD, pNN50, LF/HF ratio, mean HR, std HR |
| **ACC** — 10 | mean and standard deviation per axis and of the vector magnitude, plus aggregate motion measures |
| **TEMP** — 6 | mean, standard deviation, min, max, range, linear-regression slope |
| **EDA** — 13 | basic statistics, tonic and phasic component features, SCR count, mean SCR amplitude, area under the phasic curve |

The counts above add up to 36 because they include one constant placeholder feature (always 0) used as a reference, so each window has **35 informative engineered features**.

### 4.3 How `Features_FFT_Normalized` is created

`Utility/FFT_Processing.py` builds the engineered-feature files for every WESAD subject:

1. **Load** `S{id}.pkl` and take the wrist signals BVP, EDA, TEMP and ACC (x, y, z).
2. **Filter** each signal at its native rate with the Butterworth filters of §3.2 (BVP 0.5–8 Hz, EDA 0.05–1 Hz, TEMP 0.01–0.5 Hz, ACC low-pass 10 Hz).
3. **Resample** EDA, TEMP and ACC to the length of BVP, so every signal is at 64 Hz.
4. **Align labels:** the 700 Hz labels are joined on time and forward-filled; labels 0 and 4–7 are removed and the rest are binarized (stress = 1, baseline/amusement = 0).
5. **Normalize:** min–max normalization per subject and per signal over the whole recording, to [0, 1].
6. **Window:** split into non-overlapping 60 s windows (an incomplete last window is dropped); each window gets its majority-vote label.
7. **Sub-window:** for each signal's sub-window length (7 s, used once per ACC axis; 30 s for BVP; 30 s for EDA; 35 s for TEMP), slide over the window with a 0.25 s step. For **every** sub-window, the full set of 36 features is computed from all signals (HRV from BVP, the ACC, TEMP and EDA features).
8. **Average** the feature vectors of all sub-windows, giving one 36-value vector per 60 s window.
9. **Save** `WESAD/Features_FFT_Normalized/S{id}_fft_feat.npz` with the arrays `X_feat` (windows × 36), `y` (window labels) and `feature_names`.

The placeholder feature `EDA_phasic_dummy` is dropped when the Fusion scripts load the file, leaving 35 features.

**`Features_FFT` (for the cross-dataset Fusion model).** `Utility/FFT_Processing_Cross.py` runs the same steps **without step 5** (no min–max normalization) and saves to `WESAD/Features_FFT/S{id}_fft_feat.npz`. `Utility/Train/Train_Fusion.py` uses these files because the cross-dataset pipeline normalizes with z-scores computed from the WESAD training data instead (see §3.3 and §8). This matches the Stress-Predict features from `Utility/Extraction_Cross_Dataset.py`, which are also computed without min–max normalization.

For Stress-Predict, the same features are computed by `Utility/Extraction_Cross_Dataset.py` and saved as `Labeled_npz/Features_Engineered/S{id}_eng_feat.npz`.

For every window *i* the triple `(Xᵢ, fᵢ, yᵢ)` — FFT features, engineered features, label — is kept strictly aligned.

---

## 5. Models

All models output 2 units with a sigmoid activation (binary task) and use Glorot-uniform initialization with a fixed seed. The hyperparameters below are the final values found with Optuna (§6.3).

### 5.1 Baseline CNN — `FFT_CNN.py`

Input: FFT matrix of shape `(num_signals, 210, 1)`.

```
Conv2D(128, 1×3, ReLU) → Dropout(0.40)
Conv2D(64, 1×3, ReLU) → MaxPool(1×2) → Dropout(0.24)
Conv2D(128, 1×3, ReLU) → Dropout(0.40) → MaxPool(1×2) → Dropout(0.40)
Flatten
Dense(64, ReLU) → Dropout(0.24)
Dense(32, ReLU) → Dropout(0.39)
Dense(2, sigmoid)
```

Optimizer **RMSprop** (lr ≈ 9.19e-4), binary cross-entropy loss. The 1×3 kernels convolve along the frequency axis of each signal.

### 5.2 Transformer — `FFT_Transformer.py`

The FFT features are fed as sequences to Transformer encoder blocks.

```
Encoder block (× num_transformer_blocks):
    LayerNorm → MultiHeadAttention → Dropout → + residual
    LayerNorm → Conv1D(ff_dim, 1, ReLU) → Dropout → Conv1D(d_model, 1) → + residual
GlobalAveragePooling1D
MLP: Dense(256, ReLU) → Dropout
Dense(2, sigmoid)
```

| Hyperparameter | Value |
|---|---|
| head_size | 128 |
| num_heads | 2 |
| ff_dim | 256 |
| num_transformer_blocks | 1 |
| mlp_units | [256] |
| dropout / mlp_dropout | 0.374 / 0.276 |
| learning rate | ≈ 1.75e-4 |

### 5.3 Multimodal Fusion CNN — `FFT_Fusion.py`

A dual-input network that performs **intermediate (feature-level) fusion**.

```
FFT branch (num_signals × 210 × 1)          Engineered branch (num_eng_features)
  Conv2D(32, 1×3) → Dropout(0.48)              Dense(32) → Dropout(0.21)
  Conv2D(64, 1×3) → MaxPool → Dropout(0.23)    Dense(64) → Dropout(0.30)
  Conv2D(64, 1×3) → MaxPool → Flatten
  Dropout(0.26)
                 └──────────── concatenate ────────────┘
                       Dense(128) → Dropout(0.32)
                       Dense(32)  → Dropout(0.28)
                       Dense(2, sigmoid)
```

Optimizer **Adam** (lr ≈ 4.54e-3), binary cross-entropy loss. The CNN branch learns low-level spectral patterns, while the dense branch uses physiologically meaningful high-level features.

---

## 6. Training and evaluation

### 6.1 Leave-One-Subject-Out (LOSO)
For each of the 15 WESAD subjects, one model is trained on the other 14 subjects and tested on the held-out subject. The subject order is fixed (no random split). Metrics are computed per fold and then averaged (mean ± std).

### 6.2 Training details
- Up to **100 epochs**, batch size **64**, 20% validation split.
- **EarlyStopping** on `val_loss` and **ModelCheckpoint** to keep the best model.
- **Class imbalance** is handled with class weights (`{0: 1, 1: weight_balance}`) and/or **focal loss** (`BinaryFocalCrossentropy`, γ = 2).
- Per-fold models are saved to:
  - Baseline CNN: `models/E4/wesad_binary_s{id}_100.h5`
  - Transformer: `transformer_models/E4/wesad_*_binary_s{id}_100.h5`
  - Fusion CNN: `models_hybrid/HybridCNN/fusion_s{id}_best.h5`

### 6.3 Hyperparameter tuning (Optuna)
Bayesian optimization with **Optuna** (`Utility/Finetunning/`), 30 trials per model, minimizing **validation loss** (30 epochs per trial).

| Model | Search space (main) |
|---|---|
| Baseline CNN | filters1–3 ∈ {32, 64, 128}; dense units ∈ {64, 128, 256} / {32, 64, 128}; dropouts 0.2–0.5; lr 1e-4–1e-2 (log); optimizer Adam / RMSprop; batch size ∈ {32, 50, 64} |
| Transformer | head_size ∈ {32, 64, 128}; num_heads ∈ {2, 4, 8}; ff_dim ∈ {64, 128, 256}; number of blocks; MLP units ∈ {64, 128, 256}; dropout and mlp_dropout 0.1–0.5; batch size ∈ {32, 50, 64} |
| Fusion CNN | CNN filters and dropouts; engineered-branch units and dropouts; fusion-layer units and dropouts (0.2–0.5); lr; optimizer |

### 6.4 Metrics

| Metric | Definition |
|---|---|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) |
| Precision | TP / (TP + FP) |
| Recall (Sensitivity) | TP / (TP + FN) |
| Specificity | TN / (TN + FP) |
| Balanced Accuracy | (Sensitivity + Specificity) / 2 |
| F1-score | 2 · Precision · Recall / (Precision + Recall) |
| ROC-AUC | Area under the ROC curve |
| PR-AUC | Area under the precision–recall curve (informative under class imbalance) |
| MCC | Matthews Correlation Coefficient, range [-1, 1] |
| Cross-Entropy | Log-loss of predicted probabilities (calibration) |

MCC, PR-AUC and Balanced Accuracy are reported alongside accuracy because the classes are imbalanced.

---

## 7. Running the pipeline

All scripts use **relative paths**, so run each one from the folder it is in (`cd` into it first). Folder names with spaces need quotes, e.g. `cd "Utility/Cross Dataset Evaluation"`.

| Step | Run from | Command | Main outputs |
|---|---|---|---|
| 0. Set up | project root | create a virtual environment, `pip install -r requirements.txt`, then `python download_datasets.py` | `wesad-…/versions/1/WESAD/`, `Stress-Predict-Dataset-main/` |
| 1. Engineered features (WESAD) | `Utility/` | `python FFT_Processing.py`<br>`python FFT_Processing_Cross.py` | `WESAD/Features_FFT_Normalized/S{id}_fft_feat.npz` (LOSO)<br>`WESAD/Features_FFT/S{id}_fft_feat.npz` (cross-dataset Fusion) |
| 2. LOSO training & evaluation | project root | `python FFT_CNN.py`<br>`python FFT_Transformer.py`<br>`python FFT_Fusion.py` | per-fold models in `models/E4/`, `transformer_models/E4/`, `models_hybrid/HybridCNN/`; metrics and plots |
| 3. Hyperparameter tuning *(optional)* | `Utility/Finetunning/` | `python Finetune_CNN.py`<br>`python Finetune_transformer.py`<br>`python Finetune_Fusion.py` | best hyperparameters (printed) |
| 4. Ablation study *(optional)* | `Utility/` | `python Ablation.py` | `models/ablation/{NO_X}_s{id}.h5`, metrics |
| 5. Demo / RAG | project root | `python RAG_CNN.py`<br>`python RAG_transformer.py`<br>`python RAG_Fusion.py` | console output |
| 6. Label Stress-Predict | `Utility/` | `python Labeling.py` | `Labeled_npz/S{id}_labeled.npz` |
| 7. Engineered features (Stress-Predict) | `Utility/` | `python Extraction_Cross_Dataset.py` | `Labeled_npz/Features_Engineered/S{id}_eng_feat.npz` |
| 8. Final models on all of WESAD | `Utility/Train/` | `python Train_CNN.py`<br>`python Train_Transformer.py`<br>`python Train_Fusion.py` | `models/wesad_binary_all_subjects.h5` + `models/CNN_fft_stats.pkl`<br>`transformer_models/wesad_binary_allsubjects.h5` + `transformer_fft_stats.pkl`<br>`models_hybrid/fusion_all_subjects.h5` + `wesad_fft_stats.pkl`, `wesad_feat_stats.pkl` |
| 9. Cross-dataset evaluation | `Utility/Cross Dataset Evaluation/` | `python Cross_Dataset_CNN.py`<br>`python Cross_Dataset_Transformer.py`<br>`python Cross_Dataset_Fusion.py` | metrics, confusion matrices |

**Dependencies between steps:** steps 2–5 need `Features_FFT_Normalized/` from step 1; the demos (step 5) need the per-fold models from step 2; `Train_Fusion.py` in step 8 needs `Features_FFT/` from step 1; step 9 needs steps 6, 7 and 8.

**Model folders:** the `Train_*` scripts save their normalization statistics (`.pkl`) into `models/`, `transformer_models/` and `models_hybrid/`. These folders are created by step 2; if you run step 8 first, create them yourself:

```bash
python -c "import os; [os.makedirs(d, exist_ok=True) for d in ('models', 'transformer_models', 'models_hybrid')]"
```

---

## 8. Cross-dataset evaluation

This is a harder test than cross-subject: the sensors' context, recording protocol, sampling procedure and population all change at once (**dataset shift**).

1. **Labeling** (`Utility/Labeling.py`): labels from `Improved_All_Combined_hr_rsp_binary.csv` are matched to each participant and **resampled to the length of each modality** (TEMP, ACC, EDA, BVP), so all channels are aligned in time. The result is saved as `Labeled_npz/S{id}_labeled.npz`.
2. **Same preprocessing** as for WESAD (resampling, windowing, FFT and engineered features); engineered features come from `Utility/Extraction_Cross_Dataset.py`.
3. **Normalization with the training statistics:** no per-subject min–max normalization is applied in this pipeline. The FFT and engineered features are z-score normalized; the evaluation data is standardized with the mean and standard deviation of the WESAD training set (saved as `.pkl` files), so no information from the test distribution leaks into the model.
4. **Final models** trained on all WESAD subjects (`Utility/Train/`) are applied **without fine-tuning** by the scripts in `Utility/Cross Dataset Evaluation/`.

---

## 9. Ablation study

`Utility/Ablation.py` retrains the Baseline CNN with one modality removed at a time (`NO_ACC`, `NO_BVP`, `NO_EDA`, `NO_TEMP`) and evaluated with the same LOSO protocol.

| Ablation | Acc | Prec | Rec | Spec | F1 | ROC-AUC | PR-AUC | MCC | BalAcc | CE |
|---|---|---|---|---|---|---|---|---|---|---|
| NO_ACC | 0.852 | 0.853 | 0.852 | 0.956 | 0.852 | 0.896 | 0.813 | 0.604 | 0.784 | 0.416 |
| NO_BVP | 0.881 | 0.879 | 0.879 | 0.930 | 0.879 | 0.936 | 0.871 | 0.699 | 0.838 | 0.358 |
| NO_EDA | 0.710 | 0.699 | 0.727 | 0.941 | 0.708 | 0.619 | 0.486 | 0.025 | 0.507 | 0.650 |
| NO_TEMP | 0.866 | 0.873 | 0.864 | 0.948 | 0.868 | 0.922 | 0.857 | 0.654 | 0.810 | 0.369 |

- **EDA** is the most critical signal: without it the model is close to chance (balanced accuracy 0.51, MCC 0.03).
- Removing **ACC** lowers balanced accuracy and ROC-AUC, so motion information matters too.
- Removing **BVP** slightly *improves* the Baseline CNN, suggesting its raw spectrum adds noise or redundancy for this model (HRV features from BVP are still valuable in the Fusion CNN).
- **TEMP** contributes complementary information and stabilizes predictions.

---

## 10. Demo / RAG interface

A console demo that simulates near-real-time analysis: it loads a trained model and processes a subject's data **window by window**. There is one script per architecture — `RAG_CNN.py`, `RAG_transformer.py` and `RAG_Fusion.py` — and each loads the per-fold models created by the matching `FFT_*.py` script.

For each window it shows:

1. **Prediction** — predicted class, ground-truth label and stress probability, e.g.
   ```
   Prediction: 1
   Ground Truth: 0
   Stress Probability: 0.996
   ```
2. **Signal contributions** (SHAP), e.g. `BVP: 10.84, TEMP: 9.67, EDA: 5.43, ACC_z: 2.05, ACC_y: 1.74, ACC_x: 1.73`.
3. **Dominant frequencies** of each signal (FFT) and their amplitudes.
4. **Per-signal assessment** — whether each signal shows stress-related patterns (compared with class templates), and motion intensity: high motion → increased activity/nervousness, low motion → stillness/possible fatigue.
5. **Engineered-feature explanation** (Fusion CNN only) — SHAP contributions of HRV features such as RMSSD, pNN50, mean RR and std RR, with the direction of their effect (e.g. `HRV_pNN50 → increases`, `HRV_RMSSD → decreases`), compared against thresholds.
6. **Physiological interpretation** — a short summary such as increased heart rate or electrodermal activity, known markers of sympathetic activation.
7. **Retrieval (RAG)** — a k-nearest-neighbours retriever built on all training windows returns the **most similar past windows** and their labels (e.g. `Label: 0, Label: 1, Label: 0`), so the prediction can be compared with similar known cases.

The CNN and Transformer demos only explain signals and spectra; HRV-level explanations need the engineered features used by the Fusion CNN.

---

## 11. Visualizations and interpretability

The training scripts generate automatically:
- **Confusion matrices** (overall), showing false positives and false negatives.
- **ROC curves** and **Precision–Recall curves**.
- **Permutation feature importance** per signal (and, for the Fusion CNN, separately for FFT and engineered features).
- **Integrated Gradients** and **saliency maps**, per subject and overall.
- Training/validation loss and accuracy curves.

---

## 12. Reproducibility

- A global seed (`SEED = 42`) is set for Python `random`, NumPy and TensorFlow, and `PYTHONHASHSEED` / `TF_DETERMINISTIC_OPS=1` are set. This fixes weight initialization, shuffling, batching, dropout masks and optimization steps.
- Deterministic GPU operations are enabled where possible.
- LOSO uses a fixed subject order instead of random splits.
- Small differences between runs (typically within about ±1% in the metrics) can still occur because of floating-point arithmetic, parallel GPU/CPU execution and FFT computations. They don't affect the comparison between architectures.

---

## 13. Results

### 13.1 Cross-subject (LOSO on WESAD)

| Model | Acc | Prec | Rec | Spec | F1 | ROC-AUC | PR-AUC | MCC | BalAcc | CE |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 0.8555 ± 0.0791 | 0.8570 ± 0.0779 | 0.8555 ± 0.0791 | 0.9123 ± 0.1101 | 0.8562 ± 0.0784 | 0.9297 ± 0.0833 | 0.8529 ± 0.1227 | 0.6632 ± 0.1856 | 0.8171 ± 0.1093 | 0.4286 ± 0.1312 |
| Transformer | 0.8903 ± 0.1248 | 0.8865 ± 0.1286 | 0.8902 ± 0.1320 | 0.9247 ± 0.0725 | 0.8883 ± 0.1300 | 0.9132 ± 0.1654 | 0.8375 ± 0.2189 | 0.7258 ± 0.3503 | 0.8684 ± 0.1843 | 0.3324 ± 0.2023 |
| **Fusion CNN** | **0.9411 ± 0.0553** | **0.9411 ± 0.0553** | **0.9411 ± 0.0553** | **0.9612 ± 0.0634** | **0.9411 ± 0.0553** | **0.9829 ± 0.0255** | **0.9636 ± 0.0586** | **0.8661 ± 0.1243** | **0.9273 ± 0.0707** | **0.1769 ± 0.1476** |

- **Baseline CNN:** good average separation (ROC-AUC 0.93) but unstable across subjects — accuracy drops to 0.57 on S14. It learns the relative ordering of the classes but not a decision threshold that holds for every person.
- **Transformer:** higher mean accuracy and MCC, and much better on hard subjects (S14: 0.57 → 0.95), but with extreme variation (negative MCC on some subjects), showing sensitivity to distribution shift and small per-subject sample sizes.
- **Fusion CNN:** best mean performance **and** the lowest variance — no subject collapses and several are classified perfectly. Compared with the Baseline CNN, accuracy improves by about 8.6 percentage points and MCC by about 30.6% (0.66 → 0.87), and cross-entropy drops from 0.43 to 0.18 (better-calibrated probabilities).

### 13.2 Cross-dataset (WESAD → Stress-Predict)

| Model | Loss | Acc | Prec | Rec | BalAcc | ROC-AUC | PR-AUC | MCC |
|---|---|---|---|---|---|---|---|---|
| Transformer | 0.2086 | 0.5770 | 0.5791 | 0.5502 | 0.5948 | 0.6032 | 0.4011 | 0.1783 |
| Fusion CNN | 1.1869 | 0.6404 | 0.6380 | 0.6463 | 0.6099 | 0.6558 | 0.4737 | 0.2078 |
| **CNN** (focal loss + FFT normalization) | 0.7372 | **0.6930** | **0.6921** | **0.6865** | 0.6088 | **0.7041** | **0.5008** | **0.2454** |

- All models drop sharply (accuracy ≈ 0.58–0.69, MCC < 0.25): generalizing across datasets is much harder than across people.
- The **Transformer** drops the most and is biased toward the negative class, showing strong dependence on the statistics of the training data.
- The **Fusion CNN** keeps a better precision–recall balance, but its balanced accuracy (≈ 0.61) shows part of its knowledge is dataset-specific.
- The **CNN** transfers best: **spectral features are more transferable** than temporal patterns, and focal loss reduces the effect of the class imbalance that grows when the population changes.

### 13.3 Interpretation

Generalization in wearable systems is **hierarchical**: first across users, then — much harder — across datasets. Multimodal fusion mainly solves the first problem by suppressing each person's individual physiological signature. The second requires representations that don't depend on the measurement unit and recording protocol, where frequency-domain features and imbalance-robust losses help most. Truly portable systems need multimodal learning **and** domain-invariant features, not just bigger architectures.

---

## 14. Limitations

1. **Laboratory data:** WESAD induces stress with fixed protocols (TSST), which limits ecological validity and partly explains the cross-dataset drop.
2. **Small population** (15 subjects) with little demographic diversity; models may learn population-specific patterns.
3. **Binary labels** simplify stress, which is continuous; merging baseline and amusement into "non-stress" may make the model learn activity differences rather than pure stress.
4. **Label timing:** resampling signals of different rates introduces timing uncertainty, and physiological responses (especially EDA) lag behind the label (label noise).
5. **Domain shift:** normalizing with training statistics prevents leakage but doesn't remove the shift caused by different sensors and sampling rates.
6. **Offline evaluation:** real-world streaming data includes motion artifacts, sensor displacement and signal loss.
7. **Fixed-length windows** assume a stress duration and may miss transitions (stress onset and recovery).

This is **not a medical device**; results reflect a controlled experimental setting.

---

## 15. Future work

- **Real-time monitoring:** low-latency sliding windows, fast spectral feature extraction, dynamic threshold calibration, detection of stress onset/recovery, adaptive filtering, signal quality indices, and temporal smoothing (e.g. Hidden Markov Models on top of predictions).
- **Edge deployment** on smartwatches, smartphones or microcontrollers for low latency, privacy and energy efficiency, using pruning, 8-bit quantization, knowledge distillation and efficient CNN architectures.
- **Multimodal mental-health assessment:** more classes (e.g. baseline / stress / amusement / meditation), continuous stress levels, fatigue and other indicators, real-life data, more diverse populations and real-time evaluation.
