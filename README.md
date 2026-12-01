# Biometric Analysis from Wearables for Detecting Stress, Fatigue & Mental Health Indicators with Deep Learning

Deep learning pipeline for detecting **stress** (stress vs. non-stress) from wrist-worn wearable sensor signals — accelerometer (ACC), blood volume pulse (BVP), electrodermal activity (EDA) and skin temperature (TEMP) — with physiological interpretation of each prediction and indicators related to fatigue and mental well-being.

The project compares three architectures — a **Baseline CNN**, a **Transformer** and a **Multimodal Fusion CNN** — under two strict evaluation protocols: **cross-subject** (Leave-One-Subject-Out on WESAD) and **cross-dataset** (trained on WESAD, tested on Stress-Predict). It also includes an ablation study per sensor modality and a small demo with explainability (SHAP) and retrieval of similar examples (RAG).

> This repository accompanies the undergraduate thesis *"Biometric Analysis from Wearables for Detecting Stress, Fatigue & Mental Health Indicators with Deep Learning"* (Department of Informatics, University of Western Macedonia, 2026).

For full technical details see the **[documentation](docs/DOCUMENTATION.md)**.

---

## Highlights

- **Spectral + physiological representation**: FFT features from overlapping sub-windows combined with engineered features (HRV, EDA tonic/phasic, temperature and motion statistics).
- **Three model families**: 2D-CNN on FFT spectra, Transformer encoder on spectral sequences, and a dual-input Fusion CNN (FFT branch + engineered-feature branch).
- **Rigorous evaluation**: Leave-One-Subject-Out cross-validation, cross-dataset transfer, and 10 complementary metrics (Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC, MCC, Balanced Accuracy, Cross-Entropy).
- **Hyperparameter tuning** with Optuna (Bayesian optimization).
- **Interpretability**: confusion matrices, ROC/PR curves, permutation feature importance, Integrated Gradients, saliency maps, SHAP.
- **Demo / RAG interface** that simulates near-real-time prediction window by window and explains each decision.

## Results

### Cross-subject (LOSO on WESAD, 15 subjects, mean ± std)

| Model | Accuracy | F1 | ROC-AUC | PR-AUC | MCC | Balanced Acc. |
|---|---|---|---|---|---|---|
| Baseline CNN | 0.856 ± 0.079 | 0.856 ± 0.078 | 0.930 ± 0.083 | 0.853 ± 0.123 | 0.663 ± 0.186 | 0.817 ± 0.109 |
| Transformer | 0.890 ± 0.125 | 0.888 ± 0.130 | 0.913 ± 0.165 | 0.838 ± 0.219 | 0.726 ± 0.350 | 0.868 ± 0.184 |
| **Fusion CNN** | **0.941 ± 0.055** | **0.941 ± 0.055** | **0.983 ± 0.026** | **0.964 ± 0.059** | **0.866 ± 0.124** | **0.927 ± 0.071** |

### Cross-dataset (trained on WESAD → tested on Stress-Predict)

| Model | Accuracy | Balanced Acc. | ROC-AUC | PR-AUC | MCC |
|---|---|---|---|---|---|
| Transformer | 0.577 | 0.595 | 0.603 | 0.401 | 0.178 |
| Fusion CNN | 0.640 | 0.610 | 0.656 | 0.474 | 0.208 |
| **CNN** (focal loss, FFT normalization) | **0.693** | 0.609 | **0.704** | **0.501** | **0.245** |

**Key findings**
- Fusing spectral and engineered features gives the best and most stable cross-subject performance — no subject collapses.
- Generalizing across datasets is much harder than across people: all models drop to ~0.58–0.69 accuracy, and spectral (FFT) features transfer best.
- In the ablation study, removing **EDA** hurts the most (accuracy 0.71, balanced accuracy 0.51), confirming it as the key stress biomarker.

## Datasets

| Dataset | Subjects | Device | Source |
|---|---|---|---|
| [WESAD](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html) | 15 (S2–S17, no S1/S12) | Empatica E4 (wrist) + RespiBAN (chest) | Kaggle mirror: `orvile/wesad-wearable-stress-affect-detection-dataset` |
| [Stress-Predict](https://github.com/italha-d/Stress-Predict-Dataset) | 35 (S01–S35) | Empatica E4 (wrist) | GitHub: `italha-d/Stress-Predict-Dataset` |

Only the **wrist (Empatica E4)** signals are used, so both datasets share the same modalities. Labels are binarized: **stress = 1**, **baseline + amusement = 0**.

The datasets are **not included** in this repository. Download them with:

```bash
python download_datasets.py
```

This creates, in the project folder:

```
wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD/
Stress-Predict-Dataset-main/
```

## Installation

Requires **Python 3.9–3.11** (TensorFlow 2.12). A GPU is recommended but not required.

The repository doesn't include a virtual environment, so create your own and install the dependencies from `requirements.txt`:

```bash
git clone https://github.com/Svarnik0/Stress-Detection-from-Wearable-Biometric-Data-Using-Deep-Learning.git
cd Stress-Detection-from-Wearable-Biometric-Data-Using-Deep-Learning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python download_datasets.py
```

Main libraries: TensorFlow/Keras, NumPy, SciPy, pandas, scikit-learn, NeuroKit2, Optuna, SHAP, Matplotlib, Seaborn, kagglehub.

## Usage

The scripts use relative paths, so **run each script from the folder it is in**. The full order and the outputs of each step are in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md#7-running-the-pipeline).

```bash
# 1. Engineered features for WESAD
cd Utility
python FFT_Processing.py         # min–max normalized → Features_FFT_Normalized/ (LOSO)
python FFT_Processing_Cross.py   # unnormalized → Features_FFT/ (cross-dataset Fusion)
cd ..

# 2. Training & Leave-One-Subject-Out evaluation
python FFT_CNN.py           # Baseline CNN
python FFT_Transformer.py   # Transformer
python FFT_Fusion.py        # Multimodal Fusion CNN

# 3. Demo / RAG interface (uses the models from step 2)
python RAG_CNN.py           # or RAG_transformer.py / RAG_Fusion.py
```

Each training script trains one model per held-out subject, saves the models, prints per-fold and mean metrics and generates the plots. The demo streams the windows of a subject through a trained model and prints the prediction, stress probability, per-signal contributions (SHAP), dominant frequencies, a physiological interpretation and the labels of the most similar training windows.

The `Utility/` folder contains the remaining experiments: hyperparameter tuning (`Finetunning/`), the ablation study, labeling and feature extraction for Stress-Predict, training of the final models on all of WESAD (`Train/`) and cross-dataset evaluation (`Cross Dataset Evaluation/`).

> Trained model files (`.h5`) are not tracked in the repository. They are created when you run the training scripts.

## Project structure

```
.
├── FFT_CNN.py                     # Baseline CNN — LOSO training, evaluation, plots
├── FFT_Transformer.py             # Transformer — LOSO training, evaluation, plots
├── FFT_Fusion.py                  # Fusion CNN (FFT + engineered features)
├── RAG_CNN.py                     # Demo / RAG interface — Baseline CNN
├── RAG_transformer.py             # Demo / RAG interface — Transformer
├── RAG_Fusion.py                  # Demo / RAG interface — Fusion CNN
├── download_datasets.py           # Downloads WESAD and Stress-Predict
├── requirements.txt
├── docs/
│   └── DOCUMENTATION.md           # Full technical documentation
└── Utility/
    ├── FFT_Processing.py          # Engineered features for WESAD
    ├── FFT_Processing_Cross.py    # Engineered features for WESAD without min–max (cross-dataset)
    ├── Ablation.py                # Ablation study per modality
    ├── Labeling.py                # Labels the Stress-Predict recordings
    ├── Extraction_Cross_Dataset.py  # Engineered features for Stress-Predict
    ├── Finetunning/               # Optuna tuning: Finetune_CNN / _transformer / _Fusion
    ├── Train/                     # Final models on all of WESAD: Train_CNN / _Transformer / _Fusion
    └── Cross Dataset Evaluation/  # Cross_Dataset_CNN / _Transformer / _Fusion
```

Created when running the pipeline (not tracked):

```
wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD/
├── Features_FFT_Normalized/       # S{id}_fft_feat.npz — engineered features, min–max normalized signals (LOSO)
└── Features_FFT/                  # S{id}_fft_feat.npz — engineered features, unnormalized signals (cross-dataset)
Stress-Predict-Dataset-main/
Labeled_npz/                       # S{id}_labeled.npz + Features_Engineered/
models/                            # E4/ (Baseline CNN per fold), ablation/, final CNN model
transformer_models/                # E4/ (Transformer per fold), final model + stats
models_hybrid/                     # HybridCNN/ (Fusion per fold), final model + stats
```

## Limitations

- WESAD is a **laboratory** dataset with induced stress (TSST); real-life stress may look different.
- Small and demographically narrow population (15 subjects).
- Binary labels simplify stress, which is a continuous state; physiological responses (especially EDA) lag behind labels.
- Evaluation is **offline**; real-time use would face motion artifacts and signal loss.
- **Not a medical device.** Results are for research purposes only.

## Citation

If you use this code or build on this work, please cite the thesis:

> N. Svarnas, *Biometric Analysis from Wearables for Detecting Stress, Fatigue & Mental Health Indicators with Deep Learning*, Undergraduate thesis, Department of Informatics, University of Western Macedonia, Kastoria, Greece, 2026. Supervisor: E. Karvounis.

```bibtex
@thesis{svarnas2026stress,
  author      = {Svarnas, Nikolaos},
  title       = {Biometric Analysis from Wearables for Detecting Stress, Fatigue \& Mental Health Indicators with Deep Learning},
  type        = {Undergraduate thesis},
  institution = {Department of Informatics, University of Western Macedonia},
  address     = {Kastoria, Greece},
  year        = {2026},
  note        = {Supervisor: Evangelos Karvounis. Code: https://github.com/Svarnik0/Stress-Detection-from-Wearable-Biometric-Data-Using-Deep-Learning}
}
```

Please also cite the datasets used:

- P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, K. Van Laerhoven. *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection.* Proceedings of the 20th ACM International Conference on Multimodal Interaction (ICMI), 2018. https://doi.org/10.1145/3242969.3242985
- T. Iqbal, A. J. Simpkin, D. Roshan, N. Glynn, J. Killilea, J. Walsh, G. Molloy, S. Ganly, H. Ryman, E. Coen, A. Elahi, W. Wijns, A. Shahzad. *Stress Monitoring Using Wearable Sensors: A Pilot Study and Stress-Predict Dataset.* Sensors 22(21):8135, 2022. https://doi.org/10.3390/s22218135
- T. Iqbal, A. Elahi, S. Ganly, W. Wijns, A. Shahzad. *Photoplethysmography-Based Respiratory Rate Estimation Algorithm for Health Monitoring Applications.* Journal of Medical and Biological Engineering 42(2):242–252, 2022. https://doi.org/10.1007/s40846-022-00700-z

The datasets keep their own licenses and terms of use (WESAD: academic, non-commercial use).

## Author

**Nikolaos Svarnas** — Department of Informatics, University of Western Macedonia, Kastoria
Supervisor: **Evangelos Karvounis**, Associate Professor
