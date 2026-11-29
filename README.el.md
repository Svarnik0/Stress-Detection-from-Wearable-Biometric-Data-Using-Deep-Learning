# Ανίχνευση Στρες από Βιομετρικά Δεδομένα Wearables με Deep Learning

[English](README.md) | **Ελληνικά**

Pipeline βαθιάς μάθησης για την ανίχνευση **στρες** (stress έναντι non-stress) από σήματα φορητού αισθητήρα καρπού — επιταχυνσιόμετρο (ACC), παλμό όγκου αίματος (BVP), ηλεκτροδερμική δραστηριότητα (EDA) και θερμοκρασία δέρματος (TEMP) — με φυσιολογική ερμηνεία κάθε πρόβλεψης και ενδείξεις που σχετίζονται με την κόπωση και την ψυχική ευεξία.

Το project συγκρίνει τρεις αρχιτεκτονικές — ένα **Baseline CNN**, έναν **Transformer** και ένα **Multimodal Fusion CNN** — σε δύο αυστηρά πρωτόκολλα αξιολόγησης: **cross-subject** (Leave-One-Subject-Out στο WESAD) και **cross-dataset** (εκπαίδευση στο WESAD, αξιολόγηση στο Stress-Predict). Περιλαμβάνει επίσης ablation study ανά αισθητήρα και ένα απλό demo με ερμηνευσιμότητα (SHAP) και ανάκτηση παρόμοιων παραδειγμάτων (RAG).

> Το αποθετήριο συνοδεύει την πτυχιακή εργασία *«Ανάλυση Βιομετρικών από Wearables για Ανίχνευση Stress, Κόπωσης & Δεικτών Ψυχικής Υγείας με Deep Learning»* (Τμήμα Πληροφορικής, Πανεπιστήμιο Δυτικής Μακεδονίας, 2026).

Για όλες τις τεχνικές λεπτομέρειες δείτε την **[τεκμηρίωση](docs/DOCUMENTATION.md)** (στα αγγλικά).

---

## Κύρια σημεία

- **Φασματική + φυσιολογική αναπαράσταση**: χαρακτηριστικά FFT από επικαλυπτόμενα υποπαράθυρα σε συνδυασμό με engineered χαρακτηριστικά (HRV, tonic/phasic EDA, στατιστικά θερμοκρασίας και κίνησης).
- **Τρεις οικογένειες μοντέλων**: 2D-CNN σε φάσματα FFT, Transformer encoder σε φασματικές ακολουθίες και Fusion CNN διπλής εισόδου (κλάδος FFT + κλάδος engineered χαρακτηριστικών).
- **Αυστηρή αξιολόγηση**: Leave-One-Subject-Out cross-validation, cross-dataset μεταφορά και 10 συμπληρωματικές μετρικές (Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC, MCC, Balanced Accuracy, Cross-Entropy).
- **Βελτιστοποίηση υπερπαραμέτρων** με Optuna (Bayesian optimization).
- **Ερμηνευσιμότητα**: confusion matrices, καμπύλες ROC/PR, permutation feature importance, Integrated Gradients, saliency maps, SHAP.
- **Demo / RAG interface** που προσομοιώνει πρόβλεψη σχεδόν πραγματικού χρόνου ανά παράθυρο και εξηγεί κάθε απόφαση.

## Αποτελέσματα

### Cross-subject (LOSO στο WESAD, 15 υποκείμενα, μέσος όρος ± τυπική απόκλιση)

| Μοντέλο | Accuracy | F1 | ROC-AUC | PR-AUC | MCC | Balanced Acc. |
|---|---|---|---|---|---|---|
| Baseline CNN | 0.856 ± 0.079 | 0.856 ± 0.078 | 0.930 ± 0.083 | 0.853 ± 0.123 | 0.663 ± 0.186 | 0.817 ± 0.109 |
| Transformer | 0.890 ± 0.125 | 0.888 ± 0.130 | 0.913 ± 0.165 | 0.838 ± 0.219 | 0.726 ± 0.350 | 0.868 ± 0.184 |
| **Fusion CNN** | **0.941 ± 0.055** | **0.941 ± 0.055** | **0.983 ± 0.026** | **0.964 ± 0.059** | **0.866 ± 0.124** | **0.927 ± 0.071** |

### Cross-dataset (εκπαίδευση στο WESAD → αξιολόγηση στο Stress-Predict)

| Μοντέλο | Accuracy | Balanced Acc. | ROC-AUC | PR-AUC | MCC |
|---|---|---|---|---|---|
| Transformer | 0.577 | 0.595 | 0.603 | 0.401 | 0.178 |
| Fusion CNN | 0.640 | 0.610 | 0.656 | 0.474 | 0.208 |
| **CNN** (focal loss, FFT normalization) | **0.693** | 0.609 | **0.704** | **0.501** | **0.245** |

**Βασικά ευρήματα**
- Η συγχώνευση φασματικών και engineered χαρακτηριστικών δίνει την καλύτερη και πιο σταθερή απόδοση cross-subject — κανένα υποκείμενο δεν «καταρρέει».
- Η γενίκευση μεταξύ datasets είναι πολύ δυσκολότερη από τη γενίκευση μεταξύ ατόμων: όλα τα μοντέλα πέφτουν σε accuracy ~0.58–0.69, με τα φασματικά (FFT) χαρακτηριστικά να μεταφέρονται καλύτερα.
- Στο ablation study, η αφαίρεση του **EDA** προκαλεί τη μεγαλύτερη πτώση (accuracy 0.71, balanced accuracy 0.51), επιβεβαιώνοντας ότι είναι ο βασικός βιοδείκτης στρες.

## Datasets

| Dataset | Υποκείμενα | Συσκευή | Πηγή |
|---|---|---|---|
| [WESAD](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html) | 15 (S2–S17, χωρίς S1/S12) | Empatica E4 (καρπός) + RespiBAN (στήθος) | Kaggle: `orvile/wesad-wearable-stress-affect-detection-dataset` |
| [Stress-Predict](https://github.com/italha-d/Stress-Predict-Dataset) | 35 (S01–S35) | Empatica E4 (καρπός) | GitHub: `italha-d/Stress-Predict-Dataset` |

Χρησιμοποιούνται μόνο τα σήματα **καρπού (Empatica E4)**, ώστε τα δύο datasets να έχουν τις ίδιες τροπικότητες. Οι ετικέτες είναι δυαδικές: **stress = 1**, **baseline + amusement = 0**.

Τα datasets **δεν περιλαμβάνονται** στο αποθετήριο. Κατεβάστε τα με:

```bash
python download_datasets.py
```

Δημιουργούνται, στον φάκελο του project:

```
wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD/
Stress-Predict-Dataset-main/
```

## Εγκατάσταση

Απαιτείται **Python 3.9–3.11** (TensorFlow 2.12). Συνιστάται GPU, αλλά δεν είναι απαραίτητη.

Το αποθετήριο δεν περιλαμβάνει virtual environment, οπότε δημιουργήστε το δικό σας και εγκαταστήστε τις βιβλιοθήκες από το `requirements.txt`:

```bash
git clone https://github.com/Svarnik0/Stress-Detection-from-Wearable-Biometric-Data-Using-Deep-Learning.git
cd Stress-Detection-from-Wearable-Biometric-Data-Using-Deep-Learning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python download_datasets.py
```

Κύριες βιβλιοθήκες: TensorFlow/Keras, NumPy, SciPy, pandas, scikit-learn, NeuroKit2, Optuna, SHAP, Matplotlib, Seaborn, kagglehub.

## Χρήση

Τα scripts χρησιμοποιούν σχετικές διαδρομές (relative paths), οπότε **κάθε script εκτελείται μέσα από τον φάκελο στον οποίο βρίσκεται**. Η πλήρης σειρά και τα αρχεία που παράγει κάθε βήμα περιγράφονται στο [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md#7-running-the-pipeline).

```bash
# 1. Engineered χαρακτηριστικά για το WESAD
cd Utility
python FFT_Processing.py         # min–max κανονικοποίηση → Features_FFT_Normalized/ (LOSO)
python FFT_Processing_Cross.py   # χωρίς κανονικοποίηση → Features_FFT/ (cross-dataset Fusion)
cd ..

# 2. Εκπαίδευση & αξιολόγηση Leave-One-Subject-Out
python FFT_CNN.py           # Baseline CNN
python FFT_Transformer.py   # Transformer
python FFT_Fusion.py        # Multimodal Fusion CNN

# 3. Demo / RAG interface (χρησιμοποιεί τα μοντέλα του βήματος 2)
python RAG_CNN.py           # ή RAG_transformer.py / RAG_Fusion.py
```

Κάθε script εκπαίδευσης εκπαιδεύει ένα μοντέλο ανά υποκείμενο αξιολόγησης, αποθηκεύει τα μοντέλα, εμφανίζει τις μετρικές ανά fold και τον μέσο όρο και δημιουργεί τα διαγράμματα. Το demo επεξεργάζεται διαδοχικά τα παράθυρα ενός υποκειμένου με ένα εκπαιδευμένο μοντέλο και εμφανίζει την πρόβλεψη, την πιθανότητα στρες, τη συμβολή κάθε σήματος (SHAP), τις κυρίαρχες συχνότητες, μια φυσιολογική ερμηνεία και τις ετικέτες των πιο παρόμοιων παραθύρων εκπαίδευσης.

Ο φάκελος `Utility/` περιέχει τα υπόλοιπα πειράματα: βελτιστοποίηση υπερπαραμέτρων (`Finetunning/`), το ablation study, labeling και εξαγωγή χαρακτηριστικών για το Stress-Predict, εκπαίδευση των τελικών μοντέλων σε όλο το WESAD (`Train/`) και cross-dataset αξιολόγηση (`Cross Dataset Evaluation/`).

> Τα εκπαιδευμένα μοντέλα (`.h5`) δεν περιλαμβάνονται στο αποθετήριο. Δημιουργούνται όταν εκτελεστούν τα scripts εκπαίδευσης.

## Δομή του project

```
.
├── FFT_CNN.py                     # Baseline CNN — εκπαίδευση LOSO, αξιολόγηση, διαγράμματα
├── FFT_Transformer.py             # Transformer — εκπαίδευση LOSO, αξιολόγηση, διαγράμματα
├── FFT_Fusion.py                  # Fusion CNN (FFT + engineered χαρακτηριστικά)
├── RAG_CNN.py                     # Demo / RAG interface — Baseline CNN
├── RAG_transformer.py             # Demo / RAG interface — Transformer
├── RAG_Fusion.py                  # Demo / RAG interface — Fusion CNN
├── download_datasets.py           # Κατέβασμα WESAD και Stress-Predict
├── requirements.txt
├── docs/
│   └── DOCUMENTATION.md           # Πλήρης τεχνική τεκμηρίωση
└── Utility/
    ├── FFT_Processing.py          # Engineered χαρακτηριστικά για το WESAD
    ├── FFT_Processing_Cross.py    # Engineered χαρακτηριστικά για το WESAD χωρίς min–max (cross-dataset)
    ├── Ablation.py                # Ablation study ανά τροπικότητα
    ├── Labeling.py                # Ετικέτες για τις καταγραφές του Stress-Predict
    ├── Extraction_Cross_Dataset.py  # Engineered χαρακτηριστικά για το Stress-Predict
    ├── Finetunning/               # Βελτιστοποίηση με Optuna: Finetune_CNN / _transformer / _Fusion
    ├── Train/                     # Τελικά μοντέλα σε όλο το WESAD: Train_CNN / _Transformer / _Fusion
    └── Cross Dataset Evaluation/  # Cross_Dataset_CNN / _Transformer / _Fusion
```

Δημιουργούνται κατά την εκτέλεση (δεν περιλαμβάνονται):

```
wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD/
├── Features_FFT_Normalized/       # S{id}_fft_feat.npz — engineered χαρακτηριστικά, min–max κανονικοποιημένα σήματα (LOSO)
└── Features_FFT/                  # S{id}_fft_feat.npz — engineered χαρακτηριστικά, μη κανονικοποιημένα σήματα (cross-dataset)
Stress-Predict-Dataset-main/
Labeled_npz/                       # S{id}_labeled.npz + Features_Engineered/
models/                            # E4/ (Baseline CNN ανά fold), ablation/, τελικό μοντέλο CNN
transformer_models/                # E4/ (Transformer ανά fold), τελικό μοντέλο + στατιστικά
models_hybrid/                     # HybridCNN/ (Fusion ανά fold), τελικό μοντέλο + στατιστικά
```

## Περιορισμοί

- Το WESAD είναι **εργαστηριακό** dataset με προκλημένο στρες (TSST)· το στρες της καθημερινότητας μπορεί να διαφέρει.
- Μικρός και δημογραφικά περιορισμένος πληθυσμός (15 υποκείμενα).
- Οι δυαδικές ετικέτες απλοποιούν το στρες, που είναι συνεχές φαινόμενο· οι φυσιολογικές αποκρίσεις (ιδίως το EDA) καθυστερούν σε σχέση με τις ετικέτες.
- Η αξιολόγηση έγινε **offline**· σε πραγματικό χρόνο θα υπήρχαν motion artifacts και απώλειες σήματος.
- **Δεν αποτελεί ιατρική συσκευή.** Τα αποτελέσματα προορίζονται μόνο για ερευνητική χρήση.

## Αναφορά

Αν χρησιμοποιήσετε τον κώδικα, παρακαλούμε αναφέρετε την πτυχιακή εργασία και τα αρχικά datasets:

- P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, K. Van Laerhoven. *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection.* ICMI 2018.
- T. Iqbal et al. *Stress Monitoring Using Wearable Sensors: A Pilot Study and Stress-Predict Dataset.* Sensors 22(21):8135, 2022. https://doi.org/10.3390/s22218135
- T. Iqbal et al. *Photoplethysmography-Based Respiratory Rate Estimation Algorithm for Health Monitoring Applications.* J. Med. Biol. Eng. 42(2):242–252, 2022. https://doi.org/10.1007/s40846-022-00700-z

Τα datasets διέπονται από τις δικές τους άδειες και όρους χρήσης (WESAD: ακαδημαϊκή, μη εμπορική χρήση).

## Συγγραφέας

**Νικόλαος Σβάρνας** — Τμήμα Πληροφορικής, Πανεπιστήμιο Δυτικής Μακεδονίας, Καστοριά
Επιβλέπων: **Ευάγγελος Καρβούνης**, Αναπληρωτής Καθηγητής
