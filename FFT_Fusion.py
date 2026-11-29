import os
import random
import pickle
import numpy as np
import pandas as pd
import scipy.signal
from scipy import signal
from scipy.fft import fft, fftfreq
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, concatenate, LayerNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    log_loss, precision_score, recall_score, accuracy_score, f1_score
)


# =========================
# Config
# =========================
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.config.experimental.enable_op_determinism()

DATA_PATH = "wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"
FEATURES_PATH = os.path.join(DATA_PATH, "Features_FFT_Normalized")  # engineered features (already window-aligned)
SUBJECT_IDS = [2,3,4,5,6,7,8,9,10,11,13,14,15,16,17]

# ======================================
# GLOBAL ENGINEERED FEATURE FILTER
# ======================================
features_to_remove = ["EDA_phasic_dummy"]

npz_file = os.path.join(FEATURES_PATH, f"S{SUBJECT_IDS[0]}_fft_feat.npz")
eng_feature_names = np.load(npz_file)["feature_names"].tolist()

keep_indices = [i for i, f in enumerate(eng_feature_names) if f not in features_to_remove]

eng_feature_names = [eng_feature_names[i] for i in keep_indices]

print("Using", len(keep_indices), "engineered features")

FS = 64
SIGNAL_SUBWINDOW_SECONDS = {
    "ACC_x": 7, "ACC_y": 7, "ACC_z": 7,
    "BVP": 30, "EDA": 30, "TEMP": 35
}
NUM_OUTPUT_CLASS = 2
NUM_SIGNALS = 6
NUM_FFT_BINS = 210
NUM_EPOCHS = 100
BATCH_SIZE = 64

# =========================
# Utilities
# =========================
def filter_signal(data, srate, lowcut=None, highcut=None):
    if lowcut is not None and highcut is not None:
        btype, order = 'bandpass', 4
        nyq = 0.5 * srate
        cutoff = [lowcut / nyq, highcut / nyq]
    elif lowcut is not None:
        btype, order = 'highpass', 2
        nyq = 0.5 * srate
        cutoff = lowcut / nyq
    elif highcut is not None:
        btype, order = 'lowpass', 2
        nyq = 0.5 * srate
        cutoff = highcut / nyq
    else:
        return data
    b, a = signal.butter(order, cutoff, btype=btype)
    return signal.filtfilt(b, a, data, axis=0)


def most_common(lst):
    return max(set(lst), key=lst.count)


def create_windows(df, window_sec=60, fs=FS):
    window_len = fs * window_sec
    windows, labels = [], []
    for start in range(0, len(df), window_len):
        w = df.iloc[start:start + window_len]
        if len(w) == window_len:
            windows.append(w)
            labels.append(int(most_common(w["label"].tolist())))
    return windows, labels


def create_subwindows(window, signal_name, duration_sec):
    sub_len = FS * duration_sec
    shift = int(FS * 0.25)  # 250 ms shift
    window_len = FS * 60

    subwindows = []
    for start in range(0, window_len, shift):
        if start + sub_len <= window_len:
            subwindows.append(window[signal_name].iloc[start:start + sub_len])
    return subwindows


# =========================
# FFT (MATCHES CLASSICAL CNN)
# =========================
def fft_subwindows(subwindows, duration_sec, fs):
    freqs_all = []
    amps_all = []

    N = fs * duration_sec

    for sw in subwindows:
        y = np.asarray(sw)
        yf = fft(y)
        freqs = fftfreq(N, 1 / fs)

        half = N // 2
        amps = np.abs(yf[:half])
        freqs = np.abs(freqs[:half])

        # Sort by descending amplitude (classical CNN behavior)
        idx = amps.argsort()[::-1]
        amps_all.append(amps[idx])
        freqs_all.append(freqs[idx])

    return np.asarray(freqs_all), np.asarray(amps_all)


def average_fft_over_subwindows(amps):
    return np.mean(amps, axis=0)


# =========================
# Subject class
# =========================
class Subject:
    def __init__(self, subject_number):
        self.name = f"S{subject_number}"
        file_path = os.path.join(DATA_PATH, self.name, f"{self.name}.pkl")
        with open(file_path, "rb") as f:
            self.data = pickle.load(f, encoding="latin1")
        self.labels = self.data["label"]

    def get_wrist_df(self):
        wrist = self.data["signal"]["wrist"]

        bvp = filter_signal(wrist["BVP"][:, 0], 64, lowcut=0.5, highcut=8)
        eda = filter_signal(wrist["EDA"][:, 0], 4, lowcut=0.05, highcut=1)
        temp = filter_signal(wrist["TEMP"][:, 0], 4, lowcut=0.01, highcut=0.5)
        acc_x = filter_signal(wrist["ACC"][:, 0], 32, highcut=10)
        acc_y = filter_signal(wrist["ACC"][:, 1], 32, highcut=10)
        acc_z = filter_signal(wrist["ACC"][:, 2], 32, highcut=10)

        # Upsample everything to 64 Hz
        n = len(bvp)
        eda = scipy.signal.resample(eda, n)
        temp = scipy.signal.resample(temp, n)
        acc_x = scipy.signal.resample(acc_x, n)
        acc_y = scipy.signal.resample(acc_y, n)
        acc_z = scipy.signal.resample(acc_z, n)

        df = pd.DataFrame({
            "BVP": bvp,
            "EDA": eda,
            "TEMP": temp,
            "ACC_x": acc_x,
            "ACC_y": acc_y,
            "ACC_z": acc_z
        })

        label_df = pd.DataFrame(self.labels, columns=["label"])
        label_df.index = pd.to_datetime(np.arange(len(label_df)) / 700, unit="s")
        df.index = pd.to_datetime(np.arange(len(df)) / FS, unit="s")
        df = df.join(label_df, how="left")
        df["label"] = df["label"].fillna(method="ffill")

        df = df[~df["label"].isin([0, 4, 5, 6, 7])]
        df["label"] = df["label"].replace({1: 0, 2: 1, 3: 0})
        df.reset_index(drop=True, inplace=True)

        # Min-max normalize per subject
        df = (df - df.min()) / (df.max() - df.min())

        return df


# =========================
# Load engineered features
# =========================
def load_engineered_features(subject_id):
    npz_file = os.path.join(FEATURES_PATH, f"S{subject_id}_fft_feat.npz")
    data = np.load(npz_file)
    return data["X_feat"], data["y"]


# =========================
# Precompute FFT per subject (ONCE)
# =========================
def create_fft_subject_data(subject_ids):
    subject_fft = {}

    for sid in subject_ids:
        print(f"Precomputing FFT features for S{sid}")
        sub = Subject(sid)
        df = sub.get_wrist_df()
        windows, labels = create_windows(df, window_sec=60, fs=FS)

        X = []
        for w in windows:
            signal_features = []
            for signal_name, duration_sec in SIGNAL_SUBWINDOW_SECONDS.items():
                subwindows = create_subwindows(w, signal_name, duration_sec)
                _, amps = fft_subwindows(subwindows, duration_sec, FS)
                avg_amps = average_fft_over_subwindows(amps)[:NUM_FFT_BINS]
                signal_features.append(avg_amps)
            X.append(np.array(signal_features))

        subject_fft[sid] = {
            "X": np.asarray(X),
            "y": np.asarray(labels)
        }

    return subject_fft


# =========================
# Build Fusion CNN
# =========================
def build_fusion_model(num_signals, num_fft_bins, num_eng_features, num_output_class, seed=SEED):
    init = tf.keras.initializers.GlorotUniform(seed=seed)

    # ----- FFT branch -----
    cnn_input = Input(shape=(num_signals, num_fft_bins, 1), name="fft_input")
    x = Conv2D(32 , (1, 3), activation="relu", padding="same",
               kernel_initializer=init)(cnn_input)
    x = Dropout(0.4765, seed=seed)(x)
    x = Conv2D(64, (1, 3), activation="relu", padding="same",
               kernel_initializer=init)(x)
    x = MaxPooling2D((1, 2))(x)
    x = Dropout(0.2265, seed=seed)(x)
    x = Conv2D(64, (1, 3), activation="relu", padding="same",
               kernel_initializer=init)(x)
    x = MaxPooling2D((1, 2))(x)
    x = Flatten()(x)
    x = Dropout(0.2587, seed=seed)(x)

    # ----- Engineered feature branch -----
    eng_input = Input(shape=(num_eng_features,), name="eng_input")
    y = Dense(32, activation="relu", kernel_initializer=init)(eng_input)
    y = Dropout(0.2135, seed=seed)(y)
    y = Dense(64, activation="relu", kernel_initializer=init)(y)
    y = Dropout(0.2975, seed=seed)(y)

    #x = LayerNormalization()(x)
    #y = LayerNormalization()(y)

    # ----- Fusion -----
    combined = concatenate([x, y])
    z = Dense(128, activation="relu", kernel_initializer=init)(combined)
    z = Dropout(0.3166, seed=seed)(z)
    z = Dense(32, activation="relu", kernel_initializer=init)(z)
    z = Dropout(0.2814, seed=seed)(z)
    output = Dense(num_output_class, activation="sigmoid",
                   kernel_initializer=init)(z)

    model = Model(inputs=[cnn_input, eng_input], outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.004544383960336014),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(),
            tf.keras.metrics.Recall(),
            tf.keras.metrics.BinaryAccuracy()
        ]
    )
    return model


def permutation_importance_fusion(model, X_fft, X_eng, y_true):

    baseline_prob = model.predict([X_fft, X_eng])[:, 1]
    baseline_pred = (baseline_prob >= 0.5).astype(int)

    baseline_metrics = {
        "accuracy": accuracy_score(y_true, baseline_pred),
        "logloss": log_loss(y_true, baseline_prob),
        "roc_auc": roc_auc_score(y_true, baseline_prob),
        "pr_auc": average_precision_score(y_true, baseline_prob),
        "f1": f1_score(y_true, baseline_pred),
        "mcc": matthews_corrcoef(y_true, baseline_pred)
    }

    fft_importances = {k: [] for k in baseline_metrics}
    eng_importances = {k: [] for k in baseline_metrics}

    # ---- FFT signals ----
    for s in range(X_fft.shape[1]):
        X_fft_perm = X_fft.copy()
        idx = np.random.permutation(len(X_fft_perm))
        X_fft_perm[:, s, :, :] = X_fft_perm[idx, s, :, :]

        prob = model.predict([X_fft_perm, X_eng])[:, 1]
        pred = (prob >= 0.5).astype(int)

        fft_importances["accuracy"].append(
            baseline_metrics["accuracy"] - accuracy_score(y_true, pred)
        )
        fft_importances["logloss"].append(
            log_loss(y_true, prob) - baseline_metrics["logloss"]
        )
        fft_importances["roc_auc"].append(
            baseline_metrics["roc_auc"] - roc_auc_score(y_true, prob)
        )
        fft_importances["pr_auc"].append(
            baseline_metrics["pr_auc"] - average_precision_score(y_true, prob)
        )
        fft_importances["f1"].append(
            baseline_metrics["f1"] - f1_score(y_true, pred)
        )
        fft_importances["mcc"].append(
            baseline_metrics["mcc"] - matthews_corrcoef(y_true, pred)
        )

    # ---- Engineered features ----
    for f in range(X_eng.shape[1]):
        X_eng_perm = X_eng.copy()
        idx = np.random.permutation(len(X_eng_perm))
        X_eng_perm[:, f] = X_eng_perm[idx, f]

        prob = model.predict([X_fft, X_eng_perm])[:, 1]
        pred = (prob >= 0.5).astype(int)

        eng_importances["accuracy"].append(
            baseline_metrics["accuracy"] - accuracy_score(y_true, pred)
        )
        eng_importances["logloss"].append(
            log_loss(y_true, prob) - baseline_metrics["logloss"]
        )
        eng_importances["roc_auc"].append(
            baseline_metrics["roc_auc"] - roc_auc_score(y_true, prob)
        )
        eng_importances["pr_auc"].append(
            baseline_metrics["pr_auc"] - average_precision_score(y_true, prob)
        )
        eng_importances["f1"].append(
            baseline_metrics["f1"] - f1_score(y_true, pred)
        )
        eng_importances["mcc"].append(
            baseline_metrics["mcc"] - matthews_corrcoef(y_true, pred)
        )

    return fft_importances, eng_importances


# =========================
# MAIN
# =========================
print("\nPrecomputing FFT features (once)...\n")
subject_fft_data = create_fft_subject_data(SUBJECT_IDS)

all_subjects_metrics = {}

for test_sid in SUBJECT_IDS:
    print(f"\n\nTraining with test subject S{test_sid}")

    train_sids = [s for s in SUBJECT_IDS if s != test_sid]

    # ---- Reset seeds per fold ----
    tf.keras.backend.clear_session()
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    # ---- Load engineered features ----
    X_train_eng = np.concatenate([load_engineered_features(s)[0] for s in train_sids], axis=0)
    y_train = np.concatenate([load_engineered_features(s)[1] for s in train_sids], axis=0)
    X_test_eng, y_test = load_engineered_features(test_sid)

    # ---- Load FFT features ----
    X_train_fft = np.concatenate([subject_fft_data[s]["X"] for s in train_sids], axis=0)
    X_test_fft = subject_fft_data[test_sid]["X"]

    # ---- Reshape for CNN ----
    X_train_fft = X_train_fft.reshape(-1, NUM_SIGNALS, NUM_FFT_BINS, 1)
    X_test_fft = X_test_fft.reshape(-1, NUM_SIGNALS, NUM_FFT_BINS, 1)

    X_train_eng = X_train_eng[:, keep_indices]
    X_test_eng = X_test_eng[:, keep_indices]

    # ---- One-hot encode labels ----
    y_train_cat = tf.keras.utils.to_categorical(y_train, NUM_OUTPUT_CLASS)
    y_test_cat = tf.keras.utils.to_categorical(y_test, NUM_OUTPUT_CLASS)

    # ---- Class weights ----
    weight_balance = y_train.tolist().count(0) / y_train.tolist().count(1)

    # ---- Build model ----
    model = build_fusion_model(NUM_SIGNALS, NUM_FFT_BINS, X_train_eng.shape[1], NUM_OUTPUT_CLASS, seed=SEED)

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    checkpoint = ModelCheckpoint(
        f"models_hybrid/HybridCNN/fusion_s{test_sid}_best.h5",
        monitor="val_loss",
        save_best_only=True
    )

    # ---- Train ----
    """model.fit(
        [X_train_fft, X_train_eng],
        y_train_cat,
        epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight={0: 1, 1: weight_balance},
        validation_split=0.2,
        verbose=1,
        callbacks=[checkpoint, early_stopping]
    )"""

    # ---- Evaluate ----
    y_prob = model.predict([X_test_fft, X_test_eng])[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    y_true = y_test

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    loss, acc, prec, rec, bin_acc = model.evaluate([X_test_fft, X_test_eng], y_test_cat, verbose=0)
    specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) != 0 else 0
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    ce_loss = log_loss(y_true, y_prob)

    all_subjects_metrics[test_sid] = {
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "spec": specificity,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "mcc": mcc,
        "bal_acc": bal_acc,
        "ce": ce_loss
    }

    print(tn, fp, fn, tp)
    print(acc, prec, rec)


# =========================
# Final Report
# =========================

all_subjects_metrics = {}

all_y_true = []
all_y_prob = []
all_y_pred = []
all_y_pred_no_fft = []

all_fft_importances = []
all_eng_importances = []

for test_sid in SUBJECT_IDS:
    print(f"\nEvaluating saved model for subject S{test_sid}")

    # ---------------- Load test data only ----------------
    X_test_eng, y_test = load_engineered_features(test_sid)
    X_test_fft = subject_fft_data[test_sid]["X"]
    X_test_eng = X_test_eng[:, keep_indices]


    X_test_fft = X_test_fft.reshape(-1, NUM_SIGNALS, NUM_FFT_BINS, 1)
    y_test_cat = tf.keras.utils.to_categorical(y_test, NUM_OUTPUT_CLASS)

    # ---------------- Rebuild model ----------------
    tf.keras.backend.clear_session()
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    model = build_fusion_model(
        NUM_SIGNALS,
        NUM_FFT_BINS,
        len(keep_indices),
        NUM_OUTPUT_CLASS,
        seed=SEED
    )

    # ---------------- Load weights ----------------
    model_path = f"models_hybrid/HybridCNN/fusion_s{test_sid}_best.h5"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model: {model_path}")

    model.load_weights(model_path)
    print(f"Loaded {model_path}")

    # ---------------- Predictions ----------------
    y_prob = model.predict([X_test_fft, X_test_eng])[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    y_true = y_test

    # ---- Predictions WITH FFT ----
    y_prob = model.predict([X_test_fft, X_test_eng])[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # ---- Predictions WITHOUT FFT ----
    X_test_fft_zero = np.zeros_like(X_test_fft)
    y_prob_no_fft = model.predict([X_test_fft_zero, X_test_eng])[:, 1]
    y_pred_no_fft = (y_prob_no_fft >= 0.5).astype(int)

    # Store
    all_y_true.append(y_test)
    all_y_pred.append(y_pred)
    all_y_pred_no_fft.append(y_pred_no_fft)
    all_y_prob.append(y_prob)

    # ---- SIGNAL IMPORTANCE ----
    fft_imp, eng_imp = permutation_importance_fusion(model, X_test_fft, X_test_eng, y_true)

    # Store for global plotting
    all_fft_importances.append(fft_imp)
    all_eng_importances.append(eng_imp)

    # ---------------- Metrics ----------------
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    loss, acc, prec, rec, bin_acc = model.evaluate(
        [X_test_fft, X_test_eng], y_test_cat, verbose=0
    )

    specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) != 0 else 0
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    ce_loss = log_loss(y_true, y_prob)

    all_subjects_metrics[test_sid] = {
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "spec": specificity,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "mcc": mcc,
        "bal_acc": bal_acc,
        "ce": ce_loss
    }
print("\nHybrid CNN + Engineered Feature Fusion Results\n")
print("Subject\tAcc\tPrec\tRec\tSpec\tF1\tROC-AUC\tPR-AUC\tMCC\tBalAcc\tCE")
print("=" * 110)

for sid in SUBJECT_IDS:
    m = all_subjects_metrics[sid]
    print(
        f"S{sid}\t"
        f"{m['acc']:.5f}\t"
        f"{m['prec']:.5f}\t"
        f"{m['rec']:.5f}\t"
        f"{m['spec']:.5f}\t"
        f"{m['f1']:.5f}\t"
        f"{m['roc_auc']:.5f}\t"
        f"{m['pr_auc']:.5f}\t"
        f"{m['mcc']:.5f}\t"
        f"{m['bal_acc']:.5f}\t"
        f"{m['ce']:.5f}"
    )

print("=" * 110)
print(
    f"Average\t"
    f"{np.mean([m['acc'] for m in all_subjects_metrics.values()]):.5f}\t"
    f"{np.mean([m['prec'] for m in all_subjects_metrics.values()]):.5f}\t"
    f"{np.mean([m['rec'] for m in all_subjects_metrics.values()]):.5f}\t"
    f"{np.mean([m['spec'] for m in all_subjects_metrics.values()]):.5f}\t"
    f"{np.mean([m['f1'] for m in all_subjects_metrics.values()]):.5f}\t"
    f"{np.mean([m['roc_auc'] for m in all_subjects_metrics.values()]):.5f}\t"
    f"{np.mean([m['pr_auc'] for m in all_subjects_metrics.values()]):.5f}\t"
    f"{np.mean([m['mcc'] for m in all_subjects_metrics.values()]):.5f}\t"
    f"{np.mean([m['bal_acc'] for m in all_subjects_metrics.values()]):.5f}\t"
    f"{np.mean([m['ce'] for m in all_subjects_metrics.values()]):.5f}\n"
)

# ===============================
# AFTER LOOP — Concatenate once
# ===============================

all_y_true = np.concatenate(all_y_true)
all_y_pred = np.concatenate(all_y_pred)
all_y_pred_no_fft = np.concatenate(all_y_pred_no_fft)
all_y_prob = np.concatenate(all_y_prob)

cm = confusion_matrix(all_y_true, all_y_pred)

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title(f"Confusion Matrix - Fusion CNN")
plt.show()

fpr, tpr, thresholds = roc_curve(all_y_true, all_y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'ROC Curve - Fusion CNN')
plt.legend(loc="lower right")
plt.show()

precision, recall, thresholds = precision_recall_curve(all_y_true, all_y_prob)
pr_auc = average_precision_score(all_y_true, all_y_prob)

plt.figure(figsize=(6, 5))
plt.plot(recall, precision, color='green', lw=2, label=f'PR curve (AP = {pr_auc:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title(f'Precision-Recall Curve - Fusion CNN')
plt.legend()
plt.show()

metrics = ["accuracy", "logloss", "roc_auc", "pr_auc", "f1", "mcc"]
signal_names = list(SIGNAL_SUBWINDOW_SECONDS.keys())


fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Permutation Importance of Signals - Fusion CNN", fontsize=16)

for i, metric in enumerate(metrics):
    row = i // 3
    col = i % 3

    axes[row, col].bar(
        signal_names,
        np.mean([imp[metric] for imp in all_fft_importances], axis=0)
    )
    axes[row, col].set_title(f"Signal Importance ({metric})")
    axes[row, col].tick_params(axis='x', rotation=45)
    axes[row, col].axhline(0, linestyle='--', linewidth=1)
plt.tight_layout()
plt.show()

metrics = ["accuracy", "logloss", "roc_auc", "pr_auc", "f1", "mcc"]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Permutation Importance of Engineered Features - Fusion CNN", fontsize=16)
for i, metric in enumerate(metrics):
    row = i // 3
    col = i % 3

    axes[row, col].bar(
        eng_feature_names,
        np.mean([imp[metric] for imp in all_eng_importances], axis=0)
    )
    axes[row, col].set_title(f"Engineered Importance ({metric})")
    axes[row, col].tick_params(axis='x', rotation=90)
    axes[row, col].axhline(0, linestyle='--', linewidth=1)
plt.tight_layout()
plt.show()