import os
import pickle
import random
import numpy as np
import pandas as pd
import scipy.signal
from scipy import signal
from scipy.fft import fft, fftfreq
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    log_loss,
)

# ============================================================
# Reproducibility
# ============================================================
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.config.experimental.enable_op_determinism()

# ============================================================
# Paths
# ============================================================
MODEL_PATH = "../../models_hybrid/fusion_all_subjects.h5"
NPZ_PATH = "../../Labeled_npz"
ENG_FEAT_PATH = os.path.join(NPZ_PATH, "Features_Engineered")

# ============================================================
# Config
# ============================================================
FS = 64
NUM_SIGNALS = 6
NUM_FFT_BINS = 210
NUM_OUTPUT_CLASS = 2

SIGNAL_SUBWINDOW_SECONDS = {
    "ACC_x": 7,
    "ACC_y": 7,
    "ACC_z": 7,
    "BVP": 30,
    "EDA": 30,
    "TEMP": 35
}

# ============================================================
# ------------------------ Utilities -------------------------
# ============================================================

def most_common(lst):
    return max(set(lst), key=lst.count)


def filter_signal(data, srate, lowcut=None, highcut=None):
    if lowcut is not None and highcut is not None:
        btype = 'bandpass'
        order = 4
        nyq = 0.5 * srate
        cutoff = [lowcut / nyq, highcut / nyq]
    elif lowcut is not None:
        btype = 'highpass'
        order = 2
        nyq = 0.5 * srate
        cutoff = lowcut / nyq
    elif highcut is not None:
        btype = 'lowpass'
        order = 2
        nyq = 0.5 * srate
        cutoff = highcut / nyq
    else:
        return data

    b, a = signal.butter(order, cutoff, btype=btype)
    return signal.filtfilt(b, a, data, axis=0)


# ============================================================
# ------------------------ Windowing -------------------------
# ============================================================

def create_windows(df: pd.DataFrame):
    window_len = FS * 60
    windows = []
    labels = []

    for start in range(0, len(df), window_len):
        w = df.iloc[start:start + window_len]
        if len(w) == window_len:
            windows.append(w)
            labels.append(int(most_common(w["label"].tolist())))

    return windows, labels


def create_subwindows(window: pd.DataFrame, signal_name: str, duration_sec: int):
    sub_len = FS * duration_sec
    shift = int(FS * 0.25)  # 250 ms
    window_len = FS * 60

    subwindows = []
    for start in range(0, window_len, shift):
        if start + sub_len <= window_len:
            subwindows.append(window[signal_name].iloc[start:start + sub_len])

    return subwindows


# ============================================================
# -------------------------- FFT ------------------------------
# ============================================================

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

        idx = amps.argsort()[::-1]
        freqs_all.append(freqs[idx])
        amps_all.append(amps[idx])

    return np.asarray(freqs_all), np.asarray(amps_all)


def average_fft_over_subwindows(amps):
    return np.mean(amps, axis=0)


# ============================================================
# ---------------- NPZ → DataFrame Loader --------------------
# ============================================================

def load_npz_dataset(npz_dir):
    data = {}
    for fname in os.listdir(npz_dir):
        if fname.endswith("_labeled.npz"):
            subj = fname.replace("_labeled.npz", "")
            arr = np.load(os.path.join(npz_dir, fname))
            data[subj] = arr
    return data


def npz_to_dataframe(npz_obj):
    acc = npz_obj["ACC"]
    bvp = npz_obj["BVP"]
    eda = npz_obj["EDA"]
    temp = npz_obj["TEMP"]
    labels = npz_obj["BVP_labels"]

    # ---- Filtering ----
    bvp = filter_signal(bvp, 64, lowcut=0.5, highcut=8)
    eda = filter_signal(eda, 4, lowcut=0.05, highcut=1)
    temp = filter_signal(temp, 4, lowcut=0.01, highcut=0.5)
    acc[:, 0] = filter_signal(acc[:, 0], 32, highcut=10)
    acc[:, 1] = filter_signal(acc[:, 1], 32, highcut=10)
    acc[:, 2] = filter_signal(acc[:, 2], 32, highcut=10)

    # ---- Resample everything to 64 Hz ----
    n = len(bvp)
    eda = scipy.signal.resample(eda, n)
    temp = scipy.signal.resample(temp, n)
    acc_x = scipy.signal.resample(acc[:, 0], n)
    acc_y = scipy.signal.resample(acc[:, 1], n)
    acc_z = scipy.signal.resample(acc[:, 2], n)
    labels = scipy.signal.resample(labels, n)
    labels = (labels >= 0.5).astype(int)

    df = pd.DataFrame({
        "BVP": bvp,
        "EDA": eda,
        "ACC_x": acc_x,
        "ACC_y": acc_y,
        "ACC_z": acc_z,
        "TEMP": temp,
        "label": labels
    })

    # Signal columns
    """signal_cols = ["BVP", "EDA", "TEMP", "ACC_x", "ACC_y", "ACC_z"]

    # --- Before normalization ---
    print("\n[Debug] Before normalization:")
    for col in signal_cols:
        print(f"{col}: min={df[col].min():.4f}, max={df[col].max():.4f}, mean={df[col].mean():.4f}")

    # --- Apply per-subject min-max normalization ---
    df_norm = df[signal_cols].copy()
    df_norm = (df_norm - df_norm.min()) / (df_norm.max() - df_norm.min() + 1e-8)

    # --- Debug after normalization but before clipping ---
    print("\n[Debug] After per-subject normalization (before clipping):")
    for col in signal_cols:
        print(f"{col}: min={df_norm[col].min():.4f}, max={df_norm[col].max():.4f}, mean={df_norm[col].mean():.4f}")

    # --- Clip to [0,1] ---
    df_norm = df_norm.clip(0, 1)
    df[signal_cols] = df_norm  # overwrite original columns

    # --- Debug after clipping ---
    print("\n[Debug] After per-subject normalization and clipping:")
    for col in signal_cols:
        print(f"{col}: min={df[col].min():.4f}, max={df[col].max():.4f}, mean={df[col].mean():.4f}")"""

    return df


# ============================================================
# ----------------- FFT Feature Extraction -------------------
# ============================================================

def extract_fft_features_from_df(df):
    windows, labels = create_windows(df)
    X_fft = []

    for w in windows:
        signal_features = []
        for signal_name, duration_sec in SIGNAL_SUBWINDOW_SECONDS.items():
            subwindows = create_subwindows(w, signal_name, duration_sec)
            _, amps = fft_subwindows(subwindows, duration_sec, FS)
            avg_amps = average_fft_over_subwindows(amps)[:NUM_FFT_BINS]
            # --- DEBUG: print per signal stats ---
            #print(f"[Test] signal {signal_name}: "
            #      f"min={avg_amps.min():.4f}, max={avg_amps.max():.4f}, "
            #      f"mean={avg_amps.mean():.4f}, std={avg_amps.std():.4f}")
            signal_features.append(avg_amps)
        X_fft.append(np.array(signal_features))

    return np.asarray(X_fft), np.asarray(labels)


# ============================================================
# ------------------ Engineered Feature Loader ----------------
# ============================================================

def load_engineered_features(subject_id):
    npz_file = os.path.join(ENG_FEAT_PATH, f"{subject_id}_eng_feat.npz")
    data = np.load(npz_file)
    return data["X_feat"], data["y"]


# ============================================================
# ============================ MAIN ===========================
# ============================================================

if __name__ == "__main__":

    print("\nLoading pretrained fusion model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    with open("../../models_hybrid/wesad_fft_stats.pkl", "rb") as f:
        fft_stats = pickle.load(f)

    fft_mean = fft_stats["mean"]
    fft_std = fft_stats["std"]

    # ========================================================
    # Load NPZ raw signals → FFT features
    # ========================================================
    print("\nLoading NPZ dataset...")
    npz_raw = load_npz_dataset(NPZ_PATH)

    X_fft_all, y_all = [], []

    for subj, arr in npz_raw.items():
        df = npz_to_dataframe(arr)
        X_fft, y = extract_fft_features_from_df(df)
        X_fft_all.append(X_fft)
        y_all.append(y)

    X_fft_test = np.concatenate(X_fft_all, axis=0)
    print("Before FFT standardization")
    for s_idx, signal_name in enumerate(["ACC_x", "ACC_y", "ACC_z", "BVP", "EDA", "TEMP"]):
        print(signal_name, X_fft_test[:, s_idx, :].min(), X_fft_test[:, s_idx, :].max(), X_fft_test[:, s_idx, :].mean())

    X_fft_test = (X_fft_test - fft_mean) / (fft_std + 1e-8)

    print("After FFT standardization")
    for s_idx, signal_name in enumerate(["ACC_x", "ACC_y", "ACC_z", "BVP", "EDA", "TEMP"]):
        print(signal_name, X_fft_test[:, s_idx, :].min(), X_fft_test[:, s_idx, :].max(), X_fft_test[:, s_idx, :].mean())
    y_test = np.concatenate(y_all, axis=0)

    print("X_fft_test.shape:", X_fft_test.shape)
    print("fft_mean.shape:", fft_mean.shape)
    print("fft_std.shape:", fft_std.shape)

    print("FFT mean (test):", X_fft_test.mean())
    print("FFT std (test):", X_fft_test.std())

    # CNN input shape
    X_fft_test = X_fft_test.reshape(-1, NUM_SIGNALS, NUM_FFT_BINS, 1)

    # ========================================================
    # Load engineered features
    # ========================================================
    print("\nLoading engineered features...")
    X_eng_all, y_eng_all = [], []

    with open("../../models_hybrid/wesad_feat_stats.pkl", "rb") as f:
        eng_stats = pickle.load(f)

    eng_mean = eng_stats["mean"]
    eng_std = eng_stats["std"]

    for fname in os.listdir(ENG_FEAT_PATH):
        if fname.endswith("_eng_feat.npz"):
            data = np.load(os.path.join(ENG_FEAT_PATH, fname))
            X = data["X_feat"]
            X = (X - eng_mean) / eng_std  # normalize using TRAIN stats
            X_eng_all.append(X)
            y_eng_all.append(data["y"])

    X_eng_test = np.concatenate(X_eng_all, axis=0)
    y_eng_test = np.concatenate(y_eng_all, axis=0)

    # Sanity check
    assert len(y_test) == len(y_eng_test)
    assert np.all(y_test == y_eng_test)

    y_test_cat = tf.keras.utils.to_categorical(y_test, NUM_OUTPUT_CLASS)

    print(f"\nCross-dataset test windows: {X_fft_test.shape[0]}")

    # ========================================================
    # --------------------- Evaluation -----------------------
    # ========================================================

    print("\nEvaluating on NPZ dataset (cross-dataset)...")
    loss, acc, prec, rec, binacc = model.evaluate(
        [X_fft_test, X_eng_test],
        y_test_cat,
        verbose=1
    )

    print("\n==== Keras Metrics ====")
    print(f"Loss: {loss:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")

    # ---- Advanced metrics ----
    y_prob = model.predict([X_fft_test, X_eng_test])[:, 1]
    y_pred = (y_prob > 0.1331).astype(int)

    print("Test class balance:", np.bincount(y_test))
    print("Mean predicted prob:", y_prob.mean())
    print("Median predicted prob:", np.median(y_prob))

    print("\n==== Advanced Metrics ====")
    print("Balanced Accuracy:", balanced_accuracy_score(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_prob))
    print("PR AUC:", average_precision_score(y_test, y_prob))
    print("MCC:", matthews_corrcoef(y_test, y_pred))
    print("Log Loss:", log_loss(y_test_cat, model.predict([X_fft_test, X_eng_test])))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    print("\nCross-dataset evaluation complete!")
