import os
import random
import pickle
import joblib
import numpy as np
import pandas as pd
import scipy.signal
from tensorflow import keras
from tensorflow.keras import layers
from scipy import signal
from scipy.fft import fft, fftfreq
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    log_loss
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
# PATHS
# ============================================================

NPZ_PATH = "../../Labeled_npz"
MODEL_PATH = "../../transformer_models/wesad_binary_allsubjects.h5"
FFT_STATS_PATH = "../../transformer_models/transformer_fft_stats.pkl"
# ============================================================
# ---------------------- COMMON SETTINGS ---------------------
# ============================================================

FS = 64  # unified sampling rate

SIGNAL_SUBWINDOW_SECONDS = {
    "ACC_x": 7,
    "ACC_y": 7,
    "ACC_z": 7,
    "BVP": 30,
    "EDA": 30,
    "TEMP": 35
}

SMARTWATCH_OS = {
    "E4": ["ACC_x", "ACC_y", "ACC_z", "TEMP", "EDA", "BVP"],
}

# ============================================================
# ---------------------- COMMON UTILITIES --------------------
# ============================================================

def most_common(lst):
    return max(set(lst), key=lst.count)

# ============================================================
# ----------------------- WINDOWING --------------------------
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
# ------------------------- FFT ------------------------------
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


def average_fft_over_subwindows(fft_magnitudes):
    return np.mean(fft_magnitudes, axis=0)


# ============================================================
# ------------- FULL FEATURE PIPELINE (COMMON) ---------------
# ============================================================

def create_preprocessed_subjects_data(subjects_data: dict):
    processed = {}

    for subject_name, df in subjects_data.items():
        windows, labels = create_windows(df)
        X = []

        for i in range(len(windows)):
            signal_features = {}

            for signal, duration_sec in SIGNAL_SUBWINDOW_SECONDS.items():
                subwindows = create_subwindows(windows[i], signal, duration_sec)
                _, amps = fft_subwindows(subwindows, duration_sec, FS)
                avg_amps = average_fft_over_subwindows(amps)[:210]
                signal_features[signal] = avg_amps

            X.append(pd.DataFrame(signal_features).T)

        processed[subject_name] = {"X": X, "y": labels}

    return processed


def get_subject_window_data(processed_data: dict):
    all_X, all_y = [], []
    for subject_data in processed_data.values():
        all_X.append(subject_data["X"])
        all_y.append(subject_data["y"])
    return all_X, all_y


def filter_for_smartwatch_os(os_name: str, all_subjects_X):
    sensors = SMARTWATCH_OS[os_name]
    filtered = []

    for subject_windows in all_subjects_X:
        subject_filtered = []
        for window_df in subject_windows:
            subject_filtered.append(window_df.loc[sensors])
        filtered.append(subject_filtered)

    return filtered


# ============================================================
# ------------------ YOUR NPZ DATA LOADER --------------------
# ============================================================

def load_npz_dataset(npz_dir):
    data = {}
    for fname in os.listdir(npz_dir):
        if fname.endswith(".npz"):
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

    # ---- Resample everything to 64 Hz ----
    n = len(bvp)
    eda = scipy.signal.resample(eda, n)
    temp = scipy.signal.resample(temp, n)
    acc_x = scipy.signal.resample(acc[:, 0], n)
    acc_y = scipy.signal.resample(acc[:, 1], n)
    acc_z = scipy.signal.resample(acc[:, 2], n)
    labels = scipy.signal.resample(labels, n)
    labels = np.round(labels).astype(int)

    df = pd.DataFrame({
        "BVP": bvp,
        "EDA": eda,
        "ACC_x": acc_x,
        "ACC_y": acc_y,
        "ACC_z": acc_z,
        "TEMP": temp,
        "label": labels
    })

    """signal_cols = ["BVP", "EDA", "ACC_x", "ACC_y", "ACC_z", "TEMP"]

    # ---- Before normalization ----
    print("\n[DEBUG] Before normalization:")
    for col in signal_cols:
        print(f"{col}: min={df[col].min():.4f}, max={df[col].max():.4f}, "
              f"mean={df[col].mean():.4f}, std={df[col].std():.4f}")

    # ---- Apply normalization ----
    df[signal_cols] = (df[signal_cols] - wesad_min) / (wesad_max - wesad_min + 1e-8)

    # ---- After normalization ----
    print("\n[DEBUG] After normalization:")
    for col in signal_cols:
        print(f"{col}: min={df[col].min():.4f}, max={df[col].max():.4f}, "
              f"mean={df[col].mean():.4f}, std={df[col].std():.4f}")"""

    return df

def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0.0, seed=SEED):
    init = tf.keras.initializers.GlorotUniform(seed=seed)

    x = layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = layers.MultiHeadAttention(
        key_dim=head_size,
        num_heads=num_heads,
        dropout=dropout,
        kernel_initializer=init,
        bias_initializer="zeros"
    )(x, x)
    x = layers.Dropout(dropout, seed=seed)(x)
    res = x + inputs

    x = layers.LayerNormalization(epsilon=1e-6)(res)
    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu",
                      kernel_initializer=init)(x)
    x = layers.Dropout(dropout, seed=seed)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1,
                      kernel_initializer=init)(x)
    return x + res


def build_model(input_shape, head_size, num_heads, ff_dim,
                num_transformer_blocks, mlp_units, dropout, mlp_dropout, seed=SEED):
    init = tf.keras.initializers.GlorotUniform(seed=seed)

    inputs = keras.Input(input_shape)
    x = inputs

    for _ in range(num_transformer_blocks):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout, seed)

    x = layers.GlobalAveragePooling1D(data_format="channels_first")(x)

    for dim in mlp_units:
        x = layers.Dense(dim, activation="relu", kernel_initializer=init)(x)
        x = layers.Dropout(mlp_dropout, seed=seed)(x)

    outputs = layers.Dense(2, activation="sigmoid",
                           kernel_initializer=init)(x)

    return keras.Model(inputs, outputs)
# ============================================================
# ======================== MAIN ===============================
# ============================================================

if __name__ == "__main__":

    # ========================================================
    #  LOAD + PREPROCESS YOUR NPZ DATA
    # ========================================================

    print("\n Loading NPZ dataset...")
    npz_raw = load_npz_dataset(NPZ_PATH)

    npz_subjects_data = {
        subj: npz_to_dataframe(arr)
        for subj, arr in npz_raw.items()
    }

    npz_processed = create_preprocessed_subjects_data(npz_subjects_data)
    npz_X, npz_y = get_subject_window_data(npz_processed)

    npz_X_os = filter_for_smartwatch_os("E4", npz_X)

    X_test = np.concatenate([np.array(w) for w in npz_X_os], axis=0)
    # ---- Load FFT normalization stats from training ----
    with open(FFT_STATS_PATH, "rb") as f:
        stats = pickle.load(f)
    fft_mean = stats["mean"]  # shape (1, num_signals, 210)
    fft_std = stats["std"]

    # ---- Debug before ----
    print("\n[DEBUG] FFT before normalization:")
    print("Mean:", X_test.mean(), "Std:", X_test.std(), "Min:", X_test.min(), "Max:", X_test.max())

    # ---- Apply normalization ----
    X_test = (X_test - fft_mean) / fft_std

    # ---- Debug after ----
    print("\n[DEBUG] FFT after normalization:")
    print("Mean:", X_test.mean(), "Std:", X_test.std(), "Min:", X_test.min(), "Max:", X_test.max())
    y_test = np.concatenate(npz_y, axis=0)
    y_test_cat = tf.keras.utils.to_categorical(y_test, 2)

    print(f"Testing windows: {X_test.shape}")

    # ========================================================
    #  LOAD PRETRAINED MODEL
    # ========================================================

    print("\n Loading pretrained model...")
    if os.path.exists(MODEL_PATH):
        # Rebuild the model architecture exactly as during training
        input_shape = X_test.shape[1:]  # typically (num_signals, 210)
        head_size = 128
        num_heads = 2
        ff_dim = 256
        num_transformer_blocks = 1
        mlp_units = [256]
        mlp_dropout = 0.27606099749584057
        dropout = 0.3736932106048628
        lr = 0.00017541893487450815

        model = build_model(
            input_shape,
            head_size=head_size,
            num_heads=num_heads,
            ff_dim= ff_dim,
            num_transformer_blocks=num_transformer_blocks,
            mlp_units=mlp_units,
            mlp_dropout=mlp_dropout,
            dropout=dropout
        )

        # Load the saved weights
        model.load_weights(MODEL_PATH)

        model.compile(
            loss=tf.keras.losses.BinaryFocalCrossentropy(gamma=2.0),
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall(),
                     ]
        )

    else:
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    # ========================================================
    #  CROSS-DATASET EVALUATION
    # ========================================================

    print("\n Evaluating on NPZ dataset (cross-dataset)...")
    loss, acc, prec, rec = model.evaluate(X_test, y_test_cat, verbose=1)

    print("\n==== Keras Metrics ====")
    print(f"Loss: {loss:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")

    # ---- Advanced metrics ----
    y_prob = model.predict(X_test)[:, 1]
    y_pred = (y_prob > 0.5).astype(int)

    print("\n==== Advanced Metrics ====")
    print("Balanced Accuracy:", balanced_accuracy_score(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_prob))
    print("PR AUC:", average_precision_score(y_test, y_prob))
    print("MCC:", matthews_corrcoef(y_test, y_pred))
    print("Log Loss:", log_loss(y_test_cat, model.predict(X_test)))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    print("\n Cross-dataset evaluation complete!")
