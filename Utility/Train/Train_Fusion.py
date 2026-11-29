import os
import joblib
import random
import pickle
import numpy as np
import pandas as pd
import scipy.signal
from scipy import signal
from scipy.fft import fft, fftfreq
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, concatenate
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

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

FEAT_STATS_PATH = "../../models_hybrid/wesad_feat_stats.pkl"
FFT_STATS_PATH = "../../models_hybrid/wesad_fft_stats.pkl"
DATA_PATH = "../../wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"
FEATURES_PATH = os.path.join(DATA_PATH, "Features_FFT")  # engineered features (already window-aligned)
SUBJECT_IDS = [2,3,4,5,6,7,8,9,10,11,13,14,15,16,17]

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

        """# ---- Normalize using precomputed WESAD min/max ----
        signal_cols = ["BVP", "EDA", "TEMP", "ACC_x", "ACC_y", "ACC_z"]

        # --- Before normalization ---
        print(f"\n[Debug - Subject {self.name}] Before normalization:")
        for col in signal_cols:
            print(f"{col}: min={df[col].min():.4f}, max={df[col].max():.4f}, mean={df[col].mean():.4f}")

        # ---- Apply normalization ----
        df[signal_cols] = (df[signal_cols] - df[signal_cols].min()) / (
                    df[signal_cols].max() - df[signal_cols].min() + 1e-8)

        print(f"\n[Debug - Subject {self.name}] After per-subject normalization (before clipping):")

        # --- Print stats after normalization, before clipping ---
        for col in signal_cols:
            print(f"{col}: min={df[col].min():.4f}, max={df[col].max():.4f}, mean={df[col].mean():.4f}")

        # ---- Clip to [0,1] ----
        df[signal_cols] = df[signal_cols].clip(0, 1)
        print(f"\n[Debug - Subject {self.name}] After clipping:")
        for col in signal_cols:
            print(f"{col}: min={df[col].min():.4f}, max={df[col].max():.4f}, mean={df[col].mean():.4f}")"""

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
                # --- DEBUG: print per signal stats ---
                #print(f"[Training] Subject S{sid}, signal {signal_name}: "
                #      f"min={avg_amps.min():.4f}, max={avg_amps.max():.4f}, "
                #      f"mean={avg_amps.mean():.4f}, std={avg_amps.std():.4f}")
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


# =========================
# MAIN
# =========================
print("\nPrecomputing FFT features (once)...\n")
subject_fft_data = create_fft_subject_data(SUBJECT_IDS)

# ============================================================
# Compute FFT mean/std from ALL training FFT windows
# ============================================================
all_fft = np.concatenate([subject_fft_data[s]["X"] for s in SUBJECT_IDS], axis=0)
# shape: (N, NUM_SIGNALS, NUM_FFT_BINS)

fft_mean = all_fft.mean(axis=0, keepdims=True)   # (1, NUM_SIGNALS, NUM_FFT_BINS)
fft_std  = all_fft.std(axis=0, keepdims=True) + 1e-8

with open(FFT_STATS_PATH, "wb") as f:
    pickle.dump({"mean": fft_mean, "std": fft_std}, f)

print("Saved FFT mean/std")

print("\nTraining once on ALL subjects")

train_sids = SUBJECT_IDS

# ---- Reset seeds ----
tf.keras.backend.clear_session()
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---- Load engineered features ----
X_train_eng = np.concatenate([load_engineered_features(s)[0] for s in train_sids], axis=0)

eng_mean = X_train_eng.mean(axis=0, keepdims=True)
eng_std = X_train_eng.std(axis=0, keepdims=True) + 1e-8

X_train_eng = (X_train_eng - eng_mean) / eng_std

with open(FEAT_STATS_PATH, "wb") as f:
    pickle.dump({"mean": eng_mean, "std": eng_std}, f)

print("Saved Feat mean/std")

y_train = np.concatenate([load_engineered_features(s)[1] for s in train_sids], axis=0)

# ---- Load FFT features ----
X_train_fft = np.concatenate([subject_fft_data[s]["X"] for s in train_sids], axis=0)

# ---- Apply FFT standardization ----
X_train_fft = (X_train_fft - fft_mean) / fft_std

print("FFT mean (train):", X_train_fft.mean())
print("FFT std (train):", X_train_fft.std())

# ---- Reshape for CNN ----
X_train_fft = X_train_fft.reshape(-1, NUM_SIGNALS, NUM_FFT_BINS, 1)

# ---- One-hot encode labels ----
y_train_cat = tf.keras.utils.to_categorical(y_train, NUM_OUTPUT_CLASS)

# ---- Class weights ----
weight_balance = y_train.tolist().count(0) / y_train.tolist().count(1)

# ---- Build model ----
model = build_fusion_model(
    NUM_SIGNALS,
    NUM_FFT_BINS,
    X_train_eng.shape[1],
    NUM_OUTPUT_CLASS,
    seed=SEED
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)


checkpoint = ModelCheckpoint(
    "../../models_hybrid/fusion_all_subjects.h5",
    monitor="val_loss",
    save_best_only=True
)

# ---- Train ----
history = model.fit(
    [X_train_fft, X_train_eng],
    y_train_cat,
    validation_split=0.2,
    epochs=NUM_EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1,
    callbacks=[checkpoint, early_stopping]
)


print("Fusion model trained once on all subjects and saved.")
