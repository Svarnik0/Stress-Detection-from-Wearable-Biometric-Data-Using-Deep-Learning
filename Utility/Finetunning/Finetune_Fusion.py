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
import optuna
from optuna.integration import TFKerasPruningCallback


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

DATA_PATH = "../../wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"
FEATURES_PATH = os.path.join(DATA_PATH, "Features_FFT_Normalized")  # engineered features (already window-aligned)
SUBJECT_IDS = [2,3,4,5,6,7,8,9,10,11,13,14,15,16,17]
num_subjects = len(SUBJECT_IDS)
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
BATCH_SIZE = 50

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


def build_fusion_model(num_signals, num_fft_bins, num_eng_features, num_output_class, trial, seed=SEED):
    init = tf.keras.initializers.GlorotUniform(seed=seed)

    # ---- Hyperparameters to optimize ----
    filters1 = trial.suggest_categorical("filters1", [32, 64, 128])
    filters2 = trial.suggest_categorical("filters2", [32, 64, 128])
    filters3 = trial.suggest_categorical("filters3", [32, 64, 128])

    dense_eng1_units = trial.suggest_categorical("dense_eng1_units", [32, 64, 128])
    dense_eng2_units = trial.suggest_categorical("dense_eng2_units", [16, 32, 64])

    dense_fusion1_units = trial.suggest_categorical("dense_fusion1_units", [64, 128, 256])
    dense_fusion2_units = trial.suggest_categorical("dense_fusion2_units", [32, 64, 128])

    dropout_cnn1 = trial.suggest_float("dropout_cnn1", 0.2, 0.5)
    dropout_cnn2 = trial.suggest_float("dropout_cnn2", 0.2, 0.5)
    dropout_cnn3 = trial.suggest_float("dropout_cnn3", 0.2, 0.5)

    dropout_eng1 = trial.suggest_float("dropout_eng1", 0.2, 0.5)
    dropout_eng2 = trial.suggest_float("dropout_eng2", 0.2, 0.5)

    dropout_fusion1 = trial.suggest_float("dropout_fusion1", 0.2, 0.5)
    dropout_fusion2 = trial.suggest_float("dropout_fusion2", 0.2, 0.5)

    learning_rate = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    optimizer_name = trial.suggest_categorical("optimizer", ["adam", "rmsprop"])

    # ----- FFT branch -----
    cnn_input = Input(shape=(num_signals, num_fft_bins, 1), name="fft_input")
    x = Conv2D(filters1, (1, 3), activation="relu", padding="same", kernel_initializer=init)(cnn_input)
    x = Dropout(dropout_cnn1, seed=seed)(x)
    x = Conv2D(filters2, (1, 3), activation="relu", padding="same", kernel_initializer=init)(x)
    x = MaxPooling2D((1, 2))(x)
    x = Dropout(dropout_cnn2, seed=seed)(x)
    x = Conv2D(filters3, (1, 3), activation="relu", padding="same", kernel_initializer=init)(x)
    x = MaxPooling2D((1, 2))(x)
    x = Dropout(dropout_cnn3, seed=seed)(x)
    x = Flatten()(x)

    # ----- Engineered feature branch -----
    eng_input = Input(shape=(num_eng_features,), name="eng_input")
    y = Dense(dense_eng1_units, activation="relu", kernel_initializer=init)(eng_input)
    y = Dropout(dropout_eng1, seed=seed)(y)
    y = Dense(dense_eng2_units, activation="relu", kernel_initializer=init)(y)
    y = Dropout(dropout_eng2, seed=seed)(y)

    # ----- Fusion -----
    combined = concatenate([x, y])
    z = Dense(dense_fusion1_units, activation="relu", kernel_initializer=init)(combined)
    z = Dropout(dropout_fusion1, seed=seed)(z)
    z = Dense(dense_fusion2_units, activation="relu", kernel_initializer=init)(z)
    z = Dropout(dropout_fusion2, seed=seed)(z)
    output = Dense(num_output_class, activation="sigmoid", kernel_initializer=init)(z)

    model = Model(inputs=[cnn_input, eng_input], outputs=output)

    # Optimizer selection
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=learning_rate) if optimizer_name == "adam" else tf.keras.optimizers.RMSprop(
        learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def fusion_objective(trial):
    tf.keras.backend.clear_session()
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    losses = []

    for test_idx, test_sid in enumerate(SUBJECT_IDS):
        # Train on all subjects except test_sid
        train_sids = [sid for sid in SUBJECT_IDS if sid != test_sid]

        # Prepare training data
        X_train_fft = np.concatenate([subject_fft_data[sid]["X"] for sid in train_sids], axis=0)
        y_train = np.concatenate([subject_fft_data[sid]["y"] for sid in train_sids], axis=0)

        # Load engineered features
        X_train_eng = np.concatenate([load_engineered_features(sid)[0][:, keep_indices] for sid in train_sids], axis=0)

        # Prepare test data
        X_test_fft = subject_fft_data[test_sid]["X"]
        y_test = subject_fft_data[test_sid]["y"]
        X_test_eng = load_engineered_features(test_sid)[0][:, keep_indices]

        # Reshape for CNN
        X_train_fft = X_train_fft.reshape(-1, NUM_SIGNALS, NUM_FFT_BINS, 1)
        X_test_fft = X_test_fft.reshape(-1, NUM_SIGNALS, NUM_FFT_BINS, 1)

        # One-hot encoding
        y_train_cat = tf.keras.utils.to_categorical(y_train, NUM_OUTPUT_CLASS)
        y_test_cat = tf.keras.utils.to_categorical(y_test, NUM_OUTPUT_CLASS)

        # Build model with sampled hyperparameters
        model = build_fusion_model(
            num_signals=NUM_SIGNALS,
            num_fft_bins=NUM_FFT_BINS,
            num_eng_features=len(keep_indices),
            num_output_class=NUM_OUTPUT_CLASS,
            trial=trial
        )

        # Optional: pruning
        callbacks = [TFKerasPruningCallback(trial, "val_loss")]

        # Train
        batch_size = trial.suggest_categorical("batch_size", [32, 50, 64])
        model.fit(
            [X_train_fft, X_train_eng],
            y_train_cat,
            validation_split=0.2,
            epochs=30,       # shorter for tuning
            batch_size=batch_size,
            verbose=0,
            callbacks=callbacks
        )

        # Evaluate on test subject
        loss, acc = model.evaluate([X_test_fft, X_test_eng], y_test_cat, verbose=0)
        losses.append(loss)

    return np.mean(losses)
# =========================
# MAIN
# =========================
print("\nPrecomputing FFT features (once)...\n")
subject_fft_data = create_fft_subject_data(SUBJECT_IDS)

sampler = optuna.samplers.TPESampler(seed=SEED)
study = optuna.create_study(direction="minimize", sampler=sampler)  # minimize loss

study.optimize(fusion_objective, n_trials=30)  # run trials

print("Best hyperparameters:")
print(study.best_params)
