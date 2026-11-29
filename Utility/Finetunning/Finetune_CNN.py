import os
import random
import pickle
import numpy as np
import pandas as pd
import scipy.signal
from scipy import signal
from scipy.fft import fft, fftfreq
import tensorflow as tf
import optuna
from optuna.integration import TFKerasPruningCallback

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================
# Dataset Path
# =========================
DATA_PATH = "../../wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"


# =========================
# Subject Class
# =========================
class Subject:
    """
    Loads and preprocesses one subject from the WESAD dataset.
    """

    def __init__(self, main_path: str, subject_number: int):
        self.name = f"S{subject_number}"
        file_path = os.path.join(main_path, self.name, f"{self.name}.pkl")

        with open(file_path, "rb") as f:
            self.data = pickle.load(f, encoding="latin1")

        self.labels = self.data["label"]

    def get_wrist_data(self):
        """Return wrist sensor signals."""
        return self.data["signal"]["wrist"]

    def get_subject_dataframe(self) -> pd.DataFrame:
        """
        Returns a synchronized, cleaned, labeled, normalized dataframe
        with wrist signals.
        """

        wrist = self.get_wrist_data()

        # Extract signals
        bvp = wrist["BVP"][:, 0]          # 64 Hz
        eda = wrist["EDA"][:, 0]          # 4 Hz
        temp = wrist["TEMP"][:, 0]        # 4 Hz
        acc_x = wrist["ACC"][:, 0]        # 32 Hz
        acc_y = wrist["ACC"][:, 1]
        acc_z = wrist["ACC"][:, 2]

        # ---- Filtering ----
        bvp = filter(bvp, 64, lowcut=0.5, highcut=8)  # Heart rate band
        eda = filter(eda, 4, lowcut=0.05, highcut=1)  # Skin conductance
        temp = filter(temp, 4, lowcut=0.01, highcut=0.5)  # Slow thermal drift
        acc_x = filter(acc_x, 32, highcut=10)  # Motion smoothing
        acc_y = filter(acc_y, 32, highcut=10)
        acc_z = filter(acc_z, 32, highcut=10)

        # -------------------------
        # Upsample everything to 64 Hz (BVP rate)
        # -------------------------
        n = len(bvp)
        eda = scipy.signal.resample(eda, n)
        temp = scipy.signal.resample(temp, n)
        acc_x = scipy.signal.resample(acc_x, n)
        acc_y = scipy.signal.resample(acc_y, n)
        acc_z = scipy.signal.resample(acc_z, n)

        # -------------------------
        # Create label dataframe (700 Hz → resampled via forward fill)
        # -------------------------
        label_df = pd.DataFrame(self.labels, columns=["label"])
        label_df.index = pd.to_datetime(np.arange(len(label_df)) / 700, unit="s")

        # -------------------------
        # Create sensor dataframe
        # -------------------------
        df = pd.DataFrame({
            "BVP": bvp,
            "EDA": eda,
            "ACC_x": acc_x,
            "ACC_y": acc_y,
            "ACC_z": acc_z,
            "TEMP": temp
        })
        df.index = pd.to_datetime(np.arange(len(df)) / 64, unit="s")

        # Align labels to sensor data
        df = df.join(label_df)
        df["label"] = df["label"].fillna(method="ffill")

        # -------------------------
        # Remove unwanted labels and relabel
        # -------------------------
        df = df[~df["label"].isin([0, 4, 5, 6, 7])]
        df["label"] = df["label"].replace({1: 0, 2: 1, 3: 0})  # binary stress vs non-stress

        df.reset_index(drop=True, inplace=True)

        # -------------------------
        # Min-max normalization per subject
        # -------------------------
        df = (df - df.min()) / (df.max() - df.min())

        return df


# =========================
# Load All Subjects
# =========================
def create_subjects_data() -> dict:
    subject_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
    subjects_data = {}

    for sid in subject_ids:
        subject = Subject(DATA_PATH, sid)
        subjects_data[subject.name] = subject.get_subject_dataframe()

    return subjects_data


# =========================
# Windowing Parameters
# =========================
SIGNAL_SUBWINDOW_SECONDS = {
    "ACC_x": 7,
    "ACC_y": 7,
    "ACC_z": 7,
    "BVP": 30,
    "EDA": 30,
    "TEMP": 35
}

FS = 64  # unified sampling rate


SIGNAL_NAMES = list(SIGNAL_SUBWINDOW_SECONDS.keys())
NUM_SIGNALS = len(SIGNAL_NAMES)

# =========================
# Utility
# =========================
def most_common(lst):
    return max(set(lst), key=lst.count)


def filter(data, srate, lowcut=None, highcut=None):
    if lowcut is not None and highcut is not None:
        btype = 'bandpass'
        order = 4
        nyq = 0.5 * srate
        cutoff = [lowcut/nyq, highcut/nyq]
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

# =========================
# Windowing
# =========================
def create_windows(df: pd.DataFrame):
    """
    Split subject dataframe into 60-second windows.
    Label each window by the most frequent label inside it.
    """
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
    """
    Create overlapping subwindows inside a 60s window.
    """
    sub_len = FS * duration_sec
    shift = int(FS * 0.25)  # 250 ms shift
    window_len = FS * 60

    subwindows = []
    for start in range(0, window_len, shift):
        if start + sub_len <= window_len:
            subwindows.append(window[signal_name].iloc[start:start + sub_len])

    return subwindows


# =========================
# FFT
# =========================
def fft_subwindows(subwindows, duration_sec, fs):
    """
    Compute FFT magnitudes for each subwindow.
    Keep only positive frequencies and sort by amplitude.
    """
    freqs_all = []
    amps_all = []

    N = fs * duration_sec

    for sw in subwindows:
        y = np.asarray(sw)
        yf = fft(y)
        freqs = fftfreq(N, 1 / fs)

        # Keep positive half
        half = N // 2
        amps = np.abs(yf[:half])
        freqs = np.abs(freqs[:half])

        # Sort by descending amplitude
        idx = amps.argsort()[::-1]
        freqs_all.append(freqs[idx])
        amps_all.append(amps[idx])

    return np.asarray(freqs_all), np.asarray(amps_all)


def average_fft_over_subwindows(fft_magnitudes):
    """
    Average FFT magnitudes across all subwindows.
    """
    return np.mean(fft_magnitudes, axis=0)


# =========================
# Full Feature Pipeline
# =========================
def create_preprocessed_subjects_data(subjects_data: dict) -> dict:
    """
    For each subject:
      - Split into 60s windows
      - For each window and each signal:
          - Create overlapping subwindows
          - Compute FFTs
          - Average FFT magnitudes
      - Store one feature matrix per window
    """
    processed = {}

    for subject_name, df in subjects_data.items():
        windows, labels = create_windows(df)
        X = []

        for i in range(len(windows)):
            signal_features = {}

            for signal, duration_sec in SIGNAL_SUBWINDOW_SECONDS.items():
                subwindows = create_subwindows(windows[i], signal, duration_sec)
                _, amps = fft_subwindows(subwindows, duration_sec, FS)
                avg_amps = average_fft_over_subwindows(amps)[:210]  # keep first 210 freq bins
                signal_features[signal] = avg_amps

            X.append(pd.DataFrame(signal_features).T)

        processed[subject_name] = {"X": X, "y": labels}

    return processed


# =========================
# Collect All Subjects
# =========================
def get_subject_window_data(processed_data: dict):
    all_X, all_y = [], []
    for subject_data in processed_data.values():
        all_X.append(subject_data["X"])
        all_y.append(subject_data["y"])
    return all_X, all_y


def build_model(num_signals: int,
                num_output_class: int,
                trial,
                seed=SEED):
    initializer = tf.keras.initializers.GlorotUniform(seed=seed)

    # ---- Hyperparameters to optimize ----
    filters1 = trial.suggest_categorical("filters1", [32, 64, 128])
    filters2 = trial.suggest_categorical("filters2", [32, 64, 128])
    filters3 = trial.suggest_categorical("filters3", [32, 64, 128])

    dense1_units = trial.suggest_categorical("dense1_units", [64, 128, 256])
    dense2_units = trial.suggest_categorical("dense2_units", [32, 64, 128])

    dropout1 = trial.suggest_float("dropout1", 0.2, 0.5)
    dropout2 = trial.suggest_float("dropout2", 0.2, 0.5)
    dropout3 = trial.suggest_float("dropout3", 0.2, 0.5)
    dropout_dense1 = trial.suggest_float("dropout_dense1", 0.2, 0.5)
    dropout_dense2 = trial.suggest_float("dropout_dense2", 0.2, 0.5)

    learning_rate = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    optimizer_name = trial.suggest_categorical("optimizer", ["adam", "rmsprop"])

    model = tf.keras.Sequential()
    model.add(tf.keras.layers.InputLayer(input_shape=[num_signals, 210, 1]))

    # Conv layer 1
    model.add(tf.keras.layers.Conv2D(
        filters=filters1, kernel_size=(1, 3),
        padding='same', activation='relu',
        kernel_initializer=initializer
    ))
    model.add(tf.keras.layers.Dropout(rate=dropout1, seed=seed))

    # Conv layer 2
    model.add(tf.keras.layers.Conv2D(
        filters=filters2, kernel_size=(1, 3),
        padding='same', activation='relu',
        kernel_initializer=initializer
    ))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(1, 2)))
    model.add(tf.keras.layers.Dropout(rate=dropout2, seed=seed))

    # Conv layer 3
    model.add(tf.keras.layers.Conv2D(
        filters=filters3, kernel_size=(1, 3),
        padding='same', activation='relu',
        kernel_initializer=initializer
    ))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(1, 2)))
    model.add(tf.keras.layers.Dropout(rate=dropout3, seed=seed))

    model.add(tf.keras.layers.Flatten())

    # Dense layer 1
    model.add(tf.keras.layers.Dense(
        units=dense1_units, activation='relu',
        kernel_initializer=initializer
    ))
    model.add(tf.keras.layers.Dropout(rate=dropout_dense1, seed=seed))

    # Dense layer 2
    model.add(tf.keras.layers.Dense(
        units=dense2_units, activation='relu',
        kernel_initializer=initializer
    ))
    model.add(tf.keras.layers.Dropout(rate=dropout_dense2, seed=seed))

    # Output layer
    model.add(tf.keras.layers.Dense(
        units=num_output_class, activation='sigmoid',
        kernel_initializer=initializer
    ))

    # Optimizer selection
    if optimizer_name == "adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    else:
        optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


def objective(trial):

    # ---- Reset everything ----
    tf.keras.backend.clear_session()
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    losses = []

    for test_index in range(num_subjects):

        train_index = [i for i in range(num_subjects) if i != test_index]

        X_train = np.concatenate([all_subjects_X[i] for i in train_index], axis=0)
        y_train = np.concatenate([all_subjects_y[i] for i in train_index], axis=0)

        X_test = np.asarray(all_subjects_X[test_index])
        y_test = np.asarray(all_subjects_y[test_index])

        X_train = np.asarray(X_train)[..., np.newaxis]
        X_test = X_test[..., np.newaxis]

        y_train = tf.keras.utils.to_categorical(y_train, 2)
        y_test = tf.keras.utils.to_categorical(y_test, 2)

        tf.keras.backend.clear_session()

        model = build_model(num_signals, 2, trial)

        callbacks = [
            TFKerasPruningCallback(trial, "val_loss")
        ]

        model.fit(
            X_train,
            y_train,
            validation_split=0.2,
            epochs=30,   # shorter during tuning
            batch_size=trial.suggest_categorical("batch_size", [32, 50, 64]),
            verbose=0,
            callbacks=callbacks
        )

        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        losses.append(loss)

    return np.mean(losses)


subjects_data = create_subjects_data()
subjects_preprocessed_data = create_preprocessed_subjects_data(subjects_data)

all_subjects_X, all_subjects_y = get_subject_window_data(subjects_preprocessed_data)

# -------------------------------------------------
# CONSTANTS
# -------------------------------------------------
subject_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
num_subjects = len(subject_ids)

SIGNAL_NAMES = list(SIGNAL_SUBWINDOW_SECONDS.keys())
num_signals = len(SIGNAL_NAMES)

num_output_class = 2
num_epochs = 100

# -----------------------------------
# Run Optuna Study
# -----------------------------------

sampler = optuna.samplers.TPESampler(seed=SEED)

study = optuna.create_study(
    direction="minimize",
    sampler=sampler
)

study.optimize(objective, n_trials=30)

print("Best parameters:")
print(study.best_params)