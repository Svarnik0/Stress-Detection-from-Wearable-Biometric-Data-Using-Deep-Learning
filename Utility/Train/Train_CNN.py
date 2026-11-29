import os
import random
import pickle
import numpy as np
import pandas as pd
import scipy.signal
from scipy import signal
from scipy.fft import fft, fftfreq
import tensorflow as tf

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"

# =========================
# Dataset Path
# =========================
DATA_PATH = "../../wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.config.experimental.enable_op_determinism()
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
        #df = (df - df.min()) / (df.max() - df.min())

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


# =========================
# OS Sensor Filtering
# =========================
SMARTWATCH_OS = {
    "E4": ["ACC_x", "ACC_y", "ACC_z", "TEMP", "EDA", "BVP"],
}

def filter_for_smartwatch_os(os_name: str, all_subjects_X):
    """
    Keep only signals available on a given smartwatch OS.
    """
    sensors = SMARTWATCH_OS[os_name]
    filtered = []

    for subject_windows in all_subjects_X:
        subject_filtered = []
        for window_df in subject_windows:
            subject_filtered.append(window_df.loc[sensors])
        filtered.append(subject_filtered)

    return filtered


def build_model(num_signals: int, num_output_class: int, seed=SEED) -> tf.keras.models.Sequential:
    # Hyperparameters
    filters1 = 128
    filters2 = 64
    filters3 = 128
    dense1_units = 64
    dense2_units = 32
    dropout1 = 0.39608391638985296
    dropout2 = 0.24470552526333123
    dropout3 = 0.3994058927551087
    dropout_dense1 = 0.24093237126955758
    dropout_dense2 = 0.39340210558042565
    learning_rate = 0.0009191992527582888

    initializer = tf.keras.initializers.GlorotUniform(seed=seed)

    model = tf.keras.Sequential()
    model.add(tf.keras.layers.InputLayer(input_shape=[num_signals, 210, 1]))

    # Convolutional layers
    model.add(tf.keras.layers.Conv2D(filters=filters1, activation='relu',
                                     kernel_size=(1, 3), padding='same',
                                     kernel_initializer=initializer))
    model.add(tf.keras.layers.Dropout(rate=dropout1, seed=seed))

    model.add(tf.keras.layers.Conv2D(filters=filters2, activation='relu',
                                     kernel_size=(1, 3), padding='same',
                                     kernel_initializer=initializer))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(1, 2)))
    model.add(tf.keras.layers.Dropout(rate=dropout2, seed=seed))

    model.add(tf.keras.layers.Conv2D(filters=filters3, activation='relu',
                                     kernel_size=(1, 3), padding='same',
                                     kernel_initializer=initializer))
    model.add(tf.keras.layers.Dropout(rate=dropout3, seed=seed))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(1, 2)))
    model.add(tf.keras.layers.Dropout(rate=dropout3, seed=seed))

    # Dense layers
    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dense(units=dense1_units, activation='relu',
                                    kernel_initializer=initializer))
    model.add(tf.keras.layers.Dropout(rate=dropout_dense1, seed=seed))

    model.add(tf.keras.layers.Dense(units=dense2_units, activation='relu',
                                    kernel_initializer=initializer))
    model.add(tf.keras.layers.Dropout(rate=dropout_dense2, seed=seed))

    # Output layer
    model.add(tf.keras.layers.Dense(units=num_output_class, activation='sigmoid',
                                    kernel_initializer=initializer))

    # Optimizer
    optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )

    return model


subjects_data = create_subjects_data()
subjects_preprocessed_data = create_preprocessed_subjects_data(subjects_data)

all_subjects_X, all_subjects_y = get_subject_window_data(subjects_preprocessed_data)

# =========================
# Combine all subjects for training
# =========================
all_subjects_X_os = filter_for_smartwatch_os("E4", all_subjects_X)  # Using all signals for the E4

# Flatten lists of windows across all subjects
X_train = np.concatenate([np.array(subj_windows) for subj_windows in all_subjects_X_os], axis=0)
y_train = np.concatenate([np.array(subj_labels) for subj_labels in all_subjects_y], axis=0)

X_train = np.stack(X_train)  # shape: (N_windows, 6, 210)
fft_mean = X_train.mean(axis=0, keepdims=True)  # (1, 6, 210)
fft_std = X_train.std(axis=0, keepdims=True) + 1e-8

with open("../../models/CNN_fft_stats.pkl", "wb") as f:
    pickle.dump({"mean": fft_mean, "std": fft_std}, f)

X_train = (X_train - fft_mean) / fft_std

print("FFT mean (train):", X_train.mean())
print("FFT std (train):", X_train.std())

# One-hot encode labels
num_output_class = 2
y_train = tf.keras.utils.to_categorical(y_train, num_output_class)

num_signals = len(SMARTWATCH_OS["E4"])
num_epochs = 100

# ---- Reset seeds for reproducibility ----
tf.keras.backend.clear_session()
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---- Build and train model ----
model = build_model(num_signals, num_output_class)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "../../models/wesad_binary_all_subjects.h5",  # Path to save the model file
    monitor="val_loss",  # The metric name to monitor
    save_best_only=True  # If True, it only saves the "best" model according to the quantity monitored
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",  # Quantity to be monitored.
    #min_delta=0.001,
    patience=2  # Number of epochs with no improvement after which training will be stopped.
)

history = model.fit(
    X_train,
    y_train,
    epochs=num_epochs,
    batch_size=64,
    validation_split=0.2,
    callbacks=[checkpoint, early_stopping],
    verbose=1
)


print(f"CNN Model Trained and Saved")