import os
import random
import pickle
import numpy as np
import pandas as pd
import scipy.signal
from scipy.fft import fft, fftfreq
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow as tf
import optuna
from optuna.integration import TFKerasPruningCallback


SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"

# =========================
# Dataset Path
# =========================
DATA_PATH = "../../wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"
subject_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
num_output_class = 2

tf.keras.backend.clear_session()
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


# =========================
# Utility
# =========================
def most_common(lst):
    return max(set(lst), key=lst.count)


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


def build_model(input_shape,
                head_size,
                num_heads,
                ff_dim,
                num_transformer_blocks,
                mlp_units,
                dropout,
                mlp_dropout,
                seed=SEED):

    init = tf.keras.initializers.GlorotUniform(seed=seed)

    inputs = keras.Input(input_shape)
    x = inputs

    for _ in range(num_transformer_blocks):
        x = transformer_encoder(
            x,
            head_size=head_size,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout=dropout,
            seed=seed
        )

    x = layers.GlobalAveragePooling1D(data_format="channels_first")(x)

    for dim in mlp_units:
        x = layers.Dense(dim, activation="relu", kernel_initializer=init)(x)
        x = layers.Dropout(mlp_dropout, seed=seed)(x)

    outputs = layers.Dense(
        num_output_class,
        activation="sigmoid",
        kernel_initializer=init
    )(x)

    model = keras.Model(inputs, outputs)

    return model


def objective(trial):

    tf.keras.backend.clear_session()
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    # =========================
    # SAMPLE HYPERPARAMETERS
    # =========================
    head_size = trial.suggest_categorical("head_size", [32, 64, 128])
    num_heads = trial.suggest_categorical("num_heads", [2, 4, 8])
    ff_dim = trial.suggest_categorical("ff_dim", [64, 128, 256])
    num_transformer_blocks = trial.suggest_int("num_transformer_blocks", 1, 4)

    mlp_units = [
        trial.suggest_categorical("mlp_units_1", [64, 128, 256])
    ]

    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    mlp_dropout = trial.suggest_float("mlp_dropout", 0.1, 0.5)

    learning_rate = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 50, 64])

    optimizer_name = trial.suggest_categorical("optimizer", ["adam", "rmsprop"])

    losses = []

    # =========================
    # Leave-One-Subject-Out
    # =========================
    for test_index in range(len(subject_ids)):

        train_index = [i for i in range(len(subject_ids)) if i != test_index]

        X_train = np.concatenate([all_subjects_X[i] for i in train_index], axis=0)
        y_train = np.concatenate([all_subjects_y[i] for i in train_index], axis=0)

        X_test = np.asarray(all_subjects_X[test_index])
        y_test = np.asarray(all_subjects_y[test_index])

        X_train = np.asarray(X_train)
        X_test = np.asarray(X_test)

        y_train = tf.keras.utils.to_categorical(y_train, num_output_class)
        y_test = tf.keras.utils.to_categorical(y_test, num_output_class)

        input_shape = X_train.shape[1:]

        model = build_model(
            input_shape=input_shape,
            head_size=head_size,
            num_heads=num_heads,
            ff_dim=ff_dim,
            num_transformer_blocks=num_transformer_blocks,
            mlp_units=mlp_units,
            dropout=dropout,
            mlp_dropout=mlp_dropout
        )

        if optimizer_name == "adam":
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer_name == "rmsprop":
            optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)

        model.compile(
            optimizer=optimizer,
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

        callbacks = [
            TFKerasPruningCallback(trial, "val_loss")
        ]

        model.fit(
            X_train,
            y_train,
            validation_split=0.2,
            epochs=30,
            batch_size=batch_size,
            verbose=0,
            callbacks=callbacks
        )

        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        losses.append(loss)

    return np.mean(losses)


subjects_data = create_subjects_data()
subjects_preprocessed_data = create_preprocessed_subjects_data(subjects_data)

all_subjects_X, all_subjects_y = get_subject_window_data(subjects_preprocessed_data)

sampler = optuna.samplers.TPESampler(seed=SEED)

study = optuna.create_study(
    direction="minimize",   # because returning loss
    sampler=sampler
)

study.optimize(objective, n_trials=30)

print("Best parameters:")
print(study.best_params)

