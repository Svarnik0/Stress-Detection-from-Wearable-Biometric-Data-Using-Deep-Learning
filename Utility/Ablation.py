import os
import random
import pickle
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
    precision_score,
    recall_score
)

# =====================================================
# Dataset Path
# =====================================================
DATA_PATH = "../wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
# =====================================================
# Subject Class
# =====================================================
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
        bvp = filter_signal(bvp, 64, lowcut=0.5, highcut=8)  # Heart rate band
        eda = filter_signal(eda, 4, lowcut=0.05, highcut=1)  # Skin conductance
        temp = filter_signal(temp, 4, lowcut=0.01, highcut=0.5)  # Slow thermal drift
        acc_x = filter_signal(acc_x, 32, highcut=10)  # Motion smoothing
        acc_y = filter_signal(acc_y, 32, highcut=10)
        acc_z = filter_signal(acc_z, 32, highcut=10)

        # ---- Upsample everything to 64 Hz ----
        n = len(bvp)
        eda = scipy.signal.resample(eda, n)
        temp = scipy.signal.resample(temp, n)
        acc_x = scipy.signal.resample(acc_x, n)
        acc_y = scipy.signal.resample(acc_y, n)
        acc_z = scipy.signal.resample(acc_z, n)

        # ---- Labels ----
        label_df = pd.DataFrame(self.labels, columns=["label"])
        label_df.index = pd.to_datetime(np.arange(len(label_df)) / 700, unit="s")

        # ---- Sensors ----
        df = pd.DataFrame({
            "BVP": bvp,
            "EDA": eda,
            "ACC_x": acc_x,
            "ACC_y": acc_y,
            "ACC_z": acc_z,
            "TEMP": temp
        })
        df.index = pd.to_datetime(np.arange(len(df)) / 64, unit="s")

        # ---- Align labels ----
        df = df.join(label_df)
        df["label"] = df["label"].fillna(method="ffill")

        # ---- Remove unwanted labels and relabel ----
        df = df[~df["label"].isin([0, 4, 5, 6, 7])]
        df["label"] = df["label"].replace({1: 0, 2: 1, 3: 0})

        df.reset_index(drop=True, inplace=True)

        # ---- Min-max normalization ----
        df = (df - df.min()) / (df.max() - df.min())

        return df


# =====================================================
# Load All Subjects
# =====================================================
def create_subjects_data() -> dict:
    subject_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
    subjects_data = {}

    for sid in subject_ids:
        subject = Subject(DATA_PATH, sid)
        subjects_data[subject.name] = subject.get_subject_dataframe()

    return subjects_data


# =====================================================
# Windowing Parameters
# =====================================================
SIGNAL_SUBWINDOW_SECONDS = {
    "ACC_x": 7,
    "ACC_y": 7,
    "ACC_z": 7,
    "BVP": 30,
    "EDA": 30,
    "TEMP": 35
}

FS = 64  # unified sampling rate


# =====================================================
# Utilities
# =====================================================
def most_common(lst):
    return max(set(lst), key=lst.count)


def filter_signal(data, srate, lowcut=None, highcut=None):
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


# =====================================================
# Windowing
# =====================================================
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


# =====================================================
# FFT
# =====================================================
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


# =====================================================
# Full Feature Pipeline
# =====================================================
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


# =====================================================
# Collect All Subjects
# =====================================================
def get_subject_window_data(processed_data: dict):
    all_X, all_y = [], []
    for subject_data in processed_data.values():
        all_X.append(subject_data["X"])
        all_y.append(subject_data["y"])
    return all_X, all_y


# =====================================================
# Signal Filtering (for ablation)
# =====================================================
def filter_signals(signal_list, all_subjects_X):
    filtered = []
    for subject_windows in all_subjects_X:
        subject_filtered = []
        for window_df in subject_windows:
            subject_filtered.append(window_df.loc[signal_list])
        filtered.append(subject_filtered)
    return filtered


# =====================================================
# Model
# =====================================================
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


# =====================================================
# ===================== MAIN SCRIPT ====================
# =====================================================

subjects_data = create_subjects_data()
subjects_preprocessed_data = create_preprocessed_subjects_data(subjects_data)
all_subjects_X, all_subjects_y = get_subject_window_data(subjects_preprocessed_data)

subject_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
groups_set = list(range(len(subject_ids)))
num_output_class = 2
num_epochs = 100

# -----------------------------------------------------
# Modality definitions for ablation
# -----------------------------------------------------
BASE_SIGNALS = ["ACC_x", "ACC_y", "ACC_z", "TEMP", "EDA", "BVP"]

MODALITIES = {
    "ACC": ["ACC_x", "ACC_y", "ACC_z"],
    "BVP": ["BVP"],
    "EDA": ["EDA"],
    "TEMP": ["TEMP"]
}

ABLATION_CONFIGS = {}
for mod, mod_signals in MODALITIES.items():
    ABLATION_CONFIGS[f"NO_{mod}"] = [s for s in BASE_SIGNALS if s not in mod_signals]


# =====================================================
# =============== TRAINING (LOSO) =====================
# =====================================================
for ablation_name, signals in ABLATION_CONFIGS.items():
    print(f"\n\n==== Training Ablation: {ablation_name} | Signals: {signals} ====")

    all_subjects_X_ab = filter_signals(signals, all_subjects_X)
    num_signals = len(signals)

    for i in groups_set:
        test_index = i
        train_index = [x for x in groups_set if x != test_index]
        print(f"Train subjects: {train_index}, Test subject: {test_index}")

        X_train = np.concatenate(np.array([all_subjects_X_ab[x] for x in train_index], dtype=object))
        y_train = np.concatenate(np.array([all_subjects_y[x] for x in train_index], dtype=object))
        X_test = all_subjects_X_ab[test_index]
        y_test = all_subjects_y[test_index]

        X_train = np.asarray(X_train)[..., np.newaxis]
        X_test = np.asarray(X_test)[..., np.newaxis]
        y_train = np.asarray(y_train)
        y_test = np.asarray(y_test)

        y_train_cat = tf.keras.utils.to_categorical(y_train, num_output_class)
        y_test_cat = tf.keras.utils.to_categorical(y_test, num_output_class)

        # ---- Reset seeds for fair fold comparison ----
        tf.keras.backend.clear_session()
        random.seed(SEED)
        np.random.seed(SEED)
        tf.random.set_seed(SEED)

        weight_balance = y_train.tolist().count(0) / y_train.tolist().count(1)

        model = build_model(num_signals, num_output_class)

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )

        model.fit(
            X_train,
            y_train_cat,
            epochs=num_epochs,
            validation_split=0.2,
            batch_size=64,
            verbose=1,
            class_weight={0: 1, 1: weight_balance},
            callbacks=[early_stopping]
        )

        model.save(f"../models/ablation/{ablation_name}_s{subject_ids[test_index]}.h5")


# =====================================================
# =================== EVALUATION ======================
# =====================================================
ablation_results = {}

for ablation_name, signals in ABLATION_CONFIGS.items():
    print(f"\n\n========== Evaluation: {ablation_name} ==========")

    all_subjects_X_ab = filter_signals(signals, all_subjects_X)
    num_signals = len(signals)

    all_accuracies = []
    all_precisions = []
    all_recalls = []
    all_f1s = []
    all_specificities = []
    all_balanced_accuracies = []
    all_roc_aucs = []
    all_pr_aucs = []
    all_cross_entropy_losses = []
    all_mccs = []

    for i, subject_id in enumerate(subject_ids):
        X_test = np.asarray(all_subjects_X_ab[i])[..., np.newaxis]
        y_true = np.asarray(all_subjects_y[i])
        y_test_cat = tf.keras.utils.to_categorical(y_true, num_output_class)

        model = tf.keras.models.load_model(f"../models/ablation/{ablation_name}_s{subject_id}.h5")

        # ----- Predictions -----
        y_prob = model.predict(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        # ----- Confusion matrix -----
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        # ----- Metric calculations -----
        loss, accuracy, precision, recall = model.evaluate(X_test, y_test_cat, verbose=0)
        specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0
        roc_auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        mcc = matthews_corrcoef(y_true, y_pred)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        ce_loss = log_loss(y_true, y_prob)

        # ----- Store -----
        all_accuracies.append(accuracy)
        all_precisions.append(precision)
        all_recalls.append(recall)
        all_f1s.append(f1)
        all_specificities.append(specificity)
        all_roc_aucs.append(roc_auc)
        all_pr_aucs.append(pr_auc)
        all_mccs.append(mcc)
        all_balanced_accuracies.append(bal_acc)
        all_cross_entropy_losses.append(ce_loss)

    # ----- Print table -----
    print("Subject\tAcc\tPrec\tRec\tSpec\tF1\tROC-AUC\tPR-AUC\tMCC\tBalAcc\tCE")
    print("=" * 120)
    for i in range(len(all_accuracies)):
        print(
            f"S{subject_ids[i]}\t"
            f"{all_accuracies[i]:.5f}\t"
            f"{all_precisions[i]:.5f}\t"
            f"{all_recalls[i]:.5f}\t"
            f"{all_specificities[i]:.5f}\t"
            f"{all_f1s[i]:.5f}\t"
            f"{all_roc_aucs[i]:.5f}\t"
            f"{all_pr_aucs[i]:.5f}\t"
            f"{all_mccs[i]:.5f}\t"
            f"{all_balanced_accuracies[i]:.5f}\t"
            f"{all_cross_entropy_losses[i]:.5f}"
        )

    print("=" * 120)
    print(
        f"Average\t"
        f"{np.mean(all_accuracies):.5f}\t"
        f"{np.mean(all_precisions):.5f}\t"
        f"{np.mean(all_recalls):.5f}\t"
        f"{np.mean(all_specificities):.5f}\t"
        f"{np.mean(all_f1s):.5f}\t"
        f"{np.mean(all_roc_aucs):.5f}\t"
        f"{np.mean(all_pr_aucs):.5f}\t"
        f"{np.mean(all_mccs):.5f}\t"
        f"{np.mean(all_balanced_accuracies):.5f}\t"
        f"{np.mean(all_cross_entropy_losses):.5f}\n\n"
    )

    ablation_results[ablation_name] = {
        "Accuracy": np.mean(all_accuracies),
        "Precision": np.mean(all_precisions),
        "Recall": np.mean(all_recalls),
        "Specificity": np.mean(all_specificities),
        "F1": np.mean(all_f1s),
        "ROC-AUC": np.mean(all_roc_aucs),
        "PR-AUC": np.mean(all_pr_aucs),
        "MCC": np.mean(all_mccs),
        "BalancedAcc": np.mean(all_balanced_accuracies),
        "CrossEntropy": np.mean(all_cross_entropy_losses),
    }

# =====================================================
# =========== MODALITY IMPORTANCE SUMMARY =============
# =====================================================
print("\n\n================ ABLATION RESULTS (MEAN OVER SUBJECTS) ================")
print("Ablation\tAcc\tPrec\tRec\tSpec\tF1\tROC-AUC\tPR-AUC\tMCC\tBalAcc\tCE")
print("=" * 120)

for ablation_name, metrics in ablation_results.items():
    print(
        f"{ablation_name}\t"
        f"{metrics['Accuracy']:.5f}\t"
        f"{metrics['Precision']:.5f}\t"
        f"{metrics['Recall']:.5f}\t"
        f"{metrics['Specificity']:.5f}\t"
        f"{metrics['F1']:.5f}\t"
        f"{metrics['ROC-AUC']:.5f}\t"
        f"{metrics['PR-AUC']:.5f}\t"
        f"{metrics['MCC']:.5f}\t"
        f"{metrics['BalancedAcc']:.5f}\t"
        f"{metrics['CrossEntropy']:.5f}"
    )

print("=" * 120)


