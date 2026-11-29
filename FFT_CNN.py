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
    f1_score,
    accuracy_score
)

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"

# =========================
# Dataset Path
# =========================
DATA_PATH = "wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"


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

# -------------------------------------------------
# CONSTANTS
# -------------------------------------------------
subject_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
num_subjects = len(subject_ids)

SIGNAL_NAMES = list(SIGNAL_SUBWINDOW_SECONDS.keys())
num_signals = len(SIGNAL_NAMES)

num_output_class = 2
num_epochs = 100

for test_index in range(num_subjects):

    print(f"\n========== TEST SUBJECT: S{subject_ids[test_index]} ==========")

    train_index = [i for i in range(num_subjects) if i != test_index]

    # ----- Build datasets -----
    X_train = np.concatenate([all_subjects_X[i] for i in train_index], axis=0)
    y_train = np.concatenate([all_subjects_y[i] for i in train_index], axis=0)

    X_test = np.asarray(all_subjects_X[test_index])
    y_test = np.asarray(all_subjects_y[test_index])

    # Add CNN channel dimension
    X_train = np.asarray(X_train)[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

    y_train = tf.keras.utils.to_categorical(y_train, num_output_class)
    y_test = tf.keras.utils.to_categorical(y_test, num_output_class)

    weight_balance = (y_train[:,0].sum()) / (y_train[:,1].sum())

    # ---- Reset seeds (important) ----
    tf.keras.backend.clear_session()
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    # ---- Build model ----
    model = build_model(num_signals, num_output_class)

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        f"models/E4/wesad_binary_s{subject_ids[test_index]}_{num_epochs}.h5",
        monitor="val_loss",
        save_best_only=True
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    """history = model.fit(
        X_train,
        y_train,
        epochs=num_epochs,
        batch_size=64,
        verbose=1,
        validation_split=0.2,
        class_weight={0: 1, 1: weight_balance},
        callbacks=[checkpoint, early_stopping]
    )"""


def permutation_importance_signals(model, X, y_true):
        """
        Multi-metric permutation importance for signal channels.
        X shape: (samples, signals, 210)
        """

        # ----- Baseline -----
        baseline_prob = model.predict(X)[:, 1]
        baseline_pred = (baseline_prob >= 0.5).astype(int)

        baseline_metrics = {
            "accuracy": accuracy_score(y_true, baseline_pred),
            "logloss": log_loss(y_true, baseline_prob),
            "roc_auc": roc_auc_score(y_true, baseline_prob),
            "pr_auc": average_precision_score(y_true, baseline_prob),
            "f1": f1_score(y_true, baseline_pred),
            "mcc": matthews_corrcoef(y_true, baseline_pred)
        }

        importances = {k: [] for k in baseline_metrics}

        # ----- Permute each signal -----
        for s in range(X.shape[1]):
            X_perm = X.copy()
            idx = np.random.permutation(len(X_perm))

            X_perm[:, s, :] = X_perm[idx, s, :]

            prob = model.predict(X_perm)[:, 1]
            pred = (prob >= 0.5).astype(int)

            importances["accuracy"].append(
                baseline_metrics["accuracy"] - accuracy_score(y_true, pred)
            )

            importances["logloss"].append(
                log_loss(y_true, prob) - baseline_metrics["logloss"]
            )

            importances["roc_auc"].append(
                baseline_metrics["roc_auc"] - roc_auc_score(y_true, prob)
            )

            importances["pr_auc"].append(
                baseline_metrics["pr_auc"] - average_precision_score(y_true, prob)
            )

            importances["f1"].append(
                baseline_metrics["f1"] - f1_score(y_true, pred)
            )

            importances["mcc"].append(
                baseline_metrics["mcc"] - matthews_corrcoef(y_true, pred)
            )

        return importances

    # -------------------------------------------------
    # EVALUATION
    # -------------------------------------------------
print("\n\n========== FINAL EVALUATION ==========")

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

all_y_true = []
all_y_prob = []
all_y_pred = []
all_signal_importances = []

for i, subject_id in enumerate(subject_ids):
    print(f"Evaluating S{subject_id}")

    X_test = np.asarray(all_subjects_X[i])[..., np.newaxis]
    y_true = np.asarray(all_subjects_y[i])
    y_test = tf.keras.utils.to_categorical(y_true, num_output_class)

    model_path = f"models/E4/wesad_binary_s{subject_id}_{num_epochs}.h5"
    model = tf.keras.models.load_model(model_path)

    # Predictions
    y_prob = model.predict(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    all_y_true.append(y_true)
    all_y_prob.append(y_prob)
    all_y_pred.append(y_pred)

    # Signal importance
    sig_imp = permutation_importance_signals(model, X_test, y_true)
    all_signal_importances.append(sig_imp)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Metrics
    loss, accuracy, precision, recall = model.evaluate(X_test, y_test, verbose=0)

    specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    mcc = matthews_corrcoef(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    ce_loss = log_loss(y_true, y_prob)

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
print("=" * 110)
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

print("=" * 110)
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
# Concatenate all subjects
all_y_true = np.concatenate(all_y_true)
all_y_prob = np.concatenate(all_y_prob)
all_y_pred = np.concatenate(all_y_pred)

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
plt.title(f"Confusion Matrix - Baseline CNN")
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
plt.title(f'ROC Curve - Baseline CNN')
plt.legend(loc="lower right")
plt.show()

precision, recall, thresholds = precision_recall_curve(all_y_true, all_y_prob)
pr_auc = average_precision_score(all_y_true, all_y_prob)

plt.figure(figsize=(6, 5))
plt.plot(recall, precision, color='green', lw=2, label=f'PR curve (AP = {pr_auc:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title(f'Precision-Recall Curve - Baseline CNN')
plt.legend()
plt.show()

signals = list(SIGNAL_SUBWINDOW_SECONDS.keys())
metrics = ["accuracy", "logloss", "roc_auc", "pr_auc", "f1", "mcc"]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Permutation Importance of Signals -  Baseline CNN", fontsize=16)

for i, metric in enumerate(metrics):
    row = i // 3
    col = i % 3

    axes[row, col].bar(
        signals,
        np.mean([imp[metric] for imp in all_signal_importances], axis=0)
    )

    axes[row, col].set_title(f"Signal Importance ({metric})")
    axes[row, col].tick_params(axis='x', rotation=45)
    axes[row, col].axhline(0, linestyle='--', linewidth=1)

plt.tight_layout()
plt.show()




