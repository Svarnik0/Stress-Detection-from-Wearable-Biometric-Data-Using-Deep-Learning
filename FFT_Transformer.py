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
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    log_loss,
    accuracy_score,
    f1_score
)


SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"

# =========================
# Dataset Path
# =========================
DATA_PATH = "wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"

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

    outputs = layers.Dense(num_output_class, activation="sigmoid",
                           kernel_initializer=init)(x)

    return keras.Model(inputs, outputs)


subjects_data = create_subjects_data()
subjects_preprocessed_data = create_preprocessed_subjects_data(subjects_data)

all_subjects_X, all_subjects_y = get_subject_window_data(subjects_preprocessed_data)

# create an empty dictionary to store the number of epochs
epochs_dict = {}
max_epochs = 0

# We keep os_name only for filenames/logging
os_name = "E4"

with tf.device('/device:GPU:0'):

    subject_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
    num_output_class = 2
    num_epochs = 100

    all_acc_histories = []
    all_loss_histories = []

    n_subjects = len(all_subjects_X)

    # Leave-One-Subject-Out Cross Validation
    for test_index in range(n_subjects):

        train_index = [i for i in range(n_subjects) if i != test_index]

        print("Train:", train_index, "Test:", test_index)
        print(f'Test Subject: {subject_ids[test_index]}')

        # -------- DATA SPLIT --------
        X_train = np.concatenate([all_subjects_X[i] for i in train_index])
        y_train = np.concatenate([all_subjects_y[i] for i in train_index])

        X_test = np.asarray(all_subjects_X[test_index])
        y_test = np.asarray(all_subjects_y[test_index])

        # Class imbalance weight
        weight_balance = (y_train == 0).sum() / (y_train == 1).sum()

        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train)

        print("Train shape:", X_train.shape)

        # One-hot encoding
        y_train = tf.keras.utils.to_categorical(y_train, num_output_class)
        y_test = tf.keras.utils.to_categorical(y_test, num_output_class)

        # -------- MODEL --------
        tf.keras.backend.clear_session()

        input_shape = X_train.shape[1:]
        print("Input shape:", input_shape)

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

        model.compile(
            loss="binary_crossentropy",
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(),
                tf.keras.metrics.Recall(),
                tf.keras.metrics.BinaryAccuracy()
            ]
        )

        # -------- CALLBACKS --------
        checkpoint_path = f"transformer_models/E4/wesad_{os_name}_binary_s{subject_ids[test_index]}_{num_epochs}.h5"

        checkpoint = tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",
            save_best_only=True
        )

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )

        # -------- TRAIN --------
        """history = model.fit(
            X_train,
            y_train,
            validation_split=0.2,
            epochs=num_epochs,
            batch_size=64,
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

# Keep os_name only for naming consistency
os_name = "E4"

print(f"\nEvaluating Transformer model (OS: {os_name})")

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

    X_test = np.asarray(all_subjects_X[i])
    y_test = np.asarray(all_subjects_y[i])

    y_test = tf.keras.utils.to_categorical(y_test, num_output_class)

    # FIXED PATH (no subfolder per OS anymore)
    model_path = f"transformer_models/E4/wesad_{os_name}_binary_s{subject_id}_{num_epochs}.h5"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

        # Rebuild model exactly as during training
    input_shape = X_test.shape[1:]

    model = build_model(
        input_shape,
        head_size=head_size,
        num_heads=num_heads,
        ff_dim=ff_dim,
        num_transformer_blocks=num_transformer_blocks,
        mlp_units=mlp_units,
        mlp_dropout=mlp_dropout,
        dropout=dropout
    )

    model.load_weights(model_path)

    model.compile(
            loss="binary_crossentropy",
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(),
                tf.keras.metrics.Recall(),
                tf.keras.metrics.BinaryAccuracy()
            ]
        )

    print(f"Loaded weights for S{subject_id}")

    # -------- Predictions --------
    y_test_binary = np.argmax(y_test, axis=1)

    y_prob = model.predict(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    all_y_true.append(y_test_binary)
    all_y_prob.append(y_prob)
    all_y_pred.append(y_pred)

    # -------- Signal Importance --------
    sig_imp = permutation_importance_signals(model, X_test, y_test_binary)
    all_signal_importances.append(sig_imp)

    # -------- Confusion Matrix --------
    cm = confusion_matrix(y_test_binary, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # -------- Metrics --------
    loss, accuracy, precision, recall, bin_acc = model.evaluate(X_test, y_test, verbose=0)

    specificity = tn / (tn + fp + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    roc_auc = roc_auc_score(y_test_binary, y_prob)
    pr_auc = average_precision_score(y_test_binary, y_prob)
    mcc = matthews_corrcoef(y_test_binary, y_pred)
    bal_acc = balanced_accuracy_score(y_test_binary, y_pred)
    ce_loss = log_loss(y_test_binary, y_prob)

    # -------- Store --------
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


print(f'Evaluation of Transformer model\n')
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
plt.title(f"Confusion Matrix - Transformer")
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
plt.title(f'ROC Curve - Transformer')
plt.legend(loc="lower right")
plt.show()

precision, recall, thresholds = precision_recall_curve(all_y_true, all_y_prob)
pr_auc = average_precision_score(all_y_true, all_y_prob)

plt.figure(figsize=(6, 5))
plt.plot(recall, precision, color='green', lw=2, label=f'PR curve (AP = {pr_auc:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title(f'Precision-Recall Curve - Transformer')
plt.legend()
plt.show()

signals = list(SIGNAL_SUBWINDOW_SECONDS.keys())
metrics = ["accuracy", "logloss", "roc_auc", "pr_auc", "f1", "mcc"]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Permutation Importance of Signals - Transformer", fontsize=16)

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

