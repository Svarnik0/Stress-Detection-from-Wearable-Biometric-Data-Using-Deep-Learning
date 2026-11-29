"""
Engineered features for WESAD WITHOUT per-subject min-max normalization.

Same pipeline as FFT_Processing.py, except that the per-subject min-max
normalization is switched off and the output goes to Features_FFT/.

Used by Utility/Train/Train_Fusion.py, which trains the final Fusion model for
the cross-dataset evaluation. That pipeline normalizes with z-scores computed
from the WESAD training data (saved to models_hybrid/wesad_feat_stats.pkl) and
reuses them on Stress-Predict, whose features (Extraction_Cross_Dataset.py) are
also computed without min-max normalization.

Run from the Utility/ folder:
    python FFT_Processing_Cross.py
Output:
    ../wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD/Features_FFT/S{id}_fft_feat.npz
"""
import os
import pickle
import numpy as np
import pandas as pd
import scipy.signal
import neurokit2 as nk
from scipy.signal import find_peaks, welch
from scipy import signal
import warnings

warnings.filterwarnings("ignore")

# --------------------------
# Config
# --------------------------
DATA_PATH = "../wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"
FS = 64  # unified sampling rate
SUBJECT_IDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]

SIGNAL_SUBWINDOW_SECONDS = {
    "ACC_x": 7,
    "ACC_y": 7,
    "ACC_z": 7,
    "BVP": 30,
    "EDA": 30,
    "TEMP": 35
}

# --------------------------
# Utilities
# --------------------------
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

def resample_signal(sig, target_len):
    return scipy.signal.resample(sig, target_len)

def most_common(lst):
    return max(set(lst), key=lst.count)

# --------------------------
# Subject class
# --------------------------
class Subject:
    def __init__(self, main_path: str, subject_number: int):
        self.name = f"S{subject_number}"
        file_path = os.path.join(main_path, self.name, f"{self.name}.pkl")
        with open(file_path, "rb") as f:
            self.data = pickle.load(f, encoding="latin1")
        self.labels = self.data["label"]

    def get_wrist_df(self):
        wrist = self.data["signal"]["wrist"]
        bvp = wrist["BVP"][:,0]
        eda = wrist["EDA"][:,0]
        temp = wrist["TEMP"][:,0]
        acc_x, acc_y, acc_z = wrist["ACC"][:,0], wrist["ACC"][:,1], wrist["ACC"][:,2]

        # filtering
        bvp = filter_signal(bvp, 64, lowcut=0.5, highcut=8)
        eda = filter_signal(eda, 4, lowcut=0.05, highcut=1)
        temp = filter_signal(temp, 4, lowcut=0.01, highcut=0.5)
        acc_x = filter_signal(acc_x, 32, highcut=10)
        acc_y = filter_signal(acc_y, 32, highcut=10)
        acc_z = filter_signal(acc_z, 32, highcut=10)

        # resample to match BVP length
        n = len(bvp)
        eda = resample_signal(eda, n)
        temp = resample_signal(temp, n)
        acc_x = resample_signal(acc_x, n)
        acc_y = resample_signal(acc_y, n)
        acc_z = resample_signal(acc_z, n)

        df = pd.DataFrame({
            "BVP": bvp,
            "EDA": eda,
            "TEMP": temp,
            "ACC_x": acc_x,
            "ACC_y": acc_y,
            "ACC_z": acc_z
        })

        # Labels
        label_df = pd.DataFrame(self.labels, columns=["label"])
        label_df.index = pd.to_datetime(np.arange(len(label_df))/700, unit="s")
        df.index = pd.to_datetime(np.arange(len(df))/FS, unit="s")
        df = df.join(label_df, how="left")
        df["label"] = df["label"].fillna(method="ffill")
        df = df[~df["label"].isin([0,4,5,6,7])]
        df["label"] = df["label"].replace({1:0, 2:1, 3:0})
        df.reset_index(drop=True, inplace=True)
        #df = (df - df.min()) / (df.max() - df.min())
        return df

# --------------------------
# Subwindowing
# --------------------------
def create_subwindows(window_df: pd.DataFrame, signal_name: str, duration_sec: int, fs=64, step_sec=0.25):
    """
    Returns a list of subwindows (as DataFrames) for a given signal in the window,
    overlapping by step_sec seconds, aligned with FFT pipeline.
    """
    sub_len = int(duration_sec * fs)
    step = int(step_sec * fs)
    subwindows = []

    for start in range(0, len(window_df) - sub_len + 1, step):
        sw_df = window_df.iloc[start:start + sub_len]  # keep all columns
        subwindows.append(sw_df)

    return subwindows

def create_windows(df: pd.DataFrame, window_sec=60, fs=FS):
    """
    Splits a dataframe into fixed-length windows (60s default) and returns
    a list of window DataFrames and corresponding labels (most common label per window).
    """
    window_len = window_sec * fs
    windows = []
    labels = []

    for start in range(0, len(df), window_len):
        w = df.iloc[start:start + window_len]
        if len(w) == window_len:
            windows.append(w)
            labels.append(int(most_common(w["label"].tolist())))

    return windows, labels

# --------------------------
# Engineered feature extraction per subwindow
# --------------------------
def compute_hrv_from_bvp_segment(bvp_segment, fs=64):
    bvp = np.asarray(bvp_segment).flatten()
    if len(bvp) < int(0.5*fs):
        return [np.nan]*7
    try:
        bvp_filt = signal.filtfilt(
            *signal.butter(2, [0.7/(fs/2), 4.5/(fs/2)], btype='bandpass'), bvp
        )
    except:
        bvp_filt = bvp
    peaks, _ = find_peaks(bvp_filt, distance=int(0.4*fs))
    if len(peaks) < 2:
        return [np.nan]*7
    rri = np.diff(peaks/fs) * 1000
    diff_rr = np.diff(rri)
    lf_hf_ratio = np.trapz(rri[(rri>=0.04)&(rri<0.15)]) / max(np.trapz(rri[(rri>=0.15)&(rri<=0.4)]),1e-6)
    return [
        np.mean(rri),
        np.std(rri),
        np.sqrt(np.mean(diff_rr**2)),
        np.sum(np.abs(diff_rr)>50)/len(diff_rr)*100 if len(diff_rr)>0 else 0,
        lf_hf_ratio,
        60/np.mean(rri/1000),
        np.std(60/(rri/1000))
    ]

def compute_acc_features(acc_segment):
    acc = np.asarray(acc_segment)
    if acc.ndim == 1:
        acc = acc[:,None]
    x, y, z = acc[:,0], acc[:,1], acc[:,2]
    mag = np.sqrt(x**2 + y**2 + z**2)
    return [
        np.mean(x), np.std(x), np.mean(y), np.std(y), np.mean(z), np.std(z),
        np.mean(mag), np.std(mag), np.mean(x)+np.mean(y)+np.mean(z),
        np.std(x)+np.std(y)+np.std(z)
    ]

def compute_temp_features(temp_segment):
    temp = np.asarray(temp_segment)
    mean_t, std_t = np.mean(temp), np.std(temp)
    min_t, max_t = np.min(temp), np.max(temp)
    slope = np.polyfit(np.arange(len(temp)), temp, 1)[0] if len(temp)>1 else 0
    return [mean_t, std_t, min_t, max_t, max_t-min_t, slope]

def compute_eda_features(eda_segment, fs=64):
    eda = np.asarray(eda_segment)
    mean_eda, std_eda, min_eda, max_eda = np.mean(eda), np.std(eda), np.min(eda), np.max(eda)
    slope = np.polyfit(np.arange(len(eda)), eda,1)[0] if len(eda)>1 else 0
    try:
        eda_cleaned = nk.eda_clean(eda, sampling_rate=fs)
        eda_decomp = nk.eda_phasic(eda_cleaned, sampling_rate=fs)
        scl, scr = eda_decomp["EDA_Tonic"], eda_decomp["EDA_Phasic"]
        n_scr = len(nk.eda_findpeaks(scr)["SCR_Peaks"])
        mean_pamp = np.mean(scr) if n_scr>0 else 0
        auc_scr = np.trapz(np.abs(scr))
    except:
        scl, scr, n_scr, mean_pamp, auc_scr = 0,0,0,0,0
    return [
        mean_eda, std_eda, min_eda, max_eda, max_eda-min_eda, slope,
        np.mean(scl), np.std(scl), np.std(scr), 0, n_scr, mean_pamp, auc_scr
    ]

def extract_subwindow_features(subwindow_df):
    features = []
    features.extend(compute_hrv_from_bvp_segment(subwindow_df["BVP"].values))
    features.extend(compute_acc_features(subwindow_df[["ACC_x","ACC_y","ACC_z"]].values))
    features.extend(compute_temp_features(subwindow_df["TEMP"].values))
    features.extend(compute_eda_features(subwindow_df["EDA"].values))
    return features

# --------------------------
# Process one subject
# --------------------------
def process_subject(subject_number):
    sub = Subject(DATA_PATH, subject_number)
    window_df = sub.get_wrist_df()

    all_subwindow_features = []
    all_labels = []

    # Iterate over 60s windows (same as FFT pipeline)
    windows, window_labels = create_windows(window_df, window_sec=60, fs=FS)

    for win_idx, window in enumerate(windows):
        window_features = []

        # Extract overlapping subwindows for each signal
        for signal_name, duration_sec in SIGNAL_SUBWINDOW_SECONDS.items():
            subwindows = create_subwindows(window, signal_name, duration_sec, fs=FS, step_sec=0.25)

            for sw_df in subwindows:
                features = extract_subwindow_features(sw_df)
                window_features.append(features)

        # Flatten features of all subwindows in the window into one vector per window
        # Option 1: average features across subwindows (similar to FFT averaging)
        window_features_avg = np.mean(window_features, axis=0)
        all_subwindow_features.append(window_features_avg)
        all_labels.append(window_labels[win_idx])

    X_eng = np.array(all_subwindow_features, dtype=np.float32)
    y_labels = np.array(all_labels, dtype=np.int32)

    print(f"Subject {subject_number}: X_eng shape = {X_eng.shape}, y shape = {y_labels.shape}")

    return X_eng, y_labels


# --------------------------
# Engineered Feature Names (ORDER MUST MATCH extraction)
# --------------------------

HRV_FEATURE_NAMES = [
    "HRV_mean_RR",
    "HRV_std_RR",
    "HRV_RMSSD",
    "HRV_pNN50",
    "HRV_LF_HF_ratio",
    "HR_mean",
    "HR_std"
]

ACC_FEATURE_NAMES = [
    "ACC_x_mean", "ACC_x_std",
    "ACC_y_mean", "ACC_y_std",
    "ACC_z_mean", "ACC_z_std",
    "ACC_mag_mean", "ACC_mag_std",
    "ACC_xyz_mean_sum",
    "ACC_xyz_std_sum"
]

TEMP_FEATURE_NAMES = [
    "TEMP_mean",
    "TEMP_std",
    "TEMP_min",
    "TEMP_max",
    "TEMP_range",
    "TEMP_slope"
]

EDA_FEATURE_NAMES = [
    "EDA_mean",
    "EDA_std",
    "EDA_min",
    "EDA_max",
    "EDA_range",
    "EDA_slope",
    "EDA_tonic_mean",
    "EDA_tonic_std",
    "EDA_phasic_std",
    "EDA_phasic_dummy",   # <-- return 0 here
    "EDA_num_SCR",
    "EDA_mean_phasic_amp",
    "EDA_AUC_phasic"
]

ENGINEERED_FEATURE_NAMES = (
    HRV_FEATURE_NAMES
    + ACC_FEATURE_NAMES
    + TEMP_FEATURE_NAMES
    + EDA_FEATURE_NAMES
)

# --------------------------
# Process all subjects and save
# --------------------------
FEATURES_PATH = os.path.join(DATA_PATH, "Features_FFT")
os.makedirs(FEATURES_PATH, exist_ok=True)

for sid in SUBJECT_IDS:
    print(f"Processing subject {sid}...")
    X_eng, y_labels = process_subject(sid)
    np.savez(
        os.path.join(FEATURES_PATH, f"S{sid}_fft_feat.npz"),
        X_feat=np.array(X_eng, dtype=np.float32),
        y=np.array(y_labels, dtype=np.int32),
        feature_names=np.array(ENGINEERED_FEATURE_NAMES)
    )
