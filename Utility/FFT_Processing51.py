import os
import pickle
import numpy as np
import pandas as pd
import scipy.signal
from scipy.fft import fft, fftfreq
import neurokit2 as nk
from scipy.signal import find_peaks, welch
from scipy.interpolate import interp1d
from scipy import signal
import warnings
warnings.filterwarnings("ignore")

# --------------------------
# Config
# --------------------------
DATA_PATH = "../wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"
SUBJECT_IDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
FS = 64  # unified sampling rate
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

def most_common(lst):
    return max(set(lst), key=lst.count)

def resample_signal(sig, target_len):
    """Resample 1D array to target length"""
    return scipy.signal.resample(sig, target_len)

def fft_subwindows(subwindows, duration_sec, fs):
    N = fs * duration_sec
    freqs_all, amps_all = [], []
    for sw in subwindows:
        y = np.asarray(sw)
        yf = fft(y)
        freqs = fftfreq(N, 1/fs)
        half = N // 2
        amps = np.abs(yf[:half])
        freqs = np.abs(freqs[:half])
        idx = amps.argsort()[::-1]
        freqs_all.append(freqs[idx])
        amps_all.append(amps[idx])
    return np.asarray(freqs_all), np.asarray(amps_all)

def average_fft_over_subwindows(fft_magnitudes):
    return np.mean(fft_magnitudes, axis=0)

# --------------------------
# Load subject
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
        label_df = pd.DataFrame(self.labels, columns=["label"])
        label_df.index = pd.to_datetime(np.arange(len(label_df))/700, unit="s")
        df.index = pd.to_datetime(np.arange(len(df))/FS, unit="s")
        df = df.join(label_df, how="left")
        df["label"] = df["label"].fillna(method="ffill")
        df = df[~df["label"].isin([0,4,5,6,7])]
        df["label"] = df["label"].replace({1:0, 2:1, 3:0})
        df.reset_index(drop=True, inplace=True)
        df = (df - df.min()) / (df.max() - df.min())
        return df

# --------------------------
# Windowing
# --------------------------
def create_windows(df, window_sec=60, fs=FS):
    window_len = window_sec * fs
    windows, labels = [], []
    for start in range(0, len(df), window_len):
        w = df.iloc[start:start+window_len]
        if len(w) == window_len:
            windows.append(w)
            labels.append(int(most_common(w["label"].tolist())))
    return windows, labels

def create_subwindows(window: pd.DataFrame, duration_sec_dict=SIGNAL_SUBWINDOW_SECONDS, fs=FS, step_sec=0.25):
    """
    Returns a list of subwindows (DataFrames) containing all signals,
    with subwindow duration taken per signal type, aligned with original pipeline.
    """
    subwindows_dict = {sig: [] for sig in duration_sec_dict.keys()}

    for sig, dur in duration_sec_dict.items():
        sub_len = int(FS * dur)
        step = int(FS * step_sec)
        for start in range(0, len(window) - sub_len + 1, step):
            subwindows_dict[sig].append(window.iloc[start:start+sub_len])

    return subwindows_dict


# --------------------------
# Engineered feature functions
# --------------------------
HRV_NAMES = [
    "HRV_mean_rr","HRV_sdnn","HRV_rmssd","HRV_pnn50",
    "HRV_lf_power","HRV_hf_power","HRV_total_power",
    "HRV_lf_hf_ratio","HRV_lf_norm","HRV_hf_norm",
    "HRV_hr_mean","HRV_hr_std"
]

def compute_hrv_from_bvp_segment(bvp_segment, fs=64, interp_fs=4):
    bvp = np.asarray(bvp_segment).flatten()
    if len(bvp) < int(0.5 * fs):
        return None

    try:
        bvp_filt = signal.filtfilt(*signal.butter(2, [0.7/(fs/2), 4.5/(fs/2)], btype='bandpass'), bvp)
    except:
        bvp_filt = bvp

    peaks, _ = find_peaks(bvp_filt, distance=int(0.4 * fs))
    if len(peaks) < 2:
        return None

    peak_times = peaks / fs
    rri_sec = np.diff(peak_times)
    rri_ms = rri_sec * 1000.0
    diff_rr = np.diff(rri_ms)

    mean_rr = np.mean(rri_ms)
    sdnn = np.std(rri_ms)
    rmssd = np.sqrt(np.mean(diff_rr**2)) if diff_rr.size else 0
    pnn50 = np.sum(np.abs(diff_rr) > 50) / diff_rr.size * 100 if diff_rr.size else 0

    # Frequency-domain
    try:
        f_interp = interp1d(peak_times[1:], rri_sec, kind="cubic", fill_value="extrapolate")
        t_interp = np.arange(peak_times[1], peak_times[-1], 1/interp_fs)
        rri_interp = signal.detrend(f_interp(t_interp))
        f, psd = welch(rri_interp, fs=interp_fs, nperseg=min(128, len(rri_interp)))
    except:
        return None

    lf_band = (f >= 0.04) & (f < 0.15)
    hf_band = (f >= 0.15) & (f <= 0.4)
    total_band = (f >= 0.04) & (f <= 0.4)

    lf_power = np.trapz(psd[lf_band], f[lf_band]) if np.any(lf_band) else 0
    hf_power = np.trapz(psd[hf_band], f[hf_band]) if np.any(hf_band) else 0
    total_power = np.trapz(psd[total_band], f[total_band]) if np.any(total_band) else lf_power + hf_power

    lf_hf_ratio = lf_power / hf_power if hf_power > 0 else 0
    lf_norm = (lf_power / total_power) * 100 if total_power > 0 else 0
    hf_norm = (hf_power / total_power) * 100 if total_power > 0 else 0

    inst_hr = 60.0 / rri_sec
    hr_mean = np.mean(inst_hr)
    hr_std = np.std(inst_hr)

    return {
        "mean_rr": mean_rr,
        "sdnn": sdnn,
        "rmssd": rmssd,
        "pnn50": pnn50,
        "lf_power": lf_power,
        "hf_power": hf_power,
        "total_power": total_power,
        "lf_hf_ratio": lf_hf_ratio,
        "lf_norm": lf_norm,
        "hf_norm": hf_norm,
        "hr_mean": hr_mean,
        "hr_std": hr_std,
    }

def compute_acc_features(acc_segment, fs=64):
    acc = np.asarray(acc_segment)
    if acc.ndim == 1:
        acc = acc[:, None]

    x, y, z = acc[:, 0], acc[:, 1], acc[:, 2]
    mag = np.sqrt(x**2 + y**2 + z**2)

    mean_x, std_x = np.mean(x), np.std(x)
    mean_y, std_y = np.mean(y), np.std(y)
    mean_z, std_z = np.mean(z), np.std(z)
    mean_3d, std_3d = np.mean(mag), np.std(mag)

    sum_mean_xyz = mean_x + mean_y + mean_z
    sum_std_xyz = std_x + std_y + std_z

    dt = 1.0 / fs
    absint_x = np.sum(np.abs(x)) * dt
    absint_y = np.sum(np.abs(y)) * dt
    absint_z = np.sum(np.abs(z)) * dt
    absint_3d = np.sum(np.abs(mag)) * dt

    nperseg = min(128, max(8, len(x)))
    try:
        f_x, pxx = welch(x, fs=fs, nperseg=nperseg)
        f_y, pyy = welch(y, fs=fs, nperseg=nperseg)
        f_z, pzz = welch(z, fs=fs, nperseg=nperseg)
        f_mag, pmm = welch(mag, fs=fs, nperseg=nperseg)
        fpeak_x = f_x[np.argmax(pxx)] if np.any(pxx) else 0
        fpeak_y = f_y[np.argmax(pyy)] if np.any(pyy) else 0
        fpeak_z = f_z[np.argmax(pzz)] if np.any(pzz) else 0
        fpeak_3d = f_mag[np.argmax(pmm)] if np.any(pmm) else 0
    except:
        fpeak_x = fpeak_y = fpeak_z = fpeak_3d = 0

    vals = [
        mean_x, std_x, mean_y, std_y, mean_z, std_z,
        mean_3d, std_3d, sum_mean_xyz, sum_std_xyz,
        absint_x, absint_y, absint_z, absint_3d,
        fpeak_x, fpeak_y, fpeak_z, fpeak_3d
    ]
    names = [
        "ACC_mean_x", "ACC_std_x","ACC_mean_y", "ACC_std_y",
        "ACC_mean_z", "ACC_std_z","ACC_mean_3d", "ACC_std_3d",
        "ACC_sum_mean_xyz","ACC_sum_std_xyz",
        "ACC_absint_x","ACC_absint_y","ACC_absint_z","ACC_absint_3d",
        "ACC_fpeak_x","ACC_fpeak_y","ACC_fpeak_z","ACC_fpeak_3d"
    ]
    return vals, names

def compute_bvp_features(bvp_segment):
    bvp = np.asarray(bvp_segment)
    return [np.mean(bvp), np.std(bvp)], ["BVP_mean", "BVP_std"]

def compute_temp_features(temp_segment):
    temp = np.asarray(temp_segment)
    mean_t,std_t = np.mean(temp), np.std(temp)
    min_t,max_t = np.min(temp), np.max(temp)
    slope = np.polyfit(np.arange(len(temp)), temp,1)[0] if len(temp)>1 else 0
    return [mean_t,std_t,min_t,max_t,max_t-min_t,slope], ["TEMP_mean","TEMP_std","TEMP_min","TEMP_max","TEMP_range","TEMP_slope"]

def compute_eda_features(eda_segment, fs=64):
    eda = np.asarray(eda_segment)
    mean_eda,std_eda,min_eda,max_eda = np.mean(eda), np.std(eda), np.min(eda), np.max(eda)
    slope = np.polyfit(np.arange(len(eda)), eda,1)[0] if len(eda)>1 else 0
    try:
        eda_cleaned = nk.eda_clean(eda, sampling_rate=fs)
        eda_decomp = nk.eda_phasic(eda_cleaned, sampling_rate=fs)
        scl,scr = eda_decomp["EDA_Tonic"], eda_decomp["EDA_Phasic"]
        n_scr = len(nk.eda_findpeaks(scr)["SCR_Peaks"])
        mean_pamp = np.mean(scr) if n_scr>0 else 0
        auc_scr = np.trapz(np.abs(scr))
    except:
        scl,std_eda,scr,n_scr,mean_pamp,auc_scr = 0,0,0,0,0,0
    vals = [mean_eda,std_eda,min_eda,max_eda,max_eda-min_eda,slope,
            np.mean(scl),np.std(scl),np.std(scr),0,n_scr,mean_pamp,auc_scr]
    names = ["EDA_mean","EDA_std","EDA_min","EDA_max","EDA_range","EDA_slope",
             "SCL_mean","SCL_std","SCR_std","SCR_time_corr","SCR_count","SCR_mean_amplitude","SCR_auc"]
    return vals, names

def extract_window_features(window_df):
    feat_vec = []
    feat_names = []

    # --- HRV ---
    hrv = compute_hrv_from_bvp_segment(window_df["BVP"].values)
    if hrv:
        vals = [
            hrv["mean_rr"], hrv["sdnn"], hrv["rmssd"], hrv["pnn50"],
            hrv["lf_power"], hrv["hf_power"], hrv["total_power"],
            hrv["lf_hf_ratio"], hrv["lf_norm"], hrv["hf_norm"],
            hrv["hr_mean"], hrv["hr_std"]
        ]
    else:
        vals = [np.nan] * 12
    feat_vec.extend(vals)
    feat_names.extend(HRV_NAMES)

    # --- BVP ---
    vals, names = compute_bvp_features(window_df["BVP"].values)
    feat_vec.extend(vals)
    feat_names.extend(names)

    # --- ACC ---
    vals, names = compute_acc_features(window_df[["ACC_x","ACC_y","ACC_z"]].values, fs=FS)
    feat_vec.extend(vals)
    feat_names.extend(names)

    # --- TEMP ---
    vals, names = compute_temp_features(window_df["TEMP"].values)
    feat_vec.extend(vals)
    feat_names.extend(names)

    # --- EDA ---
    vals, names = compute_eda_features(window_df["EDA"].values, fs=FS)
    feat_vec.extend(vals)
    feat_names.extend(names)

    return feat_vec, feat_names

# --------------------------
# FFT feature names
# --------------------------
def get_fft_feature_names():
    names = []
    for sig, dur in SIGNAL_SUBWINDOW_SECONDS.items():
        for k in range(210):
            names.append(f"{sig}_fft_bin{k}")
    return names

# --------------------------
# Main processing
# --------------------------
def process_subject(subject_number):
    sub = Subject(DATA_PATH, subject_number)
    df = sub.get_wrist_df()
    windows, window_labels = create_windows(df)

    all_window_features = []
    all_labels = []

    for win_idx, win_df in enumerate(windows):
        subwindow_features = []

        # Extract subwindows per signal
        for sig, dur in SIGNAL_SUBWINDOW_SECONDS.items():
            subs = create_subwindows(win_df, {sig: dur}, fs=FS, step_sec=0.25)[sig]
            for sw_df in subs:
                feat_vec, _ = extract_window_features(sw_df)  # Use existing function
                subwindow_features.append(feat_vec)

        # Average features across all subwindows
        window_feat_avg = np.nanmean(subwindow_features, axis=0)
        all_window_features.append(window_feat_avg)
        all_labels.append(window_labels[win_idx])

    X_eng = np.array(all_window_features, dtype=np.float32)
    y_labels = np.array(all_labels, dtype=np.int32)

    print(f"Subject {subject_number}: X_eng shape = {X_eng.shape}, y shape = {y_labels.shape}")

    return X_eng, y_labels, extract_window_features(windows[0])[1]  # feature names


# --------------------------
# Process all subjects
# --------------------------
npz_save_path = r"C:\Users\Nick\.cache\kagglehub\datasets\orvile\wesad-wearable-stress-affect-detection-dataset\versions\1\WESAD\Features_FFT51"
os.makedirs(npz_save_path, exist_ok=True)

for sid in SUBJECT_IDS:
    print(f"Processing and saving subject {sid}...")
    X_combined, y_labels, feature_names = process_subject(sid)

    # Save as .npz
    np.savez(
        os.path.join(npz_save_path, f"S{sid}_fft_feat.npz"),
        X_feat=X_combined.astype(np.float32),
        y=np.array(y_labels).astype(np.int32),
        feature_names=np.array(feature_names)
    )