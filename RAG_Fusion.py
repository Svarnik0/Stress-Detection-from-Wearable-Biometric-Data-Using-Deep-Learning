import os
import pickle
import numpy as np
import pandas as pd
import scipy.signal
from scipy import signal
from scipy.fft import fft, fftfreq
import tensorflow as tf
from sklearn.neighbors import NearestNeighbors
import shap
# ==========================================================
# CONFIG
# ==========================================================

DATA_PATH = "wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"
FEATURES_PATH = os.path.join(DATA_PATH,"Features_FFT_Normalized")
MODEL_PATH = "models_hybrid/HybridCNN"

FS = 64
NUM_SIGNALS = 6
NUM_FFT_BINS = 210

SIGNAL_NAMES = ["ACC_x","ACC_y","ACC_z","BVP","EDA","TEMP"]

SIGNAL_SUBWINDOW_SECONDS = {
    "ACC_x":7,
    "ACC_y":7,
    "ACC_z":7,
    "BVP":30,
    "EDA":30,
    "TEMP":35
}

SUBJECT_IDS = [2,3,4,5,6,7,8,9,10,11,13,14,15,16,17]

features_to_remove = ["EDA_phasic_dummy"]

# ==========================================================
# FILTER
# ==========================================================

def filter_signal(data,srate,lowcut=None,highcut=None):
    if lowcut and highcut:
        nyq = 0.5*srate
        b,a = signal.butter(4,[lowcut/nyq,highcut/nyq],btype='bandpass')
    elif lowcut:
        nyq = 0.5*srate
        b,a = signal.butter(2,lowcut/nyq,btype='highpass')
    elif highcut:
        nyq = 0.5*srate
        b,a = signal.butter(2,highcut/nyq,btype='lowpass')
    else:
        return data
    return signal.filtfilt(b,a,data)

# ==========================================================
# SUBJECT LOADER
# ==========================================================

class Subject:
    def __init__(self,sid):
        name = f"S{sid}"
        file = os.path.join(DATA_PATH,name,f"{name}.pkl")
        with open(file,"rb") as f:
            self.data = pickle.load(f,encoding="latin1")
        self.labels = self.data["label"]

    def dataframe(self):
        wrist = self.data["signal"]["wrist"]

        bvp = wrist["BVP"][:,0]
        eda = wrist["EDA"][:,0]
        temp = wrist["TEMP"][:,0]
        acc_x = wrist["ACC"][:,0]
        acc_y = wrist["ACC"][:,1]
        acc_z = wrist["ACC"][:,2]

        bvp = filter_signal(bvp,64,0.5,8)
        eda = filter_signal(eda,4,0.05,1)
        temp = filter_signal(temp,4,0.01,0.5)
        acc_x = filter_signal(acc_x,32,highcut=10)
        acc_y = filter_signal(acc_y,32,highcut=10)
        acc_z = filter_signal(acc_z,32,highcut=10)

        n = len(bvp)
        eda = scipy.signal.resample(eda,n)
        temp = scipy.signal.resample(temp,n)
        acc_x = scipy.signal.resample(acc_x,n)
        acc_y = scipy.signal.resample(acc_y,n)
        acc_z = scipy.signal.resample(acc_z,n)

        df = pd.DataFrame({
            "BVP":bvp,
            "EDA":eda,
            "ACC_x":acc_x,
            "ACC_y":acc_y,
            "ACC_z":acc_z,
            "TEMP":temp
        })

        label_df = pd.DataFrame(self.labels,columns=["label"])
        label_df.index = pd.to_datetime(np.arange(len(label_df))/700,unit="s")
        df.index = pd.to_datetime(np.arange(len(df))/64,unit="s")

        df = df.join(label_df)
        df["label"] = df["label"].fillna(method="ffill")
        df = df[~df["label"].isin([0,4,5,6,7])]
        df["label"] = df["label"].replace({1:0,2:1,3:0})

        df.reset_index(drop=True,inplace=True)
        df = (df-df.min())/(df.max()-df.min())
        return df

# ==========================================================
# WINDOWING
# ==========================================================

def most_common(lst):
    lst = list(lst)
    return max(set(lst), key=lst.count)

def create_windows(df):
    window_len = FS*60
    windows=[]
    labels=[]
    for start in range(0,len(df),window_len):
        w = df.iloc[start:start+window_len]
        if len(w)==window_len:
            windows.append(w)
            labels.append(int(most_common(w["label"])))
    return windows,labels

# ==========================================================
# SUBWINDOWS
# ==========================================================

def create_subwindows(window,signal_name,duration):
    sub_len = FS*duration
    shift = int(FS*0.25)
    subs=[]
    for start in range(0,FS*60,shift):
        if start+sub_len<=FS*60:
            subs.append(window[signal_name].iloc[start:start+sub_len])
    return subs

# ==========================================================
# FFT
# ==========================================================

def fft_subwindows(subs,duration):
    freqs_all=[]
    amps_all=[]
    N = FS*duration
    for sw in subs:
        y = np.asarray(sw)
        yf = fft(y)
        freqs = fftfreq(N,1/FS)
        half=N//2
        amps = np.abs(yf[:half])
        freqs = np.abs(freqs[:half])
        idx = amps.argsort()[::-1]
        freqs_all.append(freqs[idx])
        amps_all.append(amps[idx])
    return np.asarray(freqs_all),np.asarray(amps_all)

# ==========================================================
# FEATURE PIPELINE
# ==========================================================

def process_subject(df):
    windows,labels = create_windows(df)
    X=[]
    for w in windows:
        signal_features=[]
        for signal_name,duration in SIGNAL_SUBWINDOW_SECONDS.items():
            subs = create_subwindows(w,signal_name,duration)
            _,amps = fft_subwindows(subs,duration)
            avg = np.mean(amps,axis=0)[:NUM_FFT_BINS]
            signal_features.append(avg)
        X.append(np.array(signal_features))
    return np.asarray(X),np.asarray(labels)

# ==========================================================
# LOAD ENGINEERED FEATURES
# ==========================================================

npz = np.load(os.path.join(FEATURES_PATH,f"S{SUBJECT_IDS[0]}_fft_feat.npz"))
eng_feature_names = npz["feature_names"].tolist()
keep_indices = [i for i,f in enumerate(eng_feature_names) if f not in features_to_remove]
eng_feature_names = [eng_feature_names[i] for i in keep_indices]

def load_engineered_features(subject_id):
    npz_file = os.path.join(FEATURES_PATH,f"S{subject_id}_fft_feat.npz")
    data = np.load(npz_file)
    X = data["X_feat"][:,keep_indices]
    y = data["y"]
    return X,y

# ==========================================================
# EXPLAINABILITY HELPERS
# ==========================================================

def signal_energy(x):
    energies=[]
    for s in range(x.shape[1]):
        energies.append(np.mean(np.abs(x[0,s,:,0])))
    return energies


def feature_contribution(model, x_fft, x_eng, base_prob):
    eng_imp = []
    for f in range(x_eng.shape[1]):
        x_mod = x_eng.copy()
        x_mod[:, f] = 0
        prob = model.predict([x_fft, x_mod], verbose=0)[0][1]
        eng_imp.append(base_prob - prob)
    return eng_imp

# ==========================================================
# RAG RETRIEVAL
# ==========================================================

def build_retriever(X_fft,X_eng,y):
    flat_fft=X_fft.reshape(len(X_fft),-1)
    flat=np.concatenate([flat_fft,X_eng],axis=1)
    knn=NearestNeighbors(n_neighbors=3)
    knn.fit(flat)
    return knn,flat,y

# ==========================================================
# EXPLAINABILITY FUNCTIONS
# ==========================================================

def rag_signal_comparison(x_fft, x_eng, knn):
    # Flatten FFT
    flat_fft = x_fft.reshape(1, -1)
    # Concatenate engineered features
    flat = np.concatenate([flat_fft, x_eng], axis=1)

    # Query nearest neighbors
    dist, idx = knn.kneighbors(flat)

    # Retrieve similar windows
    retrieved_fft_eng = knn._fit_X[idx[0]]  # all features (FFT + engineered)

    # Separate FFT features from retrieved (assumes same shape as x_fft)
    num_fft = x_fft.shape[1] * x_fft.shape[2]  # NUM_SIGNALS * NUM_FFT_BINS
    retrieved_fft = retrieved_fft_eng[:, :num_fft]

    # Compute mean of retrieved FFT windows
    retrieved_mean_fft = retrieved_fft.mean(axis=0).reshape(x_fft.shape[1], x_fft.shape[2])

    # Compute per-signal difference
    signal_diff = np.mean(np.abs(x_fft[0, :, :, 0] - retrieved_mean_fft), axis=1)

    return signal_diff


# ==========================================================
# CLASS-CONDITIONAL SIGNAL BASELINES
# ==========================================================

def compute_class_signal_templates(train_fft, train_y):

    stress = train_fft[train_y == 1]
    nonstress = train_fft[train_y == 0]

    stress_template = np.mean(stress, axis=0)
    nonstress_template = np.mean(nonstress, axis=0)

    return stress_template, nonstress_template


def signal_similarity_to_classes(x_fft, stress_template, nonstress_template):

    sig = x_fft[0, :, :, 0]

    stress_diff = np.mean(np.abs(sig - stress_template[:,:,0]), axis=1)
    nonstress_diff = np.mean(np.abs(sig - nonstress_template[:,:,0]), axis=1)

    return stress_diff, nonstress_diff


def physiological_state_summary(stress_diff, nonstress_diff):

    summary = []

    for i, name in enumerate(SIGNAL_NAMES):

        if stress_diff[i] < nonstress_diff[i]:
            state = "Signal Exhibits Possible Stress Patterns"
        else:
            state = "Signal does not Exhibit Stress Patterns"

        summary.append(f"{name}: {state}")

    return summary


# ==========================================================
# PHYSIOLOGICAL RULE INTERPRETATION
# ==========================================================

def physiological_rules(feature_dict):

    rules = []

    if "HR_mean" in feature_dict and feature_dict["HR_mean"] > 85:
        rules.append("Elevated heart rate detected")

    if "HRV_std_RR" in feature_dict and feature_dict["HRV_std_RR"] < thresholds["HRV_std_RR"]["low"]:
        rules.append("Reduced heart rate variability")

    if "HRV_pNN50" in feature_dict and feature_dict["HRV_pNN50"] < thresholds["HRV_pNN50"]["low"]:
        rules.append("Low parasympathetic activity")

    if feature_dict["TEMP_mean"] < thresholds["TEMP_mean"]["low"]:
        rules.append("Possible peripheral vasoconstriction")

    if feature_dict["EDA_AUC_phasic"] > thresholds["EDA_AUC_phasic"]["high"]:
        rules.append("Elevated electrodermal activity")

    return rules

PHYSIO_RULES = {
    "BVP": {        # Heart rate proxy
        "high": 7.394,  # 80th percentile
        "low": 4.978,   # 20th percentile
        "desc": "Elevated heart rate"
    },
    "EDA": {        # Electrodermal activity
        "high": 6.208,  # 80th percentile
        "low": 3.282,   # 20th percentile
        "desc": "High arousal / sweating"
    },
    "TEMP": {       # Skin temperature
        "high": 10.012, # 80th percentile
        "low": 7.729,   # 20th percentile
        "desc": "Temperature deviation"
    },
    "ACC_x": {      # Movement
        "high": 1.555, # 80th percentile
        "low": 1.084,  # 20th percentile
        "desc": "High movement"
    },
    "ACC_y": {
        "high": 1.523, # 80th percentile
        "low": 0.689,  # 20th percentile
        "desc": "High movement"
    },
    "ACC_z": {
        "high": 1.580, # 80th percentile
        "low": 1.034,  # 20th percentile
        "desc": "High movement"
    },
}


def physiological_rules_summary(window_array):

    summary = []

    # Convert to DataFrame for easier column access
    df = pd.DataFrame({name: window_array[i,:,0] for i,name in enumerate(SIGNAL_NAMES)})

    for signal in SIGNAL_NAMES:
        vals = df[signal].values
        mean_val = np.mean(vals)

        rule = PHYSIO_RULES.get(signal, None)
        if not rule:
            continue

        # Determine HIGH / LOW / NORMAL
        if mean_val > rule["high"]:
            level = "HIGH"
        elif mean_val < rule["low"]:
            level = "LOW"
        else:
            level = "Normal"

        # Level-specific interpretations
        if signal == "BVP":
            if level == "HIGH":
                desc = "Elevated heart rhythm → possible sympathetic activation / stress"
            elif level == "LOW":
                desc = "Reduced heart rhythm → parasympathetic dominance / relaxation"
            else:
                desc = "Normal heart rhythm"
        elif signal == "EDA":
            if level == "HIGH":
                desc = "High sympathetic arousal → stress or excitement"
            elif level == "LOW":
                desc = "Low arousal → relaxed / calm"
            else:
                desc = "Baseline arousal"
        elif signal == "TEMP":
            if level == "HIGH":
                desc = "High skin temperature → vasodilation / warmth"
            elif level == "LOW":
                desc = "Low skin temperature → vasoconstriction / stress-induced cooling"
            else:
                desc = "Normal skin temperature"
        elif signal in ["ACC_x", "ACC_y", "ACC_z"]:
            if level == "HIGH":
                desc = "High movement → active / restlessness"
            elif level == "LOW":
                desc = "Low movement → sedentary / low activity"
            else:
                desc = "Normal movement"

        summary.append(f"{signal}: {level} → {desc}")

    return summary

# ==========================================================
# REALTIME INTERFACE
# ==========================================================

def realtime_interface_extended(model, X_fft, X_eng, y_true, knn, train_labels, stress_template, nonstress_template, explainer):

    for i in range(len(X_fft)):

        x_fft = X_fft[i:i+1]
        x_eng = X_eng[i:i+1]

        global current_fft_window
        current_fft_window = x_fft

        prob = model.predict([x_fft, x_eng], verbose=0)[0][1]
        pred = int(prob >= 0.5)
        gt = int(y_true[i])

        print(f"\nWindow {i}")
        print("-------------------------")
        print("Prediction:", pred)
        print("Ground Truth:", gt)
        print("Stress Probability:", round(prob, 4))

        # ------------------------------------------------
        # SIGNAL ENERGY
        # ------------------------------------------------

        energies = signal_energy(x_fft)

        print("\nSignal contribution:")
        for name, e in sorted(zip(SIGNAL_NAMES, energies), key=lambda z: -z[1]):
            print(name, round(e,4))

        # ------------------------------------------------
        # TOP FREQUENCIES
        # ------------------------------------------------

        print("\nTop Frequencies (Hz, amplitude)")

        for s, name in enumerate(SIGNAL_NAMES):
            duration = SIGNAL_SUBWINDOW_SECONDS[name]
            amps = x_fft[0, s, :, 0]
            N = FS * duration
            freqs = np.fft.fftfreq(N, 1 / FS)[:NUM_FFT_BINS]
            top_idx = np.argsort(amps)[::-1][:5]
            top_list = [(float(round(freqs[i],2)), float(round(amps[i],2))) for i in top_idx]
            top_str = ", ".join([f"{hz}Hz ({amp})" for hz, amp in top_list])
            print(f"{name}: {top_str}")

        # ------------------------------------------------
        # CLASS-CONDITIONAL PHYSIOLOGY
        # ------------------------------------------------

        stress_diff, nonstress_diff = signal_similarity_to_classes(
            x_fft,
            stress_template,
            nonstress_template
        )

        summary = physiological_state_summary(stress_diff, nonstress_diff)

        print("\nPhysiological Signal State:")

        for s in summary:
            print("-", s)

        # ------------------------------------------------
        # SHAP FEATURE IMPORTANCE
        # ------------------------------------------------

        shap_values = explainer.shap_values(x_eng, nsamples=100)

        if isinstance(shap_values, list):
            shap_vals = shap_values[0][0]
        else:
            shap_vals = shap_values[0]

        shap_vals = np.array(shap_vals).flatten()

        feature_importance = list(zip(eng_feature_names, shap_vals, x_eng[0]))

        feature_importance = sorted(feature_importance, key=lambda x: abs(x[1]), reverse=True)

        print("\nTop Physiological Drivers (SHAP):")

        for name, val, feat in feature_importance[:5]:
            direction = "increases" if val > 0 else "decreases"
            print(f"{name} ({round(feat,3)}) → {direction} ({round(val,4)})")

        # ------------------------------------------------
        # PHYSIOLOGICAL RULE EXPLANATION
        # ------------------------------------------------

        feature_dict = {name: x_eng[0,i] for i,name in enumerate(eng_feature_names)}
        rules = physiological_rules(feature_dict)

        print("\nPhysiological Interpretation:")

        if len(rules) == 0:
            print("No strong physiological rule triggers")
        else:
            for r in rules:
                print("-", r)

        # ------------------------------------------------
        # RAG RETRIEVAL
        # ------------------------------------------------

        flat = np.concatenate([x_fft.reshape(1, -1), x_eng], axis=1)

        dist, idx = knn.kneighbors(flat)

        rule_based_summary = physiological_rules_summary(X_fft[i])
        print("\nPhysiological Assessment:")
        for s in rule_based_summary:
            print("-", s)

        print("\nMost similar training windows:")

        for j in idx[0]:
            print("Label:", train_labels[j])

# ==========================================================
# MAIN
# ==========================================================


def build_shap_explainer(model, train_eng):

    print("Building SHAP explainer")

    background_samples = train_eng[np.random.choice(len(train_eng), 20, replace=False)]

    def shap_model_predict(x):

        global current_fft_window

        x = np.array(x)

        # repeat the current FFT window for the shap batch
        x_fft_rep = np.repeat(current_fft_window, len(x), axis=0)

        preds = model.predict([x_fft_rep, x], verbose=0)

        return preds

    explainer = shap.KernelExplainer(shap_model_predict, background_samples)

    return explainer


print("\nLoading dataset")
all_fft=[]
all_eng=[]
all_y=[]

for sid in SUBJECT_IDS:
    print("Processing S",sid)
    df=Subject(sid).dataframe()
    X_fft,y=process_subject(df)
    X_fft=X_fft.reshape(-1,NUM_SIGNALS,NUM_FFT_BINS,1)
    X_eng,_=load_engineered_features(sid)
    all_fft.append(X_fft)
    all_eng.append(X_eng)
    all_y.append(y)

train_fft=np.concatenate(all_fft)
train_eng=np.concatenate(all_eng)
train_y=np.concatenate(all_y)

knn, _, train_labels = build_retriever(train_fft, train_eng, train_y)

stress_template, nonstress_template = compute_class_signal_templates(
    train_fft,
    train_y
)


def compute_percentile_thresholds(train_eng, feature_names):

    thresholds = {}

    for f in ["HRV_std_RR", "HRV_pNN50", "TEMP_mean", "EDA_AUC_phasic"]:

        idx = feature_names.index(f)
        vals = train_eng[:, idx]

        thresholds[f] = {
            "low": np.percentile(vals, 20),   # bottom 20% = reduced
            "high": np.percentile(vals, 80)
        }

        print(f, "low:", thresholds[f]["low"], "high:", thresholds[f]["high"])

    return thresholds

thresholds = compute_percentile_thresholds(train_eng, eng_feature_names)

# ==========================================================
# REALTIME SIMULATION
# ==========================================================

for sid in SUBJECT_IDS:
    print(f"\n\n==============================")
    print(f"Fusion CNN - Simulating real-time stress detection for S{sid}")
    print("==============================")
    idx=SUBJECT_IDS.index(sid)
    X_fft=all_fft[idx]
    X_eng=all_eng[idx]
    y_test=all_y[idx]

    model_file=os.path.join(MODEL_PATH,f"fusion_s{sid}_best.h5")
    print("Loading model:",model_file)
    model=tf.keras.models.load_model(model_file)

    current_fft_window = train_fft[:1]

    explainer = build_shap_explainer(model, train_eng)

    realtime_interface_extended(
        model,
        X_fft,
        X_eng,
        y_test,
        knn,
        train_labels,
        stress_template,
        nonstress_template,
        explainer
    )