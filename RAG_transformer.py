import os
import pickle
import numpy as np
import pandas as pd
import scipy.signal
from scipy import signal
from scipy.fft import fft, fftfreq
import tensorflow as tf
from sklearn.neighbors import NearestNeighbors
import tensorflow as tf
from tensorflow import keras
import os
import numpy as np
from tensorflow.keras import layers

# ==========================================================
# CONFIG
# ==========================================================

DATA_PATH = "wesad-wearable-stress-affect-detection-dataset/versions/1/WESAD"
MODEL_PATH = "models/E4"
FS = 64
SEED = 42

SIGNAL_SUBWINDOW_SECONDS = {
    "ACC_x": 7,
    "ACC_y": 7,
    "ACC_z": 7,
    "BVP": 30,
    "EDA": 30,
    "TEMP": 35
}

SIGNAL_NAMES = list(SIGNAL_SUBWINDOW_SECONDS.keys())

SUBJECT_IDS = [2,3,4,5,6,7,8,9,10,11,13,14,15,16,17]

# ==========================================================
# FILTER
# ==========================================================

def filter(data, srate, lowcut=None, highcut=None):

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

    def __init__(self, main_path, sid):

        name = f"S{sid}"
        file = os.path.join(main_path,name,f"{name}.pkl")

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

        bvp = filter(bvp,64,0.5,8)
        eda = filter(eda,4,0.05,1)
        temp = filter(temp,4,0.01,0.5)

        acc_x = filter(acc_x,32,highcut=10)
        acc_y = filter(acc_y,32,highcut=10)
        acc_z = filter(acc_z,32,highcut=10)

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
    lst = list(lst)  # convert Series to list if it's not
    return max(set(lst), key=lst.count)

def create_windows(df):

    window_len = FS*60

    windows = []
    labels = []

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

    subs = []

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

        features={}

        for signal,duration in SIGNAL_SUBWINDOW_SECONDS.items():

            subs = create_subwindows(w,signal,duration)

            _,amps = fft_subwindows(subs,duration)

            avg = np.mean(amps,axis=0)[:210]

            features[signal]=avg

        X.append(pd.DataFrame(features).T)

    return X,labels

# ==========================================================
# EXPLAINABILITY
# ==========================================================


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
    df = pd.DataFrame({name: window_array[i,:] for i,name in enumerate(SIGNAL_NAMES)})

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

def signal_energy(x):
    energies=[]
    for s in range(x.shape[1]):
        energies.append(np.mean(np.abs(x[0,s,:])))
    return energies

def compute_class_signal_templates(train_fft, train_y):
    stress = train_fft[train_y == 1]
    nonstress = train_fft[train_y == 0]

    stress_template = np.mean(stress, axis=0)
    nonstress_template = np.mean(nonstress, axis=0)

    return stress_template, nonstress_template


def signal_similarity_to_classes(x_fft, stress_template, nonstress_template):

    sig = x_fft[0, :, :]

    stress_diff = np.mean(np.abs(sig - stress_template), axis=1)
    nonstress_diff = np.mean(np.abs(sig - nonstress_template), axis=1)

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
# RAG RETRIEVAL
# ==========================================================

def build_retriever(X_train,y_train):

    flat = X_train.reshape(len(X_train),-1)

    knn = NearestNeighbors(n_neighbors=3)
    knn.fit(flat)

    return knn,flat,y_train

# ==========================================================
# REALTIME INTERFACE
# ==========================================================

def realtime_interface(model,X_test,y_true,knn,train_flat,train_labels, stress_template, nonstress_template):

    print("\n============================")
    print("REAL TIME PREDICTION STREAM")
    print("============================")

    for i in range(len(X_test)):

        x = X_test[i:i+1]

        prob = model.predict(x,verbose=0)[0][1]

        pred = int(prob>=0.5)

        gt = int(y_true[i])

        print("\nWindow",i)
        print("-------------------------")
        print("Prediction:",pred)
        print("Ground Truth:",gt)
        print("Stress Probability:",round(prob,4))

        # energy
        energies = signal_energy(x)
        print("\nSignal contribution:")
        for name,e in sorted(zip(SIGNAL_NAMES,energies),key=lambda z:-z[1]):
            print(name,round(e,4))

        # frequencies
        print("\nTop Frequencies (Hz, amplitude)")

        for s, name in enumerate(SIGNAL_NAMES):
            duration = SIGNAL_SUBWINDOW_SECONDS[name]
            amps = x[0, s, :]
            N = FS * duration
            freqs = np.fft.fftfreq(N, 1 / FS)[:210]
            top_idx = np.argsort(amps)[::-1][:5]
            top_list = [(float(round(freqs[i],2)), float(round(amps[i],2))) for i in top_idx]
            top_str = ", ".join([f"{hz}Hz ({amp})" for hz, amp in top_list])
            print(f"{name}: {top_str}")

        stress_diff, nonstress_diff = signal_similarity_to_classes(
            x,
            stress_template,
            nonstress_template
        )
        summary = physiological_state_summary(stress_diff, nonstress_diff)
        print("\nPhysiological Signal State:")

        for s in summary:
            print("-", s)

        # retrieval
        flat = x.reshape(1,-1)

        dist,idx = knn.kneighbors(flat)

        rule_based_summary = physiological_rules_summary(X_test[i])
        print("\nPhysiological Assessment:")
        for s in rule_based_summary:
            print("-", s)

        print("\nMost similar training windows:")
        for j in idx[0]:
            print("Label:",train_labels[j])

# ==========================================================
# MAIN
# ==========================================================

print("\nLoading dataset")

all_X=[]
all_y=[]

for sid in SUBJECT_IDS:

    print("Processing S",sid)

    df = Subject(DATA_PATH,sid).dataframe()

    X,y = process_subject(df)

    X = np.asarray(X)

    all_X.append(X)
    all_y.append(np.asarray(y))

# combine training windows for retrieval

train_X = np.concatenate(all_X)
train_y = np.concatenate(all_y)

train_X = train_X[...,np.newaxis]

knn,train_flat,train_labels = build_retriever(train_X,train_y)

# ==========================================================
# MAIN - Transformer-based Realtime Simulation
# ==========================================================

os_name = "E4"
num_output_class = 2
subject_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]

# Transformer hyperparameters (must match training)
head_size = 128
num_heads = 2
ff_dim = 256
num_transformer_blocks = 1
mlp_units = [256]
mlp_dropout = 0.27606099749584057
dropout = 0.3736932106048628
lr = 0.00017541893487450815
num_epochs = 100  # must match the saved model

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
                num_transformer_blocks, mlp_units, dropout, mlp_dropout, seed=42):
    init = tf.keras.initializers.GlorotUniform(seed=seed)
    inputs = keras.Input(input_shape)
    x = inputs
    for _ in range(num_transformer_blocks):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout, seed)
    x = tf.keras.layers.GlobalAveragePooling1D(data_format="channels_first")(x)
    for dim in mlp_units:
        x = tf.keras.layers.Dense(dim, activation="relu", kernel_initializer=init)(x)
        x = tf.keras.layers.Dropout(mlp_dropout, seed=seed)(x)
    outputs = tf.keras.layers.Dense(num_output_class, activation="sigmoid",
                                    kernel_initializer=init)(x)
    return keras.Model(inputs, outputs)

print("\n============================")
print("REAL-TIME TRANSFORMER PREDICTION STREAM")
print("============================")

# Build the KNN retriever on all training windows
train_X = np.concatenate(all_X)  # all windows from all subjects
train_y = np.concatenate(all_y)

knn, train_flat, train_labels = build_retriever(train_X, train_y)
stress_template, nonstress_template = compute_class_signal_templates(
    train_X,
    train_y
)

for idx, sid in enumerate(subject_ids):
    print(f"\n==============================")
    print(f"Transformer - Simulating real-time stress detection for S{sid}")
    print("==============================")

    # Load test windows for this subject
    X_test = np.asarray(all_X[idx])
    y_test = np.asarray(all_y[idx])

    # Load Transformer model weights
    model_file = f"transformer_models/E4/wesad_{os_name}_binary_s{sid}_{num_epochs}.h5"
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Transformer model not found: {model_file}")

    # Rebuild model architecture
    input_shape = X_test.shape[1:]  # (signals, 210, 1)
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
    model.load_weights(model_file)

    model.compile(
        loss="binary_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    print(f"Loaded Transformer weights for S{sid}")

    # Call the existing realtime_interface
    realtime_interface(model, X_test, y_test, knn, train_flat, train_labels, stress_template, nonstress_template)