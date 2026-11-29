import os
import numpy as np
import pandas as pd

processed_dir = "../Stress-Predict-Dataset-main/Stress-Predict-Dataset-main/Processed_data"
raw_dir = "../Stress-Predict-Dataset-main/Stress-Predict-Dataset-main/Raw_data"
output_path = "../Labeled_npz"
os.makedirs(output_path, exist_ok=True)

# Load HR+RSP label data
labels_file = "Improved_All_Combined_hr_rsp_binary.csv"
labels_df = pd.read_csv(os.path.join(processed_dir, labels_file))

# Participants excluding participant 1
participants = sorted(labels_df['Participant'].unique())
participants = [p for p in participants if p != 1]

# Sampling rates (Hz)
sampling_rates = {
    "ACC": 32,
    "BVP": 64,
    "EDA": 4,
    "TEMP": 4
}

# Function to resample labels to match number of samples
def resample_labels(label_values, target_length):
    """
    Repeat or interpolate labels to match target length.
    Uses nearest-neighbor replication.
    """
    original_length = len(label_values)
    idx = np.linspace(0, original_length-1, target_length)
    idx = np.round(idx).astype(int)
    return label_values[idx]

# Loop through participants
for p in participants:
    p_str = f"S{p:02d}"
    print(f"\nProcessing participant {p_str}...")

    # Labels for this participant
    p_labels_df = labels_df[labels_df['Participant'] == p]
    label_values = p_labels_df['Label'].values
    label_times = p_labels_df['Time(sec)'].values

    # Participant raw folder
    participant_raw_folder = os.path.join(raw_dir, p_str)

    # Load raw signals
    acc_data = pd.read_csv(os.path.join(participant_raw_folder, "ACC.csv")).values
    eda_data = pd.read_csv(os.path.join(participant_raw_folder, "EDA.csv")).values.squeeze()
    temp_data = pd.read_csv(os.path.join(participant_raw_folder, "TEMP.csv")).values.squeeze()
    bvp_data = pd.read_csv(os.path.join(participant_raw_folder, "BVP.csv")).values.squeeze()

    # ACC values (skip timestamp if present)
    if acc_data.shape[1] > 3:
        acc_values = acc_data[:, 1:4]
    else:
        acc_values = acc_data

    # Resample labels to match modalities
    acc_labels = resample_labels(label_values, acc_values.shape[0])
    bvp_labels = resample_labels(label_values, bvp_data.shape[0])
    eda_labels = resample_labels(label_values, eda_data.shape[0])
    temp_labels = resample_labels(label_values, temp_data.shape[0])

    # Save NPZ
    npz_file = os.path.join(output_path, f"{p_str}_labeled.npz")
    np.savez(npz_file,
             ACC=acc_values, ACC_labels=acc_labels,
             BVP=bvp_data, BVP_labels=bvp_labels,
             EDA=eda_data, EDA_labels=eda_labels,
             TEMP=temp_data, TEMP_labels=temp_labels)
    print(f"Saved labeled data for {p_str}.")

    # === Sanity checks ===
    print(f"\nSanity checks for {p_str}:")

    for modality, data_arr, labels_arr in zip(
        ['ACC','BVP','EDA','TEMP'],
        [acc_values, bvp_data, eda_data, temp_data],
        [acc_labels, bvp_labels, eda_labels, temp_labels]
    ):
        # Shape check
        if len(data_arr.shape) == 1:
            data_len = data_arr.shape[0]
        else:
            data_len = data_arr.shape[0]
        labels_len = labels_arr.shape[0]
        print(f"{modality} data length: {data_len}, labels length: {labels_len}")
        if data_len == labels_len:
            print(f"✅ {modality} shape match")
        else:
            print(f"❌ {modality} shape mismatch")

        # 0 and 1 check
        unique_labels = np.unique(labels_arr)
        if set(unique_labels) == {0,1}:
            print(f"✅ {modality} labels contain both 0 and 1")
        else:
            print(f"❌ {modality} labels missing 0 or 1: {unique_labels}")

    # Numerical check: first few label changes
    label_change_indices = np.where(np.diff(label_values) != 0)[0]
    print("First HR label changes at times (epoch sec):", label_times[label_change_indices[:5]])

print("\nAll participants processed and sanity-checked.")


def check_labels_for_csv_line(participant_num, full_csv_line, csv_file="../Stress-Predict-Dataset-main\Stress-Predict-Dataset-main\Processed_data/Improved_All_Combined_hr_rsp_binary.csv", npz_folder="../Labeled_npz"):

    # Load CSV
    df = pd.read_csv(csv_file)

    # Participant string
    p_str = f"S{participant_num:02d}"

    # Filter participant
    df_p = df[df['Participant'] == participant_num].reset_index()
    if len(df_p) == 0:
        print(f"No data for participant {p_str}")
        return

    # Convert full CSV line to 0-based
    full_csv_idx = full_csv_line - 1

    # Get participant's start line in full CSV
    participant_start_line = df[df['Participant'] == participant_num].index[0]

    # Local index in participant data
    participant_index = full_csv_idx - participant_start_line
    if participant_index < 0 or participant_index >= len(df_p):
        print(f"Line {full_csv_line} does not belong to participant {p_str}")
        return

    print(f"Checking participant {p_str}, CSV line {full_csv_line} (local index {participant_index})")

    # Load processed NPZ
    npz_file = f"{npz_folder}/{p_str}_labeled.npz"
    data = np.load(npz_file)

    acc_labels = data['ACC_labels']
    bvp_labels = data['BVP_labels']
    eda_labels = data['EDA_labels']
    temp_labels = data['TEMP_labels']

    # Sampling rates
    fs = {
        "ACC": 32,
        "BVP": 64,
        "EDA": 4,
        "TEMP": 4
    }

    # Map HR index to modality index
    def map_hr_index_to_modality(hr_index, fs, modality_length):
        idx = int(hr_index * fs)
        if idx >= modality_length:
            print(f"Index {idx} out of bounds for modality (length={modality_length})")
            return None
        return idx

    index_acc = map_hr_index_to_modality(participant_index, fs['ACC'], len(acc_labels))
    index_bvp = map_hr_index_to_modality(participant_index, fs['BVP'], len(bvp_labels))
    index_eda = map_hr_index_to_modality(participant_index, fs['EDA'], len(eda_labels))
    index_temp = map_hr_index_to_modality(participant_index, fs['TEMP'], len(temp_labels))

    # Print labels
    if index_acc is not None:
        print("ACC label:", acc_labels[index_acc])
    if index_bvp is not None:
        print("BVP label:", bvp_labels[index_bvp])
    if index_eda is not None:
        print("EDA label:", eda_labels[index_eda])
    if index_temp is not None:
        print("TEMP label:", temp_labels[index_temp])

    # Optional: small window around target index
    window = 5
    if index_acc is not None:
        start = max(0, index_acc - window)
        end = min(len(acc_labels), index_acc + window + 1)
        print("ACC labels around CSV line:", acc_labels[start:end])

# === Example usage ===
participant_num = 2
full_csv_line = 610  # line in full CSV to check
check_labels_for_csv_line(participant_num, full_csv_line)

