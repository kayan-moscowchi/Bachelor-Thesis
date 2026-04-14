import numpy as np
import pandas as pd
import mat73
from tqdm import tqdm
from scipy.stats import norm
from scipy.signal import argrelextrema
import os
import matplotlib.pyplot as plt
import seaborn as sns

def load_mat_file(file_path):
    data_dict = mat73.loadmat(file_path)

    # make Dataframe
    data_df = pd.DataFrame({k: np.array(v).tolist() for k,v in data_dict['Subset'].items()})

    # fix columns
    data_df['Subject'] = data_df['Subject'].apply(lambda x: x[0])
    return data_df

# The list of the signals of a case must be pushed in the function.
def detrend_signal(signal_list):

    timestamps = np.arange(len(signal_list))
    slope, intercept = np.polyfit(timestamps, signal_list, 1)
    detrended_signal = signal_list - (slope * timestamps + intercept)
    detrended_signal += abs(detrended_signal.min())

    return detrended_signal


def length_filter (signal_list, peak_threshold=0.65, length_threshold=0.8, neighbor_dist=55):
    signal_peaks = argrelextrema(signal_list, np.greater, order=neighbor_dist)[0]
    peak_flag = False
    counter = 0

    for peak in signal_peaks:
        if signal_list[peak] >= peak_threshold:
            signal_list = signal_list[peak:]
            break
    else:
        return False

    if len(signal_list) <= length_threshold * 1250:
        return False
    
    return signal_list

def fast_autocorrelation(signal):
    signal = signal - np.mean(signal)
    corr = np.correlate(signal, signal, mode='full')
    corr = corr[corr.size // 2:]
    return corr / corr[0]

def autocorrelation_filter(signal_list, threshold=0.05, neighbor_dist=55):
    corr = fast_autocorrelation(signal_list)
    correlations_list = corr[:len(signal_list)//2]

    signal_peaks = argrelextrema(signal_list, np.greater, order=neighbor_dist)[0]
    corr_peaks = argrelextrema(correlations_list, np.greater, order=neighbor_dist)[0]

    if len(signal_peaks) > 1 and len(corr_peaks) > 1:
        mean_signal_peak_dist = np.mean(np.diff(signal_peaks))
        mean_corr_peak_dist = np.mean(np.diff(corr_peaks))
    else:
        return False

    return (mean_signal_peak_dist * (1 - threshold) < mean_corr_peak_dist < mean_signal_peak_dist * (1 + threshold))

# The raw dataset must be pushed in the function (with duplicates and not filtered)
def main_df_processing(input_dataframe, pickle_flag=True):
    min_length = 1250
    valid_signals = []

    for obv in range(len(input_dataframe)):
        ppg_array = np.array(input_dataframe["Signals"].iloc[obv][1])
        # ppg_array = detrend_signal(ppg_array)
        # ppg_array -= ppg_array.min()
        # ppg_array /= ppg_array.max()

        new_array = length_filter(ppg_array)
        if new_array is not False and autocorrelation_filter(new_array):
            valid_signals.append((obv, new_array))
            min_length = min(min_length, len(new_array))

    print(f"\nValid signals found: {len(valid_signals)}")
    print(f"Minimum length of valid PPG signals: {min_length}")

    filtered_rows = []
    for obv, signal in valid_signals:
        row = input_dataframe.iloc[obv].copy()
        row["PPG_Signal"] = signal[:min_length]
        row = row.drop(labels="Signals")
        filtered_rows.append(row)

    filtered_df = pd.DataFrame(filtered_rows).reset_index(drop=True)
    print(filtered_df)

    if pickle_flag:
        filtered_df.to_pickle("pickled_filtered_AAMI_Test_Subset.pkl")


def signal_peak_synchronizer(signal_list, neighbor_dist, normalize_ABP=True):

    ECG_signal = signal_list["ECG"].to_numpy()
    PPG_signal = signal_list["PPG"].to_numpy()
    ABP_signal = signal_list["ABP"].to_numpy()

    if normalize_ABP == True:
        ABP_signal -= ABP_signal.min()
        ABP_signal /= ABP_signal.max()

    local_max_ECG = argrelextrema(ECG_signal, np.greater, order=neighbor_dist)[0]
    local_max_PPG = argrelextrema(PPG_signal, np.greater, order=neighbor_dist)[0]
    local_max_ABP = argrelextrema(ABP_signal, np.greater, order=neighbor_dist)[0]

    farthest_first_peak = max([local_max_ECG[0], local_max_PPG[0], local_max_ABP[0]])

    ECG_signal = ECG_signal[local_max_ECG[0] : len(ECG_signal) - farthest_first_peak + local_max_ECG[0]]
    PPG_signal = PPG_signal[local_max_PPG[0] : len(PPG_signal) - farthest_first_peak + local_max_PPG[0]]
    ABP_signal = ABP_signal[local_max_ABP[0] : len(ABP_signal) - farthest_first_peak + local_max_ABP[0]]

    return [ECG_signal, PPG_signal, ABP_signal]

# The raw dataset must be pushed in the function (with duplicates and not filtered)
def plot_all_synced_signals(input_dataframe, timestamp_range, neighbor_dist, base_folder="PulseDB Outputs"):
    output_path = os.path.join(base_folder, "Synced Signlas Plots")
    os.makedirs(output_path, exist_ok=True)

    identical_df = input_dataframe.drop_duplicates(subset=['Subject']).filter(items=['Subject', 'Signals'])
    subjects = identical_df["Subject"].to_numpy()
    signals_array = identical_df["Signals"]

    for i , (subject, signal) in enumerate(zip(subjects, signals_array)):
        signal_df = pd.DataFrame(np.array(signal).T, columns=['ECG', 'PPG', 'ABP'])
        signals_list = signal_peak_synchronizer(signal_df, neighbor_dist)
        
        signals_list[0] = signals_list[0][:timestamp_range]
        signals_list[1] = signals_list[1][:timestamp_range]
        signals_list[2] = signals_list[2][:timestamp_range]
        
        plt.figure(figsize=(16, 6))
        plt.plot(signals_list[1], label="PPG Signal", color="red", linewidth=2)
        plt.plot(signals_list[2], label="ABP Signal", color="blue", linewidth=2)
        plt.xlabel("Time")
        plt.ylabel("Amplitude")
        plt.legend()
        plt.grid()
        plt.show()
        # plt.savefig(os.path.join(output_path,f"Case {subject} Synced Signals {timestamp_range} Timestamps"))
        plt.close()
        
        print(f"Plot saved for case {subject}")

def signals_correlogram_plot(input_dataframe, threshold=0.05, neighbor_dist=55, filter=True, base_folder="PulseDB Outputs"):
    
    input_dataframe = input_dataframe["Signals"]
    output_path = os.path.join(base_folder, "Figures")
    os.makedirs(output_path, exist_ok=True)

    correlation_matrices = []
    filtered_QTY = 0

    for i in tqdm(range(len(input_dataframe)), desc="Creating Signal Correlogram"):
        raw_signal = np.array(input_dataframe.iloc[i])
        signal_df = pd.DataFrame(raw_signal.T, columns=["ECG", "PPG", "ABP"])

        ECG_signal = detrend_signal(signal_df["ECG"].to_numpy())
        PPG_signal = detrend_signal(signal_df["PPG"].to_numpy())
        ABP_signal = detrend_signal(signal_df["ABP"].to_numpy())
        
        # Normalization by Min-Max Method
        ABP_signal -= ABP_signal.min()
        ABP_signal /= ABP_signal.max()

        if filter == True:
            if autocorrelation_filter(ECG_signal, threshold=threshold, neighbor_dist=neighbor_dist) == True:
                if autocorrelation_filter(PPG_signal, threshold=threshold, neighbor_dist=neighbor_dist) == True:
                    if autocorrelation_filter(ABP_signal, threshold=threshold, neighbor_dist=neighbor_dist) == True: 
                        
                        signal_df = pd.DataFrame({
                            "ECG": ECG_signal,
                            "PPG": PPG_signal,
                            "ABP": ABP_signal
                        })
                        ECG_signal, PPG_signal, ABP_signal = signal_peak_synchronizer(signal_df, neighbor_dist=neighbor_dist, normalize_ABP=False)

                        synced_signal_df = pd.DataFrame({
                            "PPG" : PPG_signal,
                            "ABP" : ABP_signal
                            })
                        
                        correlation_matrices.append(synced_signal_df.corr())
                    else:
                        filtered_QTY += 1
                else:
                    filtered_QTY += 1
            else:
                filtered_QTY += 1
        else:
            ECG_signal, PPG_signal, ABP_signal = signal_peak_synchronizer([ECG_signal, PPG_signal, ABP_signal], neighbor_dist=neighbor_dist)
            synced_signal_df = pd.DataFrame({
                "ECG" : ECG_signal,
                "PPG" : PPG_signal,
                "ABP" : ABP_signal
                })
            correlation_matrices.append(synced_signal_df.corr())

    average_correlation_matrix = sum(correlation_matrices) / len(correlation_matrices)

    print(filtered_QTY)
    
    plt.figure(figsize=(12,9))
    sns.heatmap(average_correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)

    plt.title("Signals Correlogram Plot")
    plt.show()
    # plt.savefig(os.path.join(output_path, f"Correlogram Dist={neighbor_dist} Filter={filter}.png"))
    plt.close()

def plot_figures(input_dataframe, base_folder="PulseDB Outputs"):

    output_path = os.path.join(base_folder, "Figures")
    os.makedirs(output_path, exist_ok=True)

    input_dataframe = input_dataframe.drop(columns=["Subject", "SBP", "DBP", "Signals"])
    hist_colors = ["salmon", "cyan", "tan", "teal"]
    color_counter = 0
    for column in input_dataframe.columns:
            
        if column == "Gender" :
            category_count = (input_dataframe[column].value_counts())
            plt.figure(figsize=(6, 6))
            plt.pie(category_count.values, labels=["Male", "Female"], 
                    colors=["lightblue", "lightcoral"], shadow=True, startangle=90, autopct='%1.1f%%',
                    explode=(0.1, 0))
            plot_path = os.path.join(output_path, f"{column}_pie_plot.png")
            plt.savefig(plot_path)
            plt.close()
        else:
            mean_value = input_dataframe[column].mean()
            plt.figure(figsize=(8,5))
            plt.hist(input_dataframe[column],bins=30, edgecolor='black', linewidth=0.8, color=hist_colors[color_counter])
            plt.xlabel(column)
            plt.ylabel("Frequency")
            plt.axvline(mean_value, color='black', linestyle='dashed', linewidth=1, label=f'Mean: {mean_value:.2f}')
            plt.title(f"Histogram of {column}s")
            plt.grid(axis='y', linestyle='--', alpha=0.5)
            plt.legend()
            plt.savefig(os.path.join(output_path, f"{column}_Histogram 30.png"))
            color_counter += 1
            plt.close()
            
def plot_bp_distribution(df, base_folder="PulseDB Outputs"):
    output_path = os.path.join(base_folder, "Figures")
    os.makedirs(output_path, exist_ok=True)

    sbp = df["SBP"]
    dbp = df["DBP"]

    plt.figure(figsize=(12, 3))

    plt.hist(
        sbp,
        bins=150,
        density=True,
        color="salmon",
        edgecolor="black",
        linewidth=0.5,
        alpha=0.8,
        label="SBP",
    )

    plt.hist(
        dbp,
        bins=150,
        density=True,
        color="dodgerblue",
        edgecolor="black",
        linewidth=0.5,
        alpha=0.8,
        label="DBP",
    )

    plt.xlabel("BP (mmHg)")
    plt.ylabel("Probability")
    plt.xlim(25, 260)
    plt.legend(loc="upper right")
    plt.grid(axis="y", linestyle="--", alpha=0.4)

    fn = os.path.join(output_path, "BP_probability_histogram.png")
    plt.tight_layout()
    plt.savefig(fn, dpi=300)
    plt.close()

def plot_all_signlas(input_dataframe, timestamp_range, base_folder="PulseDB Outputs"):
    output_path = os.path.join(base_folder, "Signals Plots")
    os.makedirs(output_path, exist_ok=True)

    # identical_df = input_dataframe.drop_duplicates(subset=['Subject']).filter(items=['Subject', 'Signals'])
    # subjects = identical_df["Subject"].to_numpy()
    signals_array = input_dataframe["Signals"].to_numpy()

    for i, signals in enumerate(signals_array):
        ECG, PPG, ABP = signals

        x = np.linspace(0, timestamp_range, timestamp_range)
        y1, y2, y3 = ECG[0:timestamp_range], PPG[0:timestamp_range], ABP[0:timestamp_range]

        plt.figure(figsize=(12, 6))
        plt.plot(x, y2, label="PPG Signal", color="red")

        plt.savefig(os.path.join(output_path, f"Case_{i}.png"))
        plt.close()

def calculate_value_proportions(df, column, thresholds):
    
    thresholds = sorted(set(thresholds))
    total = len(df)

    col_min = df[column].min()
    col_max = df[column].max()

    print(f"\nAnalysis for column: '{column}' (total: {total} rows)")
    print(f"Minimum value: {col_min:.2f} mmHg")
    print(f"Maximum value: {col_max:.2f} mmHg\n")
    
    # Intermediate ranges
    for i in range(len(thresholds) - 1):
        lower = thresholds[i]
        upper = thresholds[i + 1]
        label = f"{lower}–{upper}"
        val = ((df[column] >= lower) & (df[column] < upper)).sum() / total * 100
        print(f"{label}: {val:.2f}%\n")
    
    for threshold in thresholds:
        less_equal = (df[column] <= threshold).sum() / total * 100
        greater_equal = (df[column] >= threshold).sum() / total * 100

        print(f"≤ {threshold}: {less_equal:.2f}%")
        print(f"≥ {threshold}: {greater_equal:.2f}%\n")

def sample_from_pickle(pickle_path, n, seed=42):

    df = pd.read_pickle(pickle_path)
    sampled_df = df.sample(n=n, random_state=seed)
    sampled_df.to_pickle(f"{n}_{pickle_path}")
    
    print(f"Sampled {n} records from {pickle_path} and saved to {n}_{pickle_path}")
    
def keep_only_ppg_pickle(pickle_path, bp_type, lower_bound=None, higher_bound=None):
    input_dataframe = load_mat_file(file_path_test)
    file_name = os.path.basename(pickle_path)
    dataset_name = os.path.splitext(file_name)[0]

    if lower_bound is not None and higher_bound is not None:
        filtered_df = input_dataframe[(input_dataframe[bp_type] >= lower_bound) & (input_dataframe[bp_type] <= higher_bound)].copy()
        dataset_name = f"{dataset_name}_[{lower_bound}, {higher_bound}]"
    else :
        filtered_df = input_dataframe
    
    filtered_df["PPG"] = filtered_df["Signals"].apply(lambda sig: sig[1])
    filtered_df = filtered_df.drop(columns=["Signals"])
    filtered_df.to_pickle(f"{dataset_name}.pkl")

    print(f"Database {dataset_name} with lower bound of {lower_bound} and higher bound of {higher_bound} for {bp_type} is created! (PPG only)")  


file_path_test = r"VitalDB_Train_Subset_unfiltered.pkl"

# data_df = load_mat_file(file_path_test)
data_df = pd.read_pickle(file_path_test)

# calculate_value_proportions(data_df, "DBP", [40, 50, 60, 70, 80, 90, 100])

# keep_only_ppg_pickle(file_path_test, "DBP", 40, 90)
calculate_value_proportions(data_df, "SBP", [])

# sample_from_pickle(r"VitalDB_Train_Subset_[40, 90].pkl", 10000)

# keep_only_ppg_pickle(data_df, "notFiltered_training_DBP_[40,100]", "DBP", 40, 100)

# plot_bp_distribution(data_df)

