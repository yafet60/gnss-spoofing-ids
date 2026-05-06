from scipy.io import loadmat
import pandas as pd

def load_channel_mat(channel_mat_path):
    d = loadmat(channel_mat_path)
    X = d["channel"].T  # IMPORTANT, transpose so columns match the documentation

    cols = [
        "RRT_week", "RRT_sec",
        "ORT_week", "ORT_whole_sec", "ORT_frac_sec",
        "Doppler_Hz", "CarrierPhase_cycles", "Pseudorange_m",
        "CN0_dBHz", "Valid",
        "ErrorBits", "ChannelStatus", "SignalType", "TXID"
    ]

    df = pd.DataFrame(X, columns=cols)
    df = df[df["Valid"] == 1].copy()
    df["RRT_time_s"] = df["RRT_week"] * 7 * 24 * 3600 + df["RRT_sec"]
    df["TXID"] = df["TXID"].astype(int)

    return df