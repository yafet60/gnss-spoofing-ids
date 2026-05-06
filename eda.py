import matplotlib.pyplot as plt


def plot_raw_features(df_clean, df_spoof, txid, spoof_name):
    features = ["Pseudorange_m", "Doppler_Hz", "CN0_dBHz", "CarrierPhase_cycles"]

    fig, axes = plt.subplots(4, 2, figsize=(14, 12))
    fig.suptitle(f"Clean vs {spoof_name} — Satellite TXID {txid}", fontsize=14)

    for i, feature in enumerate(features):
        clean_data = df_clean[df_clean["TXID"] == txid].sort_values("RRT_time_s")
        spoof_data = df_spoof[df_spoof["TXID"] == txid].sort_values("RRT_time_s")

        axes[i, 0].plot(clean_data["RRT_time_s"], clean_data[feature], color="blue")
        axes[i, 0].set_title(f"Clean — {feature}")
        axes[i, 0].set_xlabel("Time (RRT seconds)")
        axes[i, 0].set_ylabel(feature)

        axes[i, 1].plot(spoof_data["RRT_time_s"], spoof_data[feature], color="red")
        axes[i, 1].set_title(f"{spoof_name} — {feature}")
        axes[i, 1].set_xlabel("Time (RRT seconds)")
        axes[i, 1].set_ylabel(feature)

    plt.tight_layout()
    plt.show()


def plot_derived_features(df_clean, df_spoof, txid, spoof_name):
    features = ["dDoppler", "dPR", "dCP", "CN0_roll_std_50"]

    fig, axes = plt.subplots(4, 2, figsize=(14, 12))
    fig.suptitle(f"Derived Features — Clean vs {spoof_name} — Satellite TXID {txid}", fontsize=14)

    for i, feature in enumerate(features):
        clean_data = df_clean[df_clean["TXID"] == txid].sort_values("RRT_time_s")
        spoof_data = df_spoof[df_spoof["TXID"] == txid].sort_values("RRT_time_s")

        axes[i, 0].plot(clean_data["RRT_time_s"], clean_data[feature], color="blue")
        axes[i, 0].set_title(f"Clean — {feature}")
        axes[i, 0].set_xlabel("Time (RRT seconds)")
        axes[i, 0].set_ylabel(feature)

        axes[i, 1].plot(spoof_data["RRT_time_s"], spoof_data[feature], color="red")
        axes[i, 1].set_title(f"{spoof_name} — {feature}")
        axes[i, 1].set_xlabel("Time (RRT seconds)")
        axes[i, 1].set_ylabel(feature)

    plt.tight_layout()
    plt.show()