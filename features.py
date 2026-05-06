def add_differences(df):
    df = df.sort_values(["TXID", "RRT_time_s"]).copy()

    df["dDoppler"] = df.groupby("TXID")["Doppler_Hz"].diff()
    df["dPR"]      = df.groupby("TXID")["Pseudorange_m"].diff()
    df["dCP"]      = df.groupby("TXID")["CarrierPhase_cycles"].diff()

    df["CN0_roll_std_50"] = (
        df.groupby("TXID")["CN0_dBHz"]
        .rolling(window=50, min_periods=10)
        .std()
        .reset_index(level=0, drop=True)
    )

    return df

# attempt failed
def add_cross_satellite_features(df):
    """
    Adds cross-satellite features per timestamp.
    Uses exact RRT_time_s matching within each scenario.
    """
    df = df.copy()

    # Count of satellites visible at each timestamp
    sat_count = (
        df.groupby("RRT_time_s")["TXID"]
        .count()
        .rename("n_sats_tracked")
    )

    # Mean CN0 across all satellites at each timestamp
    cn0_mean = (
        df.groupby("RRT_time_s")["CN0_dBHz"]
        .mean()
        .rename("cn0_mean_across_sats")
    )

    # Std of CN0 across all satellites at each timestamp
    cn0_std = (
        df.groupby("RRT_time_s")["CN0_dBHz"]
        .std()
        .rename("cn0_std_across_sats")
    )

    df = df.join(sat_count, on="RRT_time_s")
    df = df.join(cn0_mean, on="RRT_time_s")
    df = df.join(cn0_std, on="RRT_time_s")

    return df