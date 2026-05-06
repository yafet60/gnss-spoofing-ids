def rule_based_alarm(df,
                     pr_jump_thresh=150.0,
                     doppler_jump_thresh=1.2,
                     cn0_std_thresh=1.0):
    """
    Returns df with an 'alarm' column (1 = suspicious, 0 = normal).
    Thresholds are tuned using cleanStatic observations:
    - dDoppler stayed within ±0.2 Hz in clean data
    - CN0_roll_std_50 stayed below 0.15 in clean data
    """
    df = df.copy()
    df["alarm"] = 0

    cond = (
        (df["dPR"].abs() > pr_jump_thresh) |
        (df["dDoppler"].abs() > doppler_jump_thresh) |
        (df["CN0_roll_std_50"] > cn0_std_thresh)
    )

    df.loc[cond, "alarm"] = 1
    return df


def evaluate(df, scenario_name):
    alarm_rate = df["alarm"].mean()
    total_alarms = df["alarm"].sum()
    print(f"{scenario_name} — Alarm rate: {alarm_rate:.2%} ({int(total_alarms)} alarms out of {len(df)} rows)")