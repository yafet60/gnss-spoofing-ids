from load_data import load_channel_mat
from features import add_differences
from eda import plot_raw_features, plot_derived_features
from ids import rule_based_alarm, evaluate

df_clean = add_differences(load_channel_mat("../data/raw/cleanStatic/channel.mat"))
df_ds2   = add_differences(load_channel_mat("../data/raw/ds2/channel.mat"))
df_ds3   = add_differences(load_channel_mat("../data/raw/ds3/channel.mat"))
df_ds7   = add_differences(load_channel_mat("../data/raw/ds7/channel.mat"))

# Apply IDS
df_clean_alarm = rule_based_alarm(df_clean)
df_ds2_alarm   = rule_based_alarm(df_ds2)
df_ds3_alarm   = rule_based_alarm(df_ds3)
df_ds7_alarm   = rule_based_alarm(df_ds7)

# Evaluate
evaluate(df_clean_alarm, "cleanStatic")
evaluate(df_ds2_alarm,   "ds2")
evaluate(df_ds3_alarm,   "ds3")
evaluate(df_ds7_alarm,   "ds7")

# EDA plots (clean vs ds2)
common_txids = sorted(set(df_clean["TXID"]).intersection(set(df_ds2["TXID"])))
txid = common_txids[0]
plot_raw_features(df_clean, df_ds2, txid, "ds2")
plot_derived_features(df_clean, df_ds2, txid, "ds2")