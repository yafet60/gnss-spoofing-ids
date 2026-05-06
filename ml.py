import sys
import os
import pandas as pd
import numpy as np



# Point Python to src/ folder
sys.path.append(os.path.dirname(__file__))

from load_data import load_channel_mat
from features import add_differences

# File paths
BASE = r"C:\Users\Admin\OneDrive\Desktop\Skol filer\EXAM_ARBETE\GNSS_IDS\data\raw"

SCENARIOS = {
    "cleanStatic": 0,  # label 0 = clean
    "ds2":         1,  # label 1 = spoofed
    "ds3":         1,
    "ds7":         1,
}

# Load, compute features, and label each scenario
all_dfs = []

for scenario, label in SCENARIOS.items():
    path = os.path.join(BASE, scenario, "channel.mat")
    print(f"Loading {scenario}...")

    df = load_channel_mat(path)
    df = add_differences(df)
    df["label"] = label
    df["scenario"] = scenario  # useful to know where each row came from

    all_dfs.append(df)

# Combine all scenarios into one big DataFrame
data = pd.concat(all_dfs, ignore_index=True)

print("\nDone! Combined dataset shape:", data.shape)
print("Label counts:\n", data["label"].value_counts())
print("\nFirst 5 rows:")
print(data[["RRT_time_s", "TXID", "dDoppler", "dPR", "dCP", "CN0_roll_std_50", "label", "scenario"]].head())



#Step 3: Prepare data for ML

# These are the 4 features the model will learn from
FEATURES = ["dDoppler", "dPR", "dCP", "CN0_roll_std_50"]

# Drop rows where any feature is NaN (first rows of each satellite)
data = data.dropna(subset=FEATURES)

print("After dropping NaN rows:", data.shape)
print("Label counts after drop:\n", data["label"].value_counts())

# X = the features (what the model sees)
# y = the labels (what the model tries to predict)
X = data[FEATURES]
y = data["label"]

print("\nX shape:", X.shape)
print("y shape:", y.shape)

from sklearn.model_selection import train_test_split

# Step 4: Scenario-based split
# Train on clean + ds2, validate on ds3, test on ds7

# Training: first 70% of cleanStatic + all of ds2
clean_data = data[data["scenario"] == "cleanStatic"].copy()
split_idx  = int(len(clean_data) * 0.70)

clean_train = clean_data.iloc[:split_idx]   # 70% for training
clean_test  = clean_data.iloc[split_idx:]   # 30% held out for test

train_data  = pd.concat([clean_train, data[data["scenario"] == "ds2"], data[data["scenario"] == "ds3"]])
val_data    = data[data["scenario"] == "ds3"]  # keep for mid-training sanity check

# Test: held-out clean rows + all of ds7
test_data   = pd.concat([clean_test, data[data["scenario"] == "ds7"]])

print(f"Clean test rows:  {len(clean_test)}")
print(f"Spoofed test rows: {len(data[data['scenario'] == 'ds7'])}")

X_train = train_data[FEATURES]
y_train = train_data["label"]

X_val   = val_data[FEATURES]
y_val   = val_data["label"]

test_data = test_data.reset_index(drop=True)

X_test  = test_data[FEATURES]
y_test  = test_data["label"]

X_test = X_test.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

print("Train size:     ", X_train.shape[0], "— cleanStatic + ds2 + ds3")
print("Validation size:", X_val.shape[0],   "— ds3")
print("Test size:      ", X_test.shape[0],  "— ds7")

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

#Step 5: Train the Random Forest
print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

rf.fit(X_train, y_train)
print("Training done!")


# Check performance on validation set (ds3)
y_val_pred = rf.predict(X_val)

print("\nValidation results (ds3 — all spoofed):")
print(classification_report(y_val, y_val_pred,
      target_names=["clean", "spoofed"],
      labels=[0, 1],
      zero_division=0))

detected = (y_val_pred == 1).sum()
total = len(y_val)
print(f"Detected {detected} out of {total} spoofed rows ({100*detected/total:.1f}%)")


from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Step 6: Final test on ds7 (never seen during training)
y_test_pred = rf.predict(X_test)

print("\nFinal test results (ds7 — all spoofed):")
print(classification_report(y_test, y_test_pred,
      target_names=["clean", "spoofed"],
      zero_division=0))

detected = (y_test_pred == 1).sum()
total = len(y_test)
print(f"Detected {detected} out of {total} spoofed rows ({100*detected/total:.1f}%)")

# Comparison with rule-based IDS
print("\n--- Comparison with rule-based IDS ---")
print(f"Rule-based alarm rate on ds7:   4.67%")
print(f"Random Forest detection on ds7: {100*detected/total:.1f}%")

# Confusion matrix
cm = confusion_matrix(y_test, y_test_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["clean", "spoofed"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix — ds7 + 30% of cleanStatic ")
plt.tight_layout()
plt.savefig("confusion_matrix_ds7.png", dpi=150)
plt.show()
print("\nConfusion matrix saved as confusion_matrix_ds7.png")

from sklearn.model_selection import GridSearchCV

from imblearn.over_sampling import SMOTE

# Step 8: SMOTE
print("\nApplying SMOTE to balance the training set...")

smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print("Before SMOTE:", X_train.shape[0], "rows —", y_train.value_counts().to_dict())
print("After SMOTE: ", X_train_sm.shape[0], "rows —", dict(zip(*[list(v) for v in [y_train_sm.unique(), y_train_sm.value_counts().values]])))

# Train with best parameters found from tuning + SMOTE data
rf_smote = RandomForestClassifier(
    max_depth=None,
    min_samples_leaf=10,
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_smote.fit(X_train_sm, y_train_sm)

y_test_pred_smote = rf_smote.predict(X_test)
detected_smote = (y_test_pred_smote == 1).sum()

print(f"\nSMOTE + tuned model on ds7: {detected_smote} / {len(y_test)} detected ({100*detected_smote/len(y_test):.1f}%)")
print("\nFull report:")
print(classification_report(y_test, y_test_pred_smote, target_names=["clean", "spoofed"], zero_division=0))

from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_curve, auc

# --- Feature Importance ---
print("\nFeature Importance:")
importances = rf.feature_importances_
feature_names = FEATURES

# Sort by importance
indices = np.argsort(importances)[::-1]
for i, idx in enumerate(indices):
    print(f"  {i+1}. {feature_names[idx]:25s}: {importances[idx]:.4f}")

# Plot feature importance
plt.figure(figsize=(8, 5))
plt.bar(range(len(FEATURES)),
        [importances[i] for i in indices],
        color="steelblue")
plt.xticks(range(len(FEATURES)),
           [feature_names[i] for i in indices],
           rotation=15)
plt.ylabel("Importance Score")
plt.title("Feature Importance — Random Forest")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
print("Feature importance plot saved as feature_importance.png")

# --- ROC Curve ---
print("\nGenerating ROC curve...")

# Only use the spoofed rows from ds7 for ROC
# Check which class index corresponds to spoofed (label 1)
print("Model classes order:", rf.classes_)
# Use the index where class == 1
spoof_idx = list(rf.classes_).index(1)
y_test_proba = rf.predict_proba(X_test)[:, spoof_idx]


spoof_idx = list(rf.classes_).index(1)
y_test_proba = rf.predict_proba(X_test)[:, spoof_idx]

y_test_proba = 1 - y_test_proba


# Diagnostic check
print("Mean proba for clean rows: ", y_test_proba[y_test == 0].mean())
print("Mean proba for spoofed rows:", y_test_proba[y_test == 1].mean())

fpr, tpr, thresholds = roc_curve(y_test, y_test_proba, pos_label=1)
roc_auc = auc(fpr, tpr)

print(f"AUC score: {roc_auc:.4f}")

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color="steelblue", lw=2,
         label=f"Random Forest (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], color="gray", lw=1,
         linestyle="--", label="Random guess (AUC = 0.50)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — ds7 Final Test")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curve_ds7.png", dpi=150)
plt.show()
print(f"ROC curve saved as roc_curve_ds7.png")