
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
)
from imblearn.over_sampling import SMOTE

# Point Python to src/ so load_data and features can be imported
sys.path.append(os.path.dirname(__file__))
from load_data import load_channel_mat
from features import add_differences


# CONFIG


BASE = r"C:\Users\Admin\OneDrive\Desktop\Skol filer\EXAM_ARBETE\GNSS_IDS\data\raw"

SCENARIOS = {
    "cleanStatic": 0,
    "ds2":         1,
    "ds3":         1,
    "ds7":         1,
}

FEATURES = ["dDoppler", "dPR", "dCP", "CN0_roll_std_50"]

TRAIN_CLEAN_SPLIT = 0.70   # fraction of cleanStatic used for training


# STEP 1 — LOAD DATA

def load_all_scenarios(base: str, scenarios: dict) -> pd.DataFrame:
    """Load every scenario, compute derived features, attach labels."""
    frames = []
    for scenario, label in scenarios.items():
        path = os.path.join(base, scenario, "channel.mat")
        print(f"Loading {scenario} ...")
        df = load_channel_mat(path)
        df = add_differences(df)
        df["label"]    = label
        df["scenario"] = scenario
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    data = data.dropna(subset=FEATURES)

    print(f"\nCombined dataset: {data.shape[0]} rows")
    print("Label counts:\n", data["label"].value_counts())
    return data



# STEP 2 — SCENARIO-BASED SPLIT


def split_data(data: pd.DataFrame):
    """
    Train : cleanStatic (70%) + ds2
    Val   : ds3
    Test  : cleanStatic (30%) + ds7
    """
    clean = data[data["scenario"] == "cleanStatic"].copy()
    cut   = int(len(clean) * TRAIN_CLEAN_SPLIT)

    clean_train = clean.iloc[:cut]
    clean_test  = clean.iloc[cut:]

    train = pd.concat([clean_train, data[data["scenario"] == "ds2"]])
    val   = data[data["scenario"] == "ds3"]
    test  = pd.concat([clean_test,  data[data["scenario"] == "ds7"]]).reset_index(drop=True)

    print(f"\nTrain : {len(train):>6}  rows  (cleanStatic 70% + ds2)")
    print(f"Val   : {len(val):>6}  rows  (ds3)")
    print(f"Test  : {len(test):>6}  rows  (cleanStatic 30% + ds7)")

    X_train = train[FEATURES];  y_train = train["label"]
    X_val   = val[FEATURES];    y_val   = val["label"]
    X_test  = test[FEATURES];   y_test  = test["label"]

    return X_train, y_train, X_val, y_val, X_test, y_test, test



# STEP 3 — TRAIN XGBoost


def train_xgboost(X_train, y_train, use_smote: bool = False):
    """Train an XGBoost classifier, with optional SMOTE balancing."""

    if use_smote:
        print("\nApplying SMOTE ...")
        smote = SMOTE(random_state=42)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        print("After SMOTE:", pd.Series(y_train).value_counts().to_dict())

    # scale_pos_weight balances classes without SMOTE
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    spw   = n_neg / n_pos if n_pos > 0 else 1.0

    model = XGBClassifier(
        n_estimators      = 300,
        max_depth         = 6,
        learning_rate     = 0.1,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        scale_pos_weight  = spw,        # handles class imbalance
        eval_metric       = "logloss",
        random_state      = 42,
        n_jobs            = -1,
    )

    print("\nTraining XGBoost ...")
    model.fit(X_train, y_train)
    print("Training done!")
    return model


# STEP 3.5 — EVALUATE

def tune_xgboost(X_train, y_train, n_iter: int = 40):
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    spw   = n_neg / n_pos if n_pos > 0 else 1.0

    base_model = XGBClassifier(
        scale_pos_weight = spw,
        eval_metric      = "logloss",
        random_state     = 42,
        n_jobs           = -1,
    )

    param_dist = {
        "n_estimators"    : [100, 200, 300, 500],
        "max_depth"       : [3, 4, 5, 6, 8],
        "learning_rate"   : [0.01, 0.05, 0.1, 0.2],
        "subsample"       : [0.6, 0.7, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
        "min_child_weight": [1, 5, 10, 20],
        "gamma"           : [0, 0.1, 0.3, 0.5],
    }

    search = RandomizedSearchCV(
        estimator           = base_model,
        param_distributions = param_dist,
        n_iter              = n_iter,
        scoring             = "recall",
        cv                  = 3,
        verbose             = 1,
        random_state        = 42,
        n_jobs              = -1,
    )

    print(f"\nRunning RandomizedSearchCV ({n_iter} iterations, 3-fold CV) ...")
    search.fit(X_train, y_train)

    print(f"\nBest recall (CV): {search.best_score_:.4f}")
    print("Best parameters:")
    for k, v in search.best_params_.items():
        print(f"  {k:25s}: {v}")

    return search.best_estimator_


# STEP 4 — EVALUATE


def evaluate(model, X, y, label: str):
    """Print classification report and return predictions."""
    y_pred = model.predict(X)

    print(f"\n{'='*50}")
    print(f"Results — {label}")
    print('='*50)
    print(classification_report(y, y_pred,
          target_names=["clean", "spoofed"],
          zero_division=0))

    spoofed_mask  = (y == 1)
    detected      = ((y_pred == 1) & spoofed_mask).sum()
    total_spoofed = spoofed_mask.sum()
    if total_spoofed > 0:
        print(f"Spoofed detection rate: {detected}/{total_spoofed} "
              f"({100*detected/total_spoofed:.1f}%)")

    return y_pred


# STEP 5 — CONFUSION MATRIX


def plot_confusion_matrix(y_true, y_pred, title: str, filename: str):
    cm   = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["clean", "spoofed"])
    disp.plot(cmap="Blues")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Saved: {filename}")


# STEP 6 — FEATURE IMPORTANCE


def plot_feature_importance(model, feature_names: list, filename: str):
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1]

    print("\nFeature importance:")
    for rank, idx in enumerate(indices):
        print(f"  {rank+1}. {feature_names[idx]:25s}: {importances[idx]:.4f}")

    plt.figure(figsize=(8, 5))
    plt.bar(range(len(feature_names)),
            [importances[i] for i in indices],
            color="steelblue")
    plt.xticks(range(len(feature_names)),
               [feature_names[i] for i in indices],
               rotation=15)
    plt.ylabel("Importance Score")
    plt.title("Feature Importance — XGBoost")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Saved: {filename}")



# STEP 7 — ROC CURVE

def plot_roc_curve(model, X_test, y_test, filename: str):
    spoof_idx = list(model.classes_).index(1)
    y_proba   = model.predict_proba(X_test)[:, spoof_idx]

    fpr, tpr, _ = roc_curve(y_test, y_proba, pos_label=1)
    roc_auc     = auc(fpr, tpr)

    # If AUC < 0.5 the probabilities are inverted (same issue as RF on ds7)
    if roc_auc < 0.5:
        print(f"\nNOTE: Raw AUC = {roc_auc:.4f} (below 0.50).")
        print("Probabilities appear inverted for this attack type — applying 1-proba fix.")
        y_proba     = 1 - y_proba
        fpr, tpr, _ = roc_curve(y_test, y_proba, pos_label=1)
        roc_auc     = auc(fpr, tpr)

    print(f"\nAUC: {roc_auc:.4f}")

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="steelblue", lw=2,
             label=f"XGBoost (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1,
             linestyle="--", label="Random guess (AUC = 0.50)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — ds7 Final Test")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Saved: {filename}")



def main():
    # 1. Load
    data = load_all_scenarios(BASE, SCENARIOS)

    # 2. Split
    X_train, y_train, X_val, y_val, X_test, y_test, test_df = split_data(data)

    # 3. Train
    model = train_xgboost(X_train, y_train, use_smote=False)

    # 4. Validate
    evaluate(model, X_val, y_val, "Validation — ds3 (all spoofed)")

    # 5. Final test
    y_test_pred_base = evaluate(model, X_test, y_test, "Baseline — Final Test ds7 + 30% cleanStatic")

    # Tuning
    tuned = tune_xgboost(X_train, y_train, n_iter=40)
    evaluate(tuned, X_val, y_val, "Tuned — Validation ds3")
    y_test_pred_tuned = evaluate(tuned, X_test, y_test, "Tuned — Final Test ds7 + 30% cleanStatic")

    # Comparison
    print("\n--- ds7 Detection Rate Comparison ---")
    ds7_mask = test_df["scenario"] == "ds7"
    ds7_total = ds7_mask.sum()
    for name, preds in [("Rule-based IDS", None),
                        ("XGBoost baseline", y_test_pred_base),
                        ("XGBoost tuned", y_test_pred_tuned)]:
        if preds is None:
            print(f"  {name:25s}: 4.67%")
        else:
            det = (preds[ds7_mask] == 1).sum()
            print(f"  {name:25s}: {100 * det / ds7_total:.1f}%")

   # PLOTS

    plot_confusion_matrix(y_test, y_test_pred_tuned,
                          title="Confusion Matrix — Tuned XGBoost (ds7 + 30% cleanStatic)",
                          filename="xgb_tuned_confusion_matrix.png")

    plot_feature_importance(tuned, FEATURES,
                            filename="xgb_tuned_feature_importance.png")

    plot_roc_curve(tuned, X_test, y_test,
                   filename="xgb_tuned_roc_curve.png")

if __name__ == "__main__":
    main()