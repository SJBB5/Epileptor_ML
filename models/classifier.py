# Seizure prediction classifier
#
# Loads the feature table built by build_dataset.py and trains XGBoost three ways:
#   1. theory features only  (CSD indicators + trends)
#   2. baseline features only (band power + line length)
#   3. both combined
#
# Cross-validation uses GroupKFold so rows from the same segment never appear
# in both train and test.  If more than one patient is in the table, we also
# run leave-one-patient-out cross-validation.
#
# Run from the repo root:  python models/classifier.py

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

sys.path.append(".")

# --- feature column names ---
THEORY_COLS   = ["var_val", "var_slope", "var_tau",
                 "ac_val",  "ac_slope",  "ac_tau",
                 "ratio_val", "ratio_slope", "ratio_tau"]
BASELINE_COLS = ["delta", "theta", "alpha", "beta", "line_length"]

# --- load data ---
df = pd.read_csv("data/processed/features.csv")
print(f"Loaded {len(df)} rows, {df['segment_id'].nunique()} segments, "
      f"{df['patient'].nunique()} patient(s)")
print(f"Class balance: {(df['label']==1).sum()} preictal, "
      f"{(df['label']==0).sum()} interictal")

y       = df["label"].values
groups  = df["segment_id"].values
patient = df["patient"].values

# XGBoost scale_pos_weight balances the class imbalance
n_neg = (y == 0).sum()
n_pos = (y == 1).sum()
spw   = n_neg / n_pos
print(f"scale_pos_weight = {spw:.1f}")


def make_model():
    return XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )


def cross_val_auc(X, y, groups, cv):
    """Run cross-validation, return list of AUC scores (one per fold)."""
    aucs = []
    for train_idx, test_idx in cv.split(X, y, groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        m = make_model()
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_te)[:, 1]
        if len(np.unique(y_te)) < 2:
            continue   # fold has only one class, skip
        aucs.append(roc_auc_score(y_te, proba))
    return aucs


feature_sets = {
    "theory only":   df[THEORY_COLS].values,
    "baseline only": df[BASELINE_COLS].values,
    "both":          df[THEORY_COLS + BASELINE_COLS].values,
}

# ============================================================
# GroupKFold (segments never split across folds)
# ============================================================
n_splits = min(5, df["segment_id"].nunique())
gkf = GroupKFold(n_splits=n_splits)

print(f"\n--- GroupKFold (k={n_splits}) ---")
gkf_results = {}
for name, X in feature_sets.items():
    aucs = cross_val_auc(X, y, groups, gkf)
    gkf_results[name] = aucs
    print(f"  {name:20s}  AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")

# ============================================================
# Leave-one-patient-out (only if > 1 patient)
# ============================================================
lopo_results = {}
patients = df["patient"].unique()
if len(patients) > 1:
    logo = LeaveOneGroupOut()
    print(f"\n--- Leave-one-patient-out ({len(patients)} patients) ---")
    for name, X in feature_sets.items():
        aucs = cross_val_auc(X, y, patient, logo)
        lopo_results[name] = aucs
        print(f"  {name:20s}  AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
else:
    print("\nOnly one patient — skipping leave-one-patient-out.")

# ============================================================
# Results table
# ============================================================
print("\n--- Summary ---")
header = f"{'feature set':22s}  {'GroupKFold AUC':18s}"
if lopo_results:
    header += f"  {'LOPO AUC':18s}"
print(header)
for name in feature_sets:
    gkf_a = gkf_results[name]
    row = f"{name:22s}  {np.mean(gkf_a):.3f} ± {np.std(gkf_a):.3f}       "
    if lopo_results:
        la = lopo_results[name]
        row += f"  {np.mean(la):.3f} ± {np.std(la):.3f}"
    print(row)

# ============================================================
# Feature importances for the "both" model (trained on all data)
# ============================================================
X_both = df[THEORY_COLS + BASELINE_COLS].values
m_both = make_model()
m_both.fit(X_both, y)
importances = m_both.feature_importances_
feat_names  = THEORY_COLS + BASELINE_COLS
order       = np.argsort(importances)[::-1]
print("\n--- Top feature importances (both model, trained on all data) ---")
for i in order[:10]:
    print(f"  {feat_names[i]:20s}  {importances[i]:.4f}")

# ============================================================
# Bar plot
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
x_pos  = np.arange(len(feature_sets))
means  = [np.mean(gkf_results[n]) for n in feature_sets]
stds   = [np.std(gkf_results[n])  for n in feature_sets]
bars   = ax.bar(x_pos, means, yerr=stds, capsize=6, color=["steelblue", "salmon", "seagreen"])
ax.set_xticks(x_pos)
ax.set_xticklabels(list(feature_sets.keys()))
ax.set_ylabel("ROC AUC")
ax.set_ylim(0, 1)
ax.axhline(0.5, color="gray", linestyle="--", label="chance")
ax.set_title(f"XGBoost seizure prediction — GroupKFold (k={n_splits})\nchb01, {len(df)} rows")
ax.legend()

# add value labels on bars
for bar, m, s in zip(bars, means, stds):
    ax.text(bar.get_x() + bar.get_width()/2, m + s + 0.01,
            f"{m:.3f}", ha="center", va="bottom", fontsize=10)

plt.tight_layout()
plt.savefig("figures/classifier_auc.png", dpi=200, bbox_inches="tight")
print("\nSaved figures/classifier_auc.png")

# ============================================================
# Feature importance plot (both model)
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))
sorted_imp   = importances[order]
sorted_names = [feat_names[i] for i in order]

# colour bars by feature type
colors = ["steelblue" if n in THEORY_COLS else "salmon" for n in sorted_names]
ax.barh(range(len(sorted_names)), sorted_imp, color=colors)
ax.set_yticks(range(len(sorted_names)))
ax.set_yticklabels(sorted_names)
ax.invert_yaxis()
ax.set_xlabel("Feature importance (XGBoost gain)")
ax.set_title("Feature importances — combined model (all 10 patients)")

# legend
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="steelblue", label="theory"),
                   Patch(color="salmon",    label="baseline")])

plt.tight_layout()
plt.savefig("figures/feature_importance.png", dpi=200, bbox_inches="tight")
print("Saved figures/feature_importance.png")
