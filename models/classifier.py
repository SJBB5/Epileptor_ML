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
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_fscore_support, confusion_matrix)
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


def cross_val_metrics(X, y, groups, cv):
    """Run cross-validation, return dict of metric lists (one entry per fold)."""
    metrics = {"auc": [], "pr_auc": [], "precision": [], "recall": [], "f1": [],
               "tp": [], "fp": [], "tn": [], "fn": []}
    for train_idx, test_idx in cv.split(X, y, groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        if len(np.unique(y_te)) < 2:
            continue
        m = make_model()
        m.fit(X_tr, y_tr)
        proba = m.predict_proba(X_te)[:, 1]
        pred  = (proba >= 0.5).astype(int)
        metrics["auc"].append(roc_auc_score(y_te, proba))
        metrics["pr_auc"].append(average_precision_score(y_te, proba))
        p, r, f, _ = precision_recall_fscore_support(y_te, pred, pos_label=1, average="binary", zero_division=0)
        metrics["precision"].append(p)
        metrics["recall"].append(r)
        metrics["f1"].append(f)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        metrics["tp"].append(tp); metrics["fp"].append(fp)
        metrics["tn"].append(tn); metrics["fn"].append(fn)
    return metrics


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

def print_metrics(name, m):
    print(f"  {name:20s}  ROC-AUC={np.mean(m['auc']):.3f}±{np.std(m['auc']):.3f}  "
          f"PR-AUC={np.mean(m['pr_auc']):.3f}±{np.std(m['pr_auc']):.3f}  "
          f"P={np.mean(m['precision']):.3f}  R={np.mean(m['recall']):.3f}  F1={np.mean(m['f1']):.3f}  "
          f"TP={int(np.mean(m['tp']))} FP={int(np.mean(m['fp']))} "
          f"TN={int(np.mean(m['tn']))} FN={int(np.mean(m['fn']))}")


print(f"\n--- GroupKFold (k={n_splits}) ---")
gkf_results = {}
for name, X in feature_sets.items():
    m = cross_val_metrics(X, y, groups, gkf)
    gkf_results[name] = m
    print_metrics(name, m)

# ============================================================
# Leave-one-patient-out (only if > 1 patient)
# ============================================================
lopo_results = {}
patients = df["patient"].unique()
if len(patients) > 1:
    logo = LeaveOneGroupOut()
    print(f"\n--- Leave-one-patient-out ({len(patients)} patients) ---")
    for name, X in feature_sets.items():
        m = cross_val_metrics(X, y, patient, logo)
        lopo_results[name] = m
        print_metrics(name, m)
else:
    print("\nOnly one patient — skipping leave-one-patient-out.")

# ============================================================
# Results table
# ============================================================
print("\n--- Summary (GroupKFold) ---")
for name in feature_sets:
    print_metrics(name, gkf_results[name])
if lopo_results:
    print("\n--- Summary (LOPO) ---")
    for name in feature_sets:
        print_metrics(name, lopo_results[name])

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
means  = [np.mean(gkf_results[n]["auc"]) for n in feature_sets]
stds   = [np.std(gkf_results[n]["auc"])  for n in feature_sets]
bars   = ax.bar(x_pos, means, yerr=stds, capsize=6, color=["steelblue", "salmon", "seagreen"])
ax.set_xticks(x_pos)
ax.set_xticklabels(list(feature_sets.keys()))
ax.set_ylabel("ROC AUC")
ax.set_ylim(0, 1)
ax.axhline(0.5, color="gray", linestyle="--", label="chance")
ax.set_title(f"XGBoost seizure prediction — GroupKFold (k={n_splits})\nchb01–chb10, {len(df)} rows")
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
ax.legend(handles=[Patch(color="steelblue", label="theory"),
                   Patch(color="salmon",    label="baseline")])

plt.tight_layout()
plt.savefig("figures/feature_importance.png", dpi=200, bbox_inches="tight")
print("Saved figures/feature_importance.png")

# ============================================================
# Confusion matrix plots
# ============================================================
def plot_confusion_matrices(results_dict, title, filename):
    names = list(results_dict.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4))
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        m = results_dict[name]
        # sum across folds so counts reflect the full dataset
        cm = np.array([[sum(m["tn"]), sum(m["fp"])],
                       [sum(m["fn"]), sum(m["tp"])]])
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(name)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Interictal", "Preictal"])
        ax.set_yticklabels(["Interictal", "Preictal"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    print(f"Saved {filename}")


plot_confusion_matrices(gkf_results, "XGBoost — GroupKFold confusion matrices",
                        "figures/xgb_confusion_gkf.png")
if lopo_results:
    plot_confusion_matrices(lopo_results, "XGBoost — LOPO confusion matrices",
                            "figures/xgb_confusion_lopo.png")

# ============================================================
# Save results for comparison notebook
# ============================================================
save = {"gkf": {}, "lopo": {}}
for name, m in gkf_results.items():
    save["gkf"][name] = {k: float(np.mean(v)) for k, v in m.items()}
    save["gkf"][name]["auc_std"] = float(np.std(m["auc"]))
for name, m in lopo_results.items():
    save["lopo"][name] = {k: float(np.mean(v)) for k, v in m.items()}
    save["lopo"][name]["auc_std"] = float(np.std(m["auc"]))

with open("data/processed/xgb_results.json", "w") as f:
    json.dump(save, f, indent=2)
print("Saved data/processed/xgb_results.json")
