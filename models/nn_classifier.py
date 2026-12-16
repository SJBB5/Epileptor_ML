# Neural network seizure prediction classifier
#
# Same task as classifier.py: predict whether a 10-second EEG window
# is in the 30 minutes before a seizure (preictal=1) or not (interictal=0).
#
# Uses a simple MLP in PyTorch with the same GroupKFold setup as classifier.py
# so results are directly comparable.
#
# Run from the repo root:  python models/nn_classifier.py

import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_fscore_support, confusion_matrix)

sys.path.append(".")

# --- feature column names (same as classifier.py) ---
THEORY_COLS   = ["var_val", "var_slope", "var_tau",
                 "ac_val",  "ac_slope",  "ac_tau",
                 "ratio_val", "ratio_slope", "ratio_tau"]
BASELINE_COLS = ["delta", "theta", "alpha", "beta", "line_length"]

# --- training hyperparameters ---
EPOCHS     = 50
BATCH_SIZE = 256
LR         = 1e-3

# --- load data ---
df = pd.read_csv("data/processed/features.csv")
print(f"Loaded {len(df)} rows, {df['segment_id'].nunique()} segments, "
      f"{df['patient'].nunique()} patient(s)")
print(f"Class balance: {(df['label']==1).sum()} preictal, "
      f"{(df['label']==0).sum()} interictal")

y       = df["label"].values.astype(np.float32)
groups  = df["segment_id"].values
patient = df["patient"].values

# pos_weight mirrors XGBoost's scale_pos_weight
n_neg = (y == 0).sum()
n_pos = (y == 1).sum()
torch.manual_seed(42)
np.random.seed(42)
pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
print(f"pos_weight = {pos_weight.item():.1f}")


class MLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),  # raw logit; sigmoid applied at eval time
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def train_and_eval(X_train, y_train, X_test, y_test):
    """Train one MLP fold and return a dict of metrics on the test set."""
    # scale features using train statistics only
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test  = scaler.transform(X_test).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader   = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model     = MLP(X_train.shape[1])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_test))
        proba  = torch.sigmoid(logits).numpy()

    if len(np.unique(y_test)) < 2:
        return None

    pred = (proba >= 0.5).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_test, pred, pos_label=1, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "auc":       roc_auc_score(y_test, proba),
        "pr_auc":    average_precision_score(y_test, proba),
        "precision": p, "recall": r, "f1": f,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def cross_val_metrics(X, y, groups, cv):
    all_metrics = {k: [] for k in ["auc", "pr_auc", "precision", "recall", "f1", "tp", "fp", "tn", "fn"]}
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups)):
        X_tr = X[train_idx].astype(np.float32)
        X_te = X[test_idx].astype(np.float32)
        y_tr = y[train_idx].astype(np.float32)
        y_te = y[test_idx].astype(np.float32)
        m = train_and_eval(X_tr, y_tr, X_te, y_te)
        if m is not None:
            for k, v in m.items():
                all_metrics[k].append(v)
            print(f"    fold {fold+1}: ROC-AUC={m['auc']:.3f}  PR-AUC={m['pr_auc']:.3f}  "
                  f"P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}")
    return all_metrics


feature_sets = {
    "theory only":   df[THEORY_COLS].values,
    "baseline only": df[BASELINE_COLS].values,
    "both":          df[THEORY_COLS + BASELINE_COLS].values,
}

n_splits = min(5, df["segment_id"].nunique())
gkf      = GroupKFold(n_splits=n_splits)

def print_metrics(name, m):
    print(f"  {name:20s}  ROC-AUC={np.mean(m['auc']):.3f}±{np.std(m['auc']):.3f}  "
          f"PR-AUC={np.mean(m['pr_auc']):.3f}±{np.std(m['pr_auc']):.3f}  "
          f"P={np.mean(m['precision']):.3f}  R={np.mean(m['recall']):.3f}  F1={np.mean(m['f1']):.3f}  "
          f"TP={int(np.mean(m['tp']))} FP={int(np.mean(m['fp']))} "
          f"TN={int(np.mean(m['tn']))} FN={int(np.mean(m['fn']))}")


print(f"\n--- MLP GroupKFold (k={n_splits}) ---")
results = {}
for name, X in feature_sets.items():
    print(f"\n  {name}")
    m = cross_val_metrics(X, y, groups, gkf)
    results[name] = m
    print(f"  -->", end=" ")
    print_metrics(name, m)

print("\n--- Summary (GroupKFold) ---")
for name, m in results.items():
    print_metrics(name, m)

# ============================================================
# Leave-one-patient-out
# ============================================================
lopo_results = {}
patients = df["patient"].unique()
if len(patients) > 1:
    logo = LeaveOneGroupOut()
    print(f"\n--- Leave-one-patient-out ({len(patients)} patients) ---")
    for name, X in feature_sets.items():
        print(f"\n  {name}")
        m = cross_val_metrics(X, y, patient, logo)
        lopo_results[name] = m
        print(f"  -->", end=" ")
        print_metrics(name, m)
    print("\n--- Summary (LOPO) ---")
    for name, m in lopo_results.items():
        print_metrics(name, m)
else:
    print("\nOnly one patient — skipping leave-one-patient-out.")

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
        cm = np.array([[sum(m["tn"]), sum(m["fp"])],
                       [sum(m["fn"]), sum(m["tp"])]])
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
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


plot_confusion_matrices(results, "MLP — GroupKFold confusion matrices",
                        "figures/nn_confusion_gkf.png")
if lopo_results:
    plot_confusion_matrices(lopo_results, "MLP — LOPO confusion matrices",
                            "figures/nn_confusion_lopo.png")

# ============================================================
# Save results for comparison notebook
# ============================================================
save = {"gkf": {}, "lopo": {}}
for name, m in results.items():
    save["gkf"][name] = {k: float(np.mean(v)) for k, v in m.items()}
    save["gkf"][name]["auc_std"] = float(np.std(m["auc"]))
for name, m in lopo_results.items():
    save["lopo"][name] = {k: float(np.mean(v)) for k, v in m.items()}
    save["lopo"][name]["auc_std"] = float(np.std(m["auc"]))

with open("data/processed/nn_results.json", "w") as f:
    json.dump(save, f, indent=2)
print("Saved data/processed/nn_results.json")
