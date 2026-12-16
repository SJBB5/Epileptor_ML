# Build a feature table from CHB-MIT EEG for seizure prediction.
#
# For each patient, extract:
#   - Preictal segments: 30 min before each usable seizure onset  (label 1)
#   - Interictal segments: 30 min chunks at least 2 hours from any seizure (label 0)
#
# For each segment, compute theory-motivated and baseline features in sliding
# windows, take the median across EEG channels, then compute trend features.
# Keep one row per minute to avoid near-duplicate rows.
#
# Run from the repo root:  python models/build_dataset.py

import sys
import os
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.signal import detrend

sys.path.append(".")
from eeg.chb_utils import read_summary, load_segment
from features.indicators import bandpass, compute_indicators, trend_features

# --- parameters ---
PATIENTS           = ["chb01", "chb02", "chb03", "chb04", "chb05",
                      "chb06", "chb07", "chb08", "chb09", "chb10"]
FS                 = 256
WINDOW_SEC         = 10
STEP_SEC           = 5
LAG_SEC            = 0.05
LOOKBACK_SEC       = 300     # 5 min lookback for trend features
HISTORY_SEC        = 300     # 5 min extra data before each segment for trend history
PREICTAL_MIN       = 30      # preictal segment length (minutes)
INTERICTAL_BUFFER  = 2 * 3600   # 2 hours away from any seizure event
MIN_CONTINUOUS     = 30      # min continuous recording before onset (minutes)
MIN_SINCE_LAST     = 60      # min time since last seizure ended (minutes)
SUBSAMPLE_MIN      = 60      # keep one row per this many seconds


def compute_baseline(signal, fs):
    """Band power (delta, theta, alpha, beta) and line length in sliding windows."""
    win  = int(WINDOW_SEC * fs)
    step = int(STEP_SEC * fs)
    times, delta, theta, alpha, beta, ll = [], [], [], [], [], []
    for start in range(0, len(signal) - win + 1, step):
        x = signal[start:start + win]
        if np.any(np.isnan(x)):
            continue
        x = detrend(x)
        f, p = welch(x, fs=fs, nperseg=min(len(x), int(4 * fs)))
        delta.append(p[(f >= 0.5) & (f < 4)].mean())
        theta.append(p[(f >= 4)   & (f < 8)].mean())
        alpha.append(p[(f >= 8)   & (f < 13)].mean())
        beta.append( p[(f >= 13)  & (f < 30)].mean())
        ll.append(np.mean(np.abs(np.diff(x))))
        times.append((start + win / 2) / fs)
    return (np.array(times), np.array(delta), np.array(theta),
            np.array(alpha), np.array(beta), np.array(ll))


def process_segment(patient, files, t_start, t_end):
    """
    Load from (t_start - HISTORY_SEC) to t_end, compute all features per channel,
    take median across channels, compute trends, return one row per minute for
    the main segment [t_start, t_end].  Returns None if loading fails.
    """
    load_start = max(0, t_start - HISTORY_SEC)
    data, ch_names = load_segment(patient, files, load_start, t_end, FS)
    if data is None or data.shape[1] == 0:
        return None

    all_var, all_ac, all_ratio = [], [], []
    all_delta, all_theta, all_alpha, all_beta, all_ll = [], [], [], [], []
    times_ref = None

    for ch in range(data.shape[0]):
        x = data[ch] * 1e6     # V → µV
        good = ~np.isnan(x)
        if good.sum() < int(0.5 * FS):
            continue
        x[good] = bandpass(x[good], FS)

        t, v, a, r = compute_indicators(x, FS,
                                         window_sec=WINDOW_SEC,
                                         step_sec=STEP_SEC,
                                         lag_sec=LAG_SEC)
        t_bl, d, th, al, be, ll = compute_baseline(x, FS)

        if len(t) == 0:
            continue
        if times_ref is None:
            times_ref = t

        # trim to common length in case NaN skipping differs by one window
        n = min(len(t), len(t_bl), len(times_ref))
        all_var.append(v[:n]);   all_ac.append(a[:n]);   all_ratio.append(r[:n])
        all_delta.append(d[:n]); all_theta.append(th[:n])
        all_alpha.append(al[:n]); all_beta.append(be[:n]); all_ll.append(ll[:n])

    if times_ref is None or not all_var:
        return None

    n = min(len(times_ref), *[len(x) for x in all_var])
    times_ref = times_ref[:n]

    med_var   = np.median(all_var,   axis=0)[:n]
    med_ac    = np.median(all_ac,    axis=0)[:n]
    med_ratio = np.median(all_ratio, axis=0)[:n]
    med_delta = np.median(all_delta, axis=0)[:n]
    med_theta = np.median(all_theta, axis=0)[:n]
    med_alpha = np.median(all_alpha, axis=0)[:n]
    med_beta  = np.median(all_beta,  axis=0)[:n]
    med_ll    = np.median(all_ll,    axis=0)[:n]

    var_slope,   var_tau   = trend_features(times_ref, med_var,   LOOKBACK_SEC)
    ac_slope,    ac_tau    = trend_features(times_ref, med_ac,    LOOKBACK_SEC)
    ratio_slope, ratio_tau = trend_features(times_ref, med_ratio, LOOKBACK_SEC)

    # keep only windows in the main segment (time > history offset)
    main_start_t = (t_start - load_start)   # seconds into the loaded signal
    mask = times_ref >= main_start_t
    idx  = np.where(mask)[0][::int(SUBSAMPLE_MIN / STEP_SEC)]

    # drop rows where trend features are NaN (not enough history yet)
    valid = ~np.isnan(var_tau[idx])
    idx = idx[valid]

    if len(idx) == 0:
        return None

    return {
        "var_val":    med_var[idx],    "var_slope":   var_slope[idx],   "var_tau":   var_tau[idx],
        "ac_val":     med_ac[idx],     "ac_slope":    ac_slope[idx],    "ac_tau":    ac_tau[idx],
        "ratio_val":  med_ratio[idx],  "ratio_slope": ratio_slope[idx], "ratio_tau": ratio_tau[idx],
        "delta":      med_delta[idx],  "theta":       med_theta[idx],
        "alpha":      med_alpha[idx],  "beta":        med_beta[idx],
        "line_length": med_ll[idx],
    }


all_rows = []
seg_id   = 0

for patient in PATIENTS:
    print(f"\n--- {patient} ---")
    files, seizures = read_summary(patient)
    total_len = files[-1]["end"]

    usable = [sz for sz in seizures
              if sz["continuous_before_min"] >= MIN_CONTINUOUS
              and sz["since_last_min"] >= MIN_SINCE_LAST]
    print(f"  {len(usable)} usable seizures out of {len(seizures)}")

    # --- preictal ---
    n_pre_segs = 0
    n_pre_rows = 0
    for sz in usable:
        t_end   = sz["onset"]
        t_start = t_end - PREICTAL_MIN * 60
        if t_start < 0:
            continue
        print(f"  preictal: {sz['file']}  onset={t_end:.0f}s", flush=True)
        result = process_segment(patient, files, t_start, t_end)
        if result is None:
            print("    -> no valid windows")
            continue
        n_rows = len(result["var_val"])
        for i in range(n_rows):
            row = {"patient": patient, "segment_id": seg_id, "label": 1}
            for k, v in result.items():
                row[k] = v[i]
            all_rows.append(row)
        n_pre_segs += 1
        n_pre_rows += n_rows
        seg_id += 1

    print(f"  preictal: {n_pre_segs} segments, {n_pre_rows} rows")

    # --- interictal ---
    # Slide non-overlapping 30-min windows; keep those ≥ INTERICTAL_BUFFER from
    # every seizure onset and end.
    n_int_segs = 0
    n_int_rows = 0
    t = 0.0
    stride = PREICTAL_MIN * 60
    while t + stride <= total_len:
        ws = t
        we = t + stride
        t += stride

        too_close = False
        for sz in seizures:
            for event_t in [sz["onset"], sz["end"]]:
                if not (event_t > we + INTERICTAL_BUFFER
                        or event_t < ws - INTERICTAL_BUFFER):
                    too_close = True
                    break
            if too_close:
                break
        if too_close:
            continue

        result = process_segment(patient, files, ws, we)
        if result is None:
            continue
        n_rows = len(result["var_val"])
        for i in range(n_rows):
            row = {"patient": patient, "segment_id": seg_id, "label": 0}
            for k, v in result.items():
                row[k] = v[i]
            all_rows.append(row)
        n_int_segs += 1
        n_int_rows += n_rows
        seg_id += 1

    print(f"  interictal: {n_int_segs} segments, {n_int_rows} rows")

df = pd.DataFrame(all_rows)
pre_rows = (df["label"] == 1).sum()
int_rows = (df["label"] == 0).sum()
print(f"\nTotal: {pre_rows} preictal rows, {int_rows} interictal rows")
print(f"       {df['segment_id'].nunique()} segments, {len(df)} rows")
for pat in PATIENTS:
    sub = df[df["patient"] == pat]
    print(f"  {pat}: {len(sub)} rows, "
          f"{(sub['label']==1).sum()} preictal, {(sub['label']==0).sum()} interictal")

os.makedirs("data/processed", exist_ok=True)
df.to_csv("data/processed/features.csv", index=False)
print("Saved data/processed/features.csv")
