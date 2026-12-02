# Compute early-warning indicators for the hour before each usable seizure
# and plot how they change as the seizure gets closer.
#
# Run from the repo root:  python eeg/indicators_before_seizure.py

import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(".")
from eeg.chb_utils import read_summary, load_segment
from features.indicators import bandpass, compute_indicators

patient = "chb01"
fs = 256
minutes_before = 60
min_recording_before = 30      # minutes of continuous recording needed before onset
min_since_last = 60            # minutes since the previous seizure ended

files, seizures = read_summary(patient)
usable = [sz for sz in seizures
          if sz["continuous_before_min"] >= min_recording_before and sz["since_last_min"] >= min_since_last]
print(f"{patient}: {len(usable)} of {len(seizures)} seizures usable")

fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
labels = ["variance", "autocorrelation (lag 0.05 s)", "low / high power"]

for sz in usable:
    t_end = sz["onset"]
    t_start = max(0, t_end - minutes_before*60)
    data, names = load_segment(patient, files, t_start, t_end, fs)

    # compute the indicators for every channel, then take the median across channels
    all_var, all_ac, all_ratio = [], [], []
    for ch in range(data.shape[0]):
        x = data[ch] * 1e6                       # volts -> microvolts
        good = ~np.isnan(x)
        x[good] = bandpass(x[good], fs)          # note: filters across small gaps
        t, v, a, r = compute_indicators(x, fs)
        all_var.append(v); all_ac.append(a); all_ratio.append(r)

    minutes_to_onset = (t + t_start - t_end) / 60
    indicators = [np.median(all_var, axis=0), np.median(all_ac, axis=0), np.median(all_ratio, axis=0)]

    for ax, y in zip(axes, indicators):
        # smooth with a 1-minute moving average so the trend is easier to see
        k = 12
        smooth = np.convolve(y, np.ones(k)/k, mode='valid')
        ax.plot(minutes_to_onset[k-1:], smooth, label=sz["file"])

for ax, lab in zip(axes, labels):
    ax.set_ylabel(lab)
    ax.axvline(0, color='r')
axes[0].set_yscale('log')
axes[2].set_yscale('log')
axes[-1].set_xlabel("minutes before seizure onset (red line)")
axes[0].set_title(f"{patient}: early-warning indicators before each seizure (median over channels)")
axes[0].legend(fontsize=8)
plt.savefig(f"figures/{patient}_indicators_before_seizure.png", dpi=200, bbox_inches='tight')
plt.show()