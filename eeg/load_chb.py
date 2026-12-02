# Load and inspect one CHB-MIT patient
#
# What this does:
#   1. Reads the patient's summary file (file start/end times and seizure times)
#   2. Prints every seizure, how much continuous recording comes before it,
#      and how long since the previous seizure
#   3. Plots a few EEG channels around the first seizure
#
# Run from the repo root:  python eeg/load_chb.py
# Expects data in data/raw/chb01/

import re
import matplotlib.pyplot as plt
import mne

patient = "chb01"
data_dir = f"data/raw/{patient}"

# a seizure is "usable" if it has at least this much continuous recording before it
min_preictal_minutes = 30
# gaps between files shorter than this are treated as continuous recording
max_gap_seconds = 60


def to_seconds(clock):
    # "13:43:04" -> seconds. Hours can go past 24 in these files.
    h, m, s = clock.split(":")
    return int(h)*3600 + int(m)*60 + int(s)


# ---------- 1. Read the summary file ----------
files = []
with open(f"{data_dir}/{patient}-summary.txt") as f:
    for line in f:
        line = line.strip()
        if line.startswith("File Name:"):
            files.append({"name": line.split(":")[1].strip(), "seizures": []})
        elif line.startswith("File Start Time:"):
            files[-1]["start"] = to_seconds(line.split(": ")[1])
        elif line.startswith("File End Time:"):
            files[-1]["end"] = to_seconds(line.split(": ")[1])
        elif "Start Time" in line and "Seizure" in line:
            sec = int(re.findall(r"(\d+) seconds", line)[0])
            files[-1]["seizures"].append([sec, None])
        elif "End Time" in line and "Seizure" in line:
            sec = int(re.findall(r"(\d+) seconds", line)[0])
            files[-1]["seizures"][-1][1] = sec

# Put every file on one timeline (seconds since the first file started).
# If a clock time goes backwards, the recording passed midnight, so add a day.
day = 0
prev_start = None
for fi in files:
    if prev_start is not None and fi["start"] + day < prev_start:
        day += 24*3600
    fi["start"] += day
    if fi["end"] + day < fi["start"]:
        fi["end"] += 24*3600
    fi["end"] += day
    prev_start = fi["start"]

t0 = files[0]["start"]
for fi in files:
    fi["start"] -= t0
    fi["end"] -= t0

print(f"{patient}: {len(files)} files, about {files[-1]['end']/3600:.1f} hours total\n")


# ---------- 2. List the seizures ----------
seizures = []
for i, fi in enumerate(files):
    for onset, offset in fi["seizures"]:
        # walk backwards to find where this stretch of continuous recording began
        j = i
        while j > 0 and files[j]["start"] - files[j-1]["end"] <= max_gap_seconds:
            j -= 1
        onset_abs = fi["start"] + onset
        seizures.append({
            "file": fi["name"],
            "onset_in_file": onset,
            "offset_in_file": offset,
            "onset_abs": onset_abs,
            "end_abs": fi["start"] + offset,
            "continuous_before_min": (onset_abs - files[j]["start"]) / 60,
        })

print(f"{'#':>2}  {'file':<14} {'onset (s)':>9} {'length (s)':>10} {'recording before (min)':>23} {'since last seizure (min)':>25}  usable?")
prev_end = None
for k, sz in enumerate(seizures):
    since_last = (sz["onset_abs"] - prev_end) / 60 if prev_end is not None else float("inf")
    usable = sz["continuous_before_min"] >= min_preictal_minutes and since_last >= min_preictal_minutes
    since_str = "first" if prev_end is None else f"{since_last:.0f}"
    print(f"{k+1:>2}  {sz['file']:<14} {sz['onset_in_file']:>9} {sz['offset_in_file'] - sz['onset_in_file']:>10} "
          f"{sz['continuous_before_min']:>23.0f} {since_str:>25}  {'yes' if usable else 'no'}")
    prev_end = sz["end_abs"]


# ---------- 3. Plot the EEG around the first seizure ----------
sz = seizures[0]
raw = mne.io.read_raw_edf(f"{data_dir}/{sz['file']}", preload=True, verbose=False)

# drop the "dummy" channels named "-"
raw.drop_channels([ch for ch in raw.ch_names if ch.startswith("-")])
print(f"\nLoaded {sz['file']}: {len(raw.ch_names)} channels, {raw.info['sfreq']:.0f} Hz, "
      f"{raw.n_times / raw.info['sfreq'] / 60:.0f} minutes")

fs = raw.info["sfreq"]
start = max(0, sz["onset_in_file"] - 60)
stop = sz["offset_in_file"] + 30
data, times = raw.get_data(start=int(start*fs), stop=int(stop*fs), return_times=True)

channels = raw.ch_names[:6]
fig, axes = plt.subplots(len(channels), 1, figsize=(10, 8), sharex=True)
for i, ch in enumerate(channels):
    axes[i].plot(times, data[i]*1e6, 'k', lw=0.5)    # volts -> microvolts
    axes[i].axvline(sz["onset_in_file"], color='r')
    axes[i].axvline(sz["offset_in_file"], color='r', ls='--')
    axes[i].set_ylabel(ch, rotation=0, ha='right', fontsize=8)
axes[-1].set_xlabel("time in file (s)")
axes[0].set_title(f"{patient}, {sz['file']}: seizure onset (solid red) and end (dashed red)")
plt.savefig(f"figures/{patient}_first_seizure.png", dpi=200, bbox_inches='tight')
plt.show()