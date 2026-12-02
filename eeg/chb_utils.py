# Helper functions for reading CHB-MIT data
#
#   read_summary(patient)  -> list of files and list of seizures, on one timeline
#   load_segment(...)      -> EEG between two times, stitched across files

import re
import numpy as np
import mne

DATA_ROOT = "data/raw"


def to_seconds(clock):
    h, m, s = clock.split(":")
    return int(h)*3600 + int(m)*60 + int(s)


def read_summary(patient, max_gap_seconds=60):
    data_dir = f"{DATA_ROOT}/{patient}"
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
                files[-1]["seizures"].append([int(re.findall(r"(\d+) seconds", line)[0]), None])
            elif "End Time" in line and "Seizure" in line:
                files[-1]["seizures"][-1][1] = int(re.findall(r"(\d+) seconds", line)[0])

    # put all files on one timeline (seconds since the first file started)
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

    # list seizures with absolute times
    seizures = []
    for i, fi in enumerate(files):
        for onset, offset in fi["seizures"]:
            j = i
            while j > 0 and files[j]["start"] - files[j-1]["end"] <= max_gap_seconds:
                j -= 1
            seizures.append({
                "file": fi["name"],
                "onset": fi["start"] + onset,
                "end": fi["start"] + offset,
                "continuous_before_min": (fi["start"] + onset - files[j]["start"]) / 60,
            })

    prev_end = None
    for sz in seizures:
        sz["since_last_min"] = np.inf if prev_end is None else (sz["onset"] - prev_end) / 60
        prev_end = sz["end"]

    return files, seizures


def load_segment(patient, files, t_start, t_end, fs=256):
    """
    Load EEG from t_start to t_end (seconds on the patient timeline),
    stitching together pieces from every file that overlaps.
    Gaps between files are filled with NaN.
    Returns (data, channel_names) with data shaped (channels, samples).
    """
    n = int((t_end - t_start) * fs)
    data = None
    names = None
    for fi in files:
        if fi["end"] <= t_start or fi["start"] >= t_end:
            continue
        raw = mne.io.read_raw_edf(f"{DATA_ROOT}/{patient}/{fi['name']}", preload=False, verbose=False)
        keep = [ch for ch in raw.ch_names if not ch.startswith("-")]
        if names is None:
            names = keep
            data = np.full((len(names), n), np.nan)
        # some files repeat a channel name; only keep channels we started with
        picks = [raw.ch_names.index(ch) for ch in names if ch in raw.ch_names]
        if len(picks) != len(names):
            continue

        a = max(t_start, fi["start"])
        b = min(t_end, fi["end"])
        piece = raw.get_data(picks=picks, start=int((a - fi["start"]) * fs), stop=int((b - fi["start"]) * fs))
        i0 = int((a - t_start) * fs)
        data[:, i0:i0 + piece.shape[1]] = piece[:, :n - i0]
    return data, names