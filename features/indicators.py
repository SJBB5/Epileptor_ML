# Early-warning indicators computed in sliding windows
#
# These come from the Mathematical Analysis: as the rest state loses
# stability, variance, autocorrelation, and low-frequency power should rise.
#
# The same functions are used for simulated data and for real EEG.

import numpy as np
from scipy.signal import butter, filtfilt, welch, detrend
from scipy.stats import kendalltau


def bandpass(signal, fs, low=0.5, high=30):
    # remove very slow drift and high-frequency noise (including 60 Hz line noise)
    b, a = butter(4, [low, high], btype='band', fs=fs)
    return filtfilt(b, a, signal)


def compute_indicators(signal, fs, window_sec=10, step_sec=5, lag_sec=0.05):
    """
    Slide a window along one channel and compute, in each window:
      variance, autocorrelation at a lag of lag_sec, and the ratio of
      low-frequency (0.5-4 Hz) to high-frequency (8-30 Hz) power.
    Returns the window center times (s) and the three indicators.
    Windows that contain NaN (gaps in the recording) are skipped.
    """
    win = int(window_sec * fs)
    step = int(step_sec * fs)
    lag = int(lag_sec * fs)

    times, var, ac, ratio = [], [], [], []
    for start in range(0, len(signal) - win + 1, step):
        x = signal[start:start + win]
        if np.any(np.isnan(x)):
            continue

        # remove any linear drift inside the window
        x = detrend(x)

        # 1. variance
        v = np.var(x)

        # 2. autocorrelation at the chosen lag
        a = np.corrcoef(x[:-lag], x[lag:])[0, 1]

        # 3. low / high frequency power (spectral reddening)
        f, p = welch(x, fs=fs, nperseg=min(len(x), int(4 * fs)))
        low_power = p[(f >= 0.5) & (f < 4)].sum()
        high_power = p[(f >= 8) & (f < 30)].sum()
        r = low_power / high_power

        times.append((start + win / 2) / fs)
        var.append(v)
        ac.append(a)
        ratio.append(r)

    return np.array(times), np.array(var), np.array(ac), np.array(ratio)


def trend_features(times, values, lookback_sec=300):
    """
    For each time point, look back over the last lookback_sec seconds and measure
    whether the indicator has been rising:
      slope = slope of a straight-line fit
      tau   = Kendall's tau between time and the indicator (+1 = always rising)
    Returns NaN until there is enough history.
    """
    slopes = np.full(len(times), np.nan)
    taus = np.full(len(times), np.nan)
    for i in range(len(times)):
        mask = (times > times[i] - lookback_sec) & (times <= times[i])
        if mask.sum() < 10:
            continue
        t, y = times[mask], values[mask]
        slopes[i] = np.polyfit(t, y, 1)[0]
        taus[i] = kendalltau(t, y)[0]
    return slopes, taus