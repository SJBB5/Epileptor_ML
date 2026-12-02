# Validate the feature pipeline on the reduced 2-variable Epileptor with noise.
#
# Two scenarios:
#   drift-driven: z decreases slowly through the saddle-node at z_c, so the rest
#                 state eventually disappears and the system is forced to jump.
#   noise-driven: z fixed in the bistable range, noise kicks x over the barrier.
#
# Expected result: variance and autocorrelation rise before drift-driven onsets
# (critical slowing down) and stay flat before noise-driven ones.
#
# Sampling rate choice:
#   dt = 0.5 model-time-units → fs_sim = 2 samples per model-time-unit.
#   The fast-variable time constant 1/|λ| is a few hundred model units, so
#   this is sufficient to track the dynamics without being too slow. Windows of
#   500 model units (1000 samples) robustly estimate variance and autocorrelation.
#   NOTE: fs_sim = 2 is below the Nyquist needed for the 8-30 Hz power ratio
#   bands in compute_indicators (would require >60 Hz). We only plot variance
#   and autocorrelation here — both are well-defined at any sampling rate.
#
# Noise-driven sigma:
#   The energy barrier at z=3.5 is ΔU ≈ 0.26 (back-computed from escape times).
#   σ=0.22 gives mean escape time ≈ 40000 model units, which provides enough
#   pre-jump history. We search each run for the first jump at t > preictal_len.
#
# Run from the repo root:  python analysis/simulate_onsets.py

import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(".")
from features.indicators import compute_indicators, trend_features

np.random.seed(42)

# --- model ---
x_knee = -4/3
z_c    = 4.1 - x_knee**3 - 2*x_knee**2    # ≈ 2.915

def h(x):
    return 4.1 - x**3 - 2*x**2

def rest_state(z):
    roots = np.roots([1, 2, 0, z - 4.1])
    real_roots = roots[np.abs(roots.imag) < 1e-9].real
    return float(np.min(real_roots))

def middle_branch(z):
    roots = np.roots([1, 2, 0, z - 4.1])
    real_roots = sorted(roots[np.abs(roots.imag) < 1e-9].real)
    if len(real_roots) < 3:
        return np.nan
    return float(real_roots[1])

# --- simulation settings ---
dt     = 0.5
fs_sim = 1.0 / dt    # 2 samples per model-time-unit

window_sec   = 500   # all in model-time-units, treated as "seconds" by compute_indicators
step_sec     = 100
lag_sec      = 25
preictal_len = 15000  # model-time-units before onset to keep

# ============================================================
# DRIFT-DRIVEN: z decreases from 3.6 past z_c → rest state disappears
# ============================================================
z_start_drift = 3.6
z_end_drift   = z_c - 0.3
drift_total   = 80000
n_runs_drift  = 5
sigma_drift   = 0.02

drift_segs = []

for run in range(n_runs_drift):
    n_steps  = int(drift_total / dt)
    x        = rest_state(z_start_drift)
    xs       = []
    jump_idx = None

    for k in range(n_steps):
        z = z_start_drift + (z_end_drift - z_start_drift) * k / n_steps
        x = x + (h(x) - z)*dt + sigma_drift*np.sqrt(dt)*np.random.randn()
        xs.append(x)

        if jump_idx is None:
            if z > z_c:
                if x > middle_branch(z):
                    jump_idx = k
            else:
                if x > x_knee:
                    jump_idx = k
        if jump_idx is not None:
            break

    if jump_idx is None:
        print(f"drift run {run}: no jump detected")
        continue

    xs = np.array(xs)
    i0 = max(0, jump_idx - int(preictal_len / dt))
    drift_segs.append(xs[i0:jump_idx])

print(f"drift-driven: {len(drift_segs)}/{n_runs_drift} runs with detectable onset")

# ============================================================
# NOISE-DRIVEN: z fixed at 3.5, sigma=0.22 for escape time ~40000 units
# ============================================================
# We search each run for the first jump that has at least preictal_len units
# of history before it (i.e. the jump index > preictal_len/dt).
z_fixed      = 3.5
sigma_noise  = 0.22
n_runs_noise = 5
max_steps    = int(300000 / dt)   # long enough for several escape events
mid_fixed    = middle_branch(z_fixed)

noise_segs = []

for run in range(n_runs_noise):
    x  = rest_state(z_fixed)
    xs = []

    for k in range(max_steps):
        x = x + (h(x) - z_fixed)*dt + sigma_noise*np.sqrt(dt)*np.random.randn()
        xs.append(x)

        # first crossing of the unstable branch with enough history
        if x > mid_fixed and k >= int(preictal_len / dt):
            xs = np.array(xs)
            i0 = k - int(preictal_len / dt)
            noise_segs.append(xs[i0:k])
            break
    else:
        print(f"noise run {run}: no qualifying jump in {max_steps} steps")

print(f"noise-driven:  {len(noise_segs)}/{n_runs_noise} runs with detectable onset")

if not drift_segs or not noise_segs:
    print("One or more cases produced no valid runs. Exiting.")
    sys.exit(1)

# ============================================================
# Compute indicators
# ============================================================
def get_indicators(segments):
    results = []
    for seg in segments:
        t, v, a, _ = compute_indicators(seg, fs_sim,
                                         window_sec=window_sec,
                                         step_sec=step_sec,
                                         lag_sec=lag_sec)
        t_rel = t - len(seg) / fs_sim
        results.append((t_rel, v, a))
    return results

drift_ind = get_indicators(drift_segs)
noise_ind = get_indicators(noise_segs)

# ============================================================
# Plot
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey='row')
fig.suptitle("Critical slowing down: drift-driven vs noise-driven onsets\n"
             "(model-time-units; power ratio omitted — requires EEG-range sampling rate)")

colors_d = plt.cm.Blues(np.linspace(0.4, 0.9, len(drift_segs)))
colors_n = plt.cm.Oranges(np.linspace(0.4, 0.9, len(noise_segs)))

for col, (ind_list, colors, title) in enumerate([
        (drift_ind, colors_d, f"drift-driven  (z: {z_start_drift}→z_c, σ={sigma_drift})"),
        (noise_ind, colors_n, f"noise-driven  (z fixed={z_fixed}, σ={sigma_noise})")]):
    for i, (t_rel, v, a) in enumerate(ind_list):
        axes[0, col].plot(t_rel, v, color=colors[i], alpha=0.8)
        axes[1, col].plot(t_rel, a, color=colors[i], alpha=0.8)
    for row in range(2):
        axes[row, col].axvline(0, color='r', lw=1.5)
    axes[0, col].set_title(title)

axes[0, 0].set_ylabel("variance")
axes[1, 0].set_ylabel("autocorrelation")
axes[1, 0].set_xlabel("model-time-units before onset")
axes[1, 1].set_xlabel("model-time-units before onset")

plt.tight_layout()
plt.savefig("figures/sim_drift_vs_noise.png", dpi=200, bbox_inches='tight')
print("saved figures/sim_drift_vs_noise.png")
plt.show()
