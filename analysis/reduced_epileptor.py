# Reduced Epileptor model analysis
#
# Model:
#   dx/dt = 4.1 - x^3 - 2x^2 - z
#   dz/dt = (4*(x - x0) - z) / tau0
#
# This script makes 3 plots:
#   1. bifurcation diagram (x vs z with z held fixed)
#   2. phase plane for a healthy and an epileptic value of x0
#   3. eigenvalue of the rest state as z changes

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

tau0 = 2857


# right-hand side of the x equation when z is treated as a constant
def h(x):
    return 4.1 - x**3 - 2*x**2


# derivative of dx/dt with respect to x (the eigenvalue of the fast system)
def eigenvalue(x):
    return -3*x**2 - 4*x


# both equations together, for solve_ivp
def model(t, state, x0):
    x = state[0]
    z = state[1]
    dxdt = h(x) - z
    dzdt = (4*(x - x0) - z) / tau0
    return [dxdt, dzdt]


# the eigenvalue is zero at x = -4/3 and x = 0 (the two "knees")
x_knee = -4/3
z_c = h(x_knee)
print("saddle-node at x =", x_knee, ", z_c =", z_c)

# critical x0: the value where the fixed point sits exactly at the knee
x0_c = (x_knee**3 + 2*x_knee**2 + 4*x_knee - 4.1) / 4
print("critical x0 =", x0_c)


# ---------- Plot 1: bifurcation diagram ----------
x_rest = np.linspace(-2.6, -4/3, 200)    # stable (rest)
x_middle = np.linspace(-4/3, 0, 200)     # unstable
x_seizure = np.linspace(0, 1.2, 200)     # stable (seizure)

plt.figure()
plt.plot(x_rest, h(x_rest), 'k', label='stable')
plt.plot(x_seizure, h(x_seizure), 'k')
plt.plot(x_middle, h(x_middle), 'k--', label='unstable')
plt.plot(x_knee, z_c, 'ro', label='saddle-node (onset)')
plt.plot(0, 4.1, 'bo', label='upper knee (offset)')
plt.xlabel('equilibrium x')
plt.ylabel('z (held fixed)')
plt.title('Bifurcation diagram of the fast system')
plt.legend()
plt.savefig('figures/fig1_bifurcation_diagram.png', dpi=300, bbox_inches='tight')


# ---------- Plot 2: phase plane ----------
x = np.linspace(-2.6, 1.2, 500)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for i, x0 in enumerate([-2.5, -1.6]):
    ax = axes[i]
    ax.plot(x, h(x), 'k', label='x-nullcline')
    ax.plot(x, 4*(x - x0), 'k:', label='z-nullcline')

    sol = solve_ivp(model, [0, 15000], [-1.8, 3.6], args=(x0,), method='LSODA', max_step=1)
    ax.plot(sol.y[0], sol.y[1], 'r', label='trajectory')

    ax.set_xlim(-2.6, 1.2)
    ax.set_ylim(1, 6)
    ax.set_xlabel('x')
    ax.set_ylabel('z')
    ax.legend()

axes[0].set_title('Healthy (x0 = -2.5)')
axes[1].set_title('Epileptic (x0 = -1.6)')
plt.savefig('figures/fig2_phase_plane.png', dpi=300, bbox_inches='tight')


# ---------- Plot 3: eigenvalue vs z ----------
x_rest = np.linspace(-2.2, -4/3, 200)
z_values = h(x_rest)

plt.figure()
plt.plot(z_values, eigenvalue(x_rest), label='exact')
plt.axhline(0, color='gray')
plt.axvline(z_c, color='gray')
plt.xlabel('z (held fixed)')
plt.ylabel('eigenvalue of rest state')
plt.title('Eigenvalue goes to zero at the saddle-node')
plt.legend()
plt.savefig('figures/fig3_eigenvalue.png', dpi=300, bbox_inches='tight')
