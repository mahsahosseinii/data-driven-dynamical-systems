# src/weak_sindy_lv.py
"""
Stage 9: Weak / Smoothed SINDy for Lotka–Volterra system

This implementation avoids direct numerical differentiation
and improves robustness to noise using smoothed derivatives.
"""

import numpy as np
import pysindy as ps
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from lotka_volterra import lotka_volterra


# ===============================
# Configuration
# ===============================
dt = 0.01
t = np.arange(0, 15, dt)
noise_sigma = 0.05
np.random.seed(42)


# ===============================
# True system simulation
# ===============================
def simulate_true_system(x0):
    sol = solve_ivp(
        lotka_volterra,
        (t[0], t[-1]),
        x0,
        t_eval=t,
        rtol=1e-10,
        atol=1e-10,
    )
    return sol.y.T


X_clean = simulate_true_system([1.0, 1.0])

noise = noise_sigma * np.std(X_clean, axis=0) * np.random.randn(*X_clean.shape)
X_noisy = X_clean + noise


# ===============================
# Weak / Smoothed SINDy model
# ===============================
library = ps.PolynomialLibrary(degree=2)

optimizer = ps.STLSQ(
    threshold=0.1,
    alpha=0.0,
)

differentiation_method = ps.SmoothedFiniteDifference()



model = ps.SINDy(
    feature_library=library,
    optimizer=optimizer,
    differentiation_method=differentiation_method,
)


# ===============================
# Model fitting
# ===============================
model.fit(X_noisy, t=dt)

print("\nDiscovered Weak / Smoothed SINDy model:")
model.print()


# ===============================
# Validation (trajectory)
# ===============================
X_sim = model.simulate(X_noisy[0], t)

plt.figure(figsize=(6, 6))
plt.plot(X_clean[:, 0], X_clean[:, 1], "k", label="True system")
plt.plot(X_sim[:, 0], X_sim[:, 1], "--r", label="Weak / Smoothed SINDy")
plt.xlabel("Prey")
plt.ylabel("Predator")
plt.title("Stage 9: Weak / Smoothed SINDy Validation")
plt.legend()
plt.tight_layout()
plt.show()
