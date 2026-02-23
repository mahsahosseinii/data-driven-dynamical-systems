# src/multi_ic_validation.py

import numpy as np
import matplotlib.pyplot as plt
import pysindy as ps
from scipy.integrate import solve_ivp

from lotka_volterra import lotka_volterra


# -------------------------------
# Parameters
# -------------------------------
dt = 0.01
t_train = np.arange(0, 15, dt)
t_test = np.arange(0, 25, dt)

noise_sigma = 0.05
np.random.seed(42)


# Multiple initial conditions
initial_conditions = [
    [0.8, 0.8],
    [1.0, 1.0],
    [1.2, 0.9],
    [1.5, 1.5],
]


# -------------------------------
# True system simulator
# -------------------------------
def simulate_true(x0, t_eval):
    sol = solve_ivp(
        lotka_volterra,
        (t_eval[0], t_eval[-1]),
        x0,
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-10,
    )
    return sol.y.T


# -------------------------------
# Training data (single IC)
# -------------------------------
X_clean = simulate_true([1.0, 1.0], t_train)
noise = noise_sigma * np.std(X_clean, axis=0) * np.random.randn(*X_clean.shape)
X_noisy = X_clean + noise


# -------------------------------
# Fit SINDy model
# -------------------------------
model = ps.SINDy(
    feature_library=ps.PolynomialLibrary(degree=2),
    optimizer=ps.STLSQ(threshold=0.1),
)

model.fit(X_noisy, t=dt)

print("\nDiscovered SINDy model:")
model.print()


# -------------------------------
# Phase portrait comparison
# -------------------------------
plt.figure(figsize=(6, 6))

for x0 in initial_conditions:
    X_true = simulate_true(x0, t_test)
    X_sindy = model.simulate(x0, t_test)

    plt.plot(
        X_true[:, 0],
        X_true[:, 1],
        "k",
        alpha=0.6,
    )
    plt.plot(
        X_sindy[:, 0],
        X_sindy[:, 1],
        "--r",
        alpha=0.6,
    )

plt.xlabel("x (Prey)")
plt.ylabel("y (Predator)")
plt.title("Phase Portraits for Multiple Initial Conditions")
plt.tight_layout()
plt.show()
