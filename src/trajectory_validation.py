# src/trajectory_validation.py

import numpy as np
import matplotlib.pyplot as plt
import pysindy as ps

from scipy.integrate import solve_ivp
from lotka_volterra import lotka_volterra


# -------------------------------
# Simulation parameters
# -------------------------------
dt = 0.01
t_train = np.arange(0, 15, dt)
t_test = np.arange(0, 30, dt)   # long-term horizon
x0 = [1.0, 1.0]

noise_sigma = 0.05


# -------------------------------
# Generate true system
# -------------------------------
def simulate_true(t_eval):
    sol = solve_ivp(
        lotka_volterra,
        (t_eval[0], t_eval[-1]),
        x0,
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-10,
    )
    return sol.y.T


np.random.seed(42)

X_clean = simulate_true(t_train)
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
# Long-term simulation
# -------------------------------
X_true_long = simulate_true(t_test)
X_sindy_long = model.simulate(x0, t_test)


# -------------------------------
# Time-series comparison
# -------------------------------
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(t_test, X_true_long[:, 0], "k", label="True x")
plt.plot(t_test, X_sindy_long[:, 0], "--r", label="SINDy x")
plt.xlabel("Time")
plt.ylabel("Prey Population")
plt.title("Long-Term Dynamics (x)")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(t_test, X_true_long[:, 1], "k", label="True y")
plt.plot(t_test, X_sindy_long[:, 1], "--r", label="SINDy y")
plt.xlabel("Time")
plt.ylabel("Predator Population")
plt.title("Long-Term Dynamics (y)")
plt.legend()

plt.tight_layout()
plt.show()


# -------------------------------
# Phase portrait comparison
# -------------------------------
plt.figure(figsize=(5, 5))
plt.plot(
    X_true_long[:, 0],
    X_true_long[:, 1],
    "k",
    label="True system",
)
plt.plot(
    X_sindy_long[:, 0],
    X_sindy_long[:, 1],
    "--r",
    label="SINDy model",
)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Phase Portrait (Long-Term)")
plt.legend()
plt.tight_layout()
plt.show()
