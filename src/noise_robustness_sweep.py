# src/noise_robustness_sweep.py

import numpy as np
import matplotlib.pyplot as plt
import pysindy as ps

from lotka_volterra import lotka_volterra
from scipy.integrate import solve_ivp


# -------------------------------
# Ground-truth parameters
# -------------------------------
TRUE_COEFFS = {
    "dx": {"x": 1.5, "xy": -1.0},
    "dy": {"y": -1.0, "xy": 0.75},
}


# -------------------------------
# Simulation settings
# -------------------------------
t_span = (0.0, 15.0)
dt = 0.01
t_eval = np.arange(t_span[0], t_span[1], dt)
x0 = [1.0, 1.0]

noise_levels = [0.0, 0.01, 0.05, 0.1]


# -------------------------------
# Helper functions
# -------------------------------
def simulate_clean_system():
    sol = solve_ivp(
        lotka_volterra,
        t_span,
        x0,
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-10,
    )
    return sol.y.T


def extract_coeffs(model):
    names = model.get_feature_names()
    coeffs = model.coefficients()

    extracted = {"dx": {}, "dy": {}}

    for i, eq in enumerate(["dx", "dy"]):
        for name, c in zip(names, coeffs[i]):
            if abs(c) > 1e-6:
                extracted[eq][name] = c

    return extracted


def coefficient_error(estimated, true):
    error = 0.0
    count = 0

    for eq in true:
        for term, true_val in true[eq].items():
            est_val = estimated.get(eq, {}).get(term, 0.0)
            error += (est_val - true_val) ** 2
            count += 1

    return np.sqrt(error / count)


# -------------------------------
# Main experiment
# -------------------------------
np.random.seed(42)

X_clean = simulate_clean_system()
errors = []

print("\n=== Noise Robustness Sweep ===\n")

for sigma in noise_levels:
    noise = sigma * np.std(X_clean, axis=0) * np.random.randn(*X_clean.shape)
    X_noisy = X_clean + noise

    model = ps.SINDy(
        feature_library=ps.PolynomialLibrary(degree=2),
        optimizer=ps.STLSQ(threshold=0.1),
    )

    model.fit(X_noisy, t=dt)

    coeffs = extract_coeffs(model)
    err = coefficient_error(coeffs, TRUE_COEFFS)
    errors.append(err)

    print(f"Noise level σ = {sigma:.2f}")
    model.print()
    print(f"Coefficient RMSE: {err:.4f}\n")


# -------------------------------
# Plot results
# -------------------------------
plt.figure(figsize=(6, 4))
plt.plot(noise_levels, errors, "o-", linewidth=2)
plt.xlabel("Noise standard deviation σ")
plt.ylabel("Coefficient RMSE")
plt.title("SINDy Noise Robustness Analysis")
plt.grid(True)
plt.tight_layout()
plt.show()
