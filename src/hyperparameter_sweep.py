# src/hyperparameter_sweep.py

import numpy as np
import matplotlib.pyplot as plt
import pysindy as ps

from lotka_volterra import lotka_volterra
from scipy.integrate import solve_ivp


# -------------------------------
# Ground-truth coefficients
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

noise_sigma = 0.05  # fixed noise for sweep


# -------------------------------
# Hyperparameter grid
# -------------------------------
thresholds = np.linspace(0.01, 0.5, 15)
degrees = [2, 3]

rmse_matrix = np.zeros((len(degrees), len(thresholds)))


# -------------------------------
# Helper functions
# -------------------------------
def simulate_system():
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


def coefficient_rmse(estimated, true):
    error = 0.0
    count = 0
    for eq in true:
        for term, true_val in true[eq].items():
            est_val = estimated.get(eq, {}).get(term, 0.0)
            error += (est_val - true_val) ** 2
            count += 1
    return np.sqrt(error / count)


# -------------------------------
# Data generation
# -------------------------------
np.random.seed(42)

X_clean = simulate_system()
noise = noise_sigma * np.std(X_clean, axis=0) * np.random.randn(*X_clean.shape)
X_noisy = X_clean + noise


# -------------------------------
# Hyperparameter sweep
# -------------------------------
print("\n=== Stage 6: Hyperparameter Sweep ===\n")

for i, deg in enumerate(degrees):
    for j, th in enumerate(thresholds):

        model = ps.SINDy(
            feature_library=ps.PolynomialLibrary(degree=deg),
            optimizer=ps.STLSQ(threshold=th),
        )

        model.fit(X_noisy, t=dt)

        coeffs = extract_coeffs(model)
        rmse = coefficient_rmse(coeffs, TRUE_COEFFS)
        rmse_matrix[i, j] = rmse

        print(f"degree={deg}, threshold={th:.3f} → RMSE={rmse:.4f}")


# -------------------------------
# Visualization (Heatmap)
# -------------------------------
plt.figure(figsize=(8, 4))

im = plt.imshow(
    rmse_matrix,
    aspect="auto",
    origin="lower",
    cmap="viridis",
)

plt.colorbar(im, label="Coefficient RMSE")

plt.xticks(
    ticks=np.arange(len(thresholds)),
    labels=[f"{t:.2f}" for t in thresholds],
    rotation=45,
)

plt.yticks(
    ticks=np.arange(len(degrees)),
    labels=[f"degree={d}" for d in degrees],
)

plt.xlabel("STLSQ Threshold")
plt.ylabel("Polynomial Degree")
plt.title("SINDy Hyperparameter Sensitivity (σ = 0.05)")
plt.tight_layout()
plt.show()
