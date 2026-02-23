import numpy as np
import matplotlib.pyplot as plt
import pysindy as ps
from sklearn.metrics import mean_squared_error

# --------------------------------------------------
# Load data
# --------------------------------------------------
data = np.load("data/lv_data.npz")



t = data["t"]
X = data["x_noisy"]      # ✅ اسم درست کلید
X_clean = data["x_clean"]

dt = t[1] - t[0]

# --------------------------------------------------
# SINDy configuration
# --------------------------------------------------
poly_order = 3
thresholds = np.logspace(-4, -1, 15)

library = ps.PolynomialLibrary(degree=poly_order)
differentiation_method = ps.SmoothedFiniteDifference()

rmse_list = []
n_terms_list = []
models = []

# --------------------------------------------------
# Pareto sweep over thresholds
# --------------------------------------------------
for thresh in thresholds:
    optimizer = ps.STLSQ(threshold=thresh)

    model = ps.SINDy(
        feature_library=library,
        optimizer=optimizer,
        differentiation_method=differentiation_method
    )

    model.fit(X, t=t)

    # Simulate trajectory
    X_sim = model.simulate(X[0], t)

    # RMSE w.r.t. clean data
    rmse = np.sqrt(mean_squared_error(X_clean, X_sim))

    # Sparsity (number of nonzero terms)
    n_terms = np.count_nonzero(model.coefficients())

    rmse_list.append(rmse)
    n_terms_list.append(n_terms)
    models.append(model)

    print(
        f"threshold={thresh:.2e} | RMSE={rmse:.3e} | terms={n_terms}"
    )

# --------------------------------------------------
# Pareto plot
# --------------------------------------------------
plt.figure(figsize=(6, 4))
plt.plot(n_terms_list, rmse_list, "o-")
plt.xlabel("Number of active terms (sparsity)")
plt.ylabel("Trajectory RMSE")
plt.title("Pareto Front – Model Selection")
plt.grid(True)
plt.tight_layout()
plt.show()

# --------------------------------------------------
# Select Pareto-optimal model (example: min RMSE)
# --------------------------------------------------
best_idx = np.argmin(rmse_list)
best_model = models[best_idx]

print("\n✅ Selected model:")
best_model.print()
