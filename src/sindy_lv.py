"""
Stage 3: SINDy for Lotka–Volterra system
"""

import numpy as np
from pathlib import Path
from sklearn.linear_model import Lasso


# -------------------------------------------------
# Load data
# -------------------------------------------------
DATA_PATH = Path("data/lv_data.npz")

if not DATA_PATH.exists():
    raise FileNotFoundError("Run lv_data.py first!")

data = np.load(DATA_PATH)

x = data["x_noisy"]
dx = data["dx_noisy"]


# -------------------------------------------------
# Build SINDy library
# -------------------------------------------------
def build_library(x):
    x1 = x[:, 0]
    x2 = x[:, 1]

    Theta = np.column_stack([
        np.ones(len(x1)),
        x1,
        x2,
        x1**2,
        x1 * x2,
        x2**2
    ])

    names = ["1", "x", "y", "x^2", "x y", "y^2"]
    return Theta, names


Theta, feature_names = build_library(x)


# -------------------------------------------------
# Sparse regression
# -------------------------------------------------
lasso = Lasso(alpha=0.01, fit_intercept=False, max_iter=20000)

Xi = np.zeros((Theta.shape[1], dx.shape[1]))

for i in range(dx.shape[1]):
    lasso.fit(Theta, dx[:, i])
    Xi[:, i] = lasso.coef_


# -------------------------------------------------
# Print equations
# -------------------------------------------------
variables = ["x", "y"]

print("\n✅ Discovered Lotka–Volterra equations:")

for i, var in enumerate(variables):
    print(f"\n{var}_dot = ", end="")
    for coef, name in zip(Xi[:, i], feature_names):
        if abs(coef) > 1e-3:
            print(f"{coef:+.3f} {name}  ", end="")
    print()
