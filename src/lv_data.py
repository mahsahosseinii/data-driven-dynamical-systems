"""
Stage 2: Generate noisy data and save for SINDy
"""

import numpy as np
from pathlib import Path
from scipy.integrate import solve_ivp


# -------------------------------------------------
# Paths
# -------------------------------------------------
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / "lv_data.npz"


# -------------------------------------------------
# Parameters
# -------------------------------------------------
alpha = 1.5
beta = 1.0
delta = 0.75
gamma = 1.0


def lotka_volterra(t, z):
    x, y = z
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]


# -------------------------------------------------
# Time span
# -------------------------------------------------
t_span = (0, 15)
t_eval = np.linspace(*t_span, 1000)
dt = t_eval[1] - t_eval[0]
z0 = [1.0, 1.0]


# -------------------------------------------------
# Solve system
# -------------------------------------------------
sol = solve_ivp(lotka_volterra, t_span, z0, t_eval=t_eval)

x_clean = sol.y.T
dx_clean = np.gradient(x_clean, dt, axis=0)


# -------------------------------------------------
# Add noise (5%)
# -------------------------------------------------
noise_level = 0.05
x_noisy = x_clean + noise_level * np.std(x_clean, axis=0) * np.random.randn(*x_clean.shape)
dx_noisy = np.gradient(x_noisy, dt, axis=0)


# -------------------------------------------------
# Save data
# -------------------------------------------------
np.savez(
    DATA_PATH,
    t=t_eval,
    x_clean=x_clean,
    dx_clean=dx_clean,
    x_noisy=x_noisy,
    dx_noisy=dx_noisy
)

print(f"✅ Data saved to {DATA_PATH.resolve()}")
