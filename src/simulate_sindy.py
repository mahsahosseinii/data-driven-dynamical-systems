import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import pysindy as ps
from pathlib import Path


# -------------------------
# Load data
# -------------------------
DATA_PATH = Path("data/lv_data.npz")
data = np.load(DATA_PATH)

t = data["t"]
x0 = data["x_clean"][0]


# -------------------------
# Re-train SINDy model
# -------------------------
library = ps.PolynomialLibrary(degree=2, include_bias=False)
optimizer = ps.STLSQ(threshold=0.1)

model = ps.SINDy(
    feature_library=library,
    optimizer=optimizer
)

model.fit(data["x_noisy"], t=t)
model.print()


# -------------------------
# Simulate learned system
# -------------------------
t_span = (t[0], t[-1])
t_eval = t

x_sindy = model.simulate(x0, t_eval)


# -------------------------
# True Lotka–Volterra system
# -------------------------
alpha, beta, delta, gamma = 1.5, 1.0, 0.75, 1.0

def lotka_volterra(t, z):
    x, y = z
    dx = alpha * x - beta * x * y
    dy = delta * x * y - gamma * y
    return [dx, dy]

sol_true = solve_ivp(lotka_volterra, t_span, x0, t_eval=t_eval)


# -------------------------
# Plot comparison
# -------------------------
plt.figure(figsize=(6, 5))
plt.plot(sol_true.y[0], sol_true.y[1], label="True system", linewidth=2)
plt.plot(x_sindy[:, 0], x_sindy[:, 1], "--", label="SINDy learned")
plt.xlabel("Prey (x)")
plt.ylabel("Predator (y)")
plt.legend()
plt.title("Stage 4: True vs Learned Dynamics")
plt.grid()
plt.show()
