"""
Stage 1: Clean simulation of Lotka–Volterra system
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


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
# Time span and initial condition
# -------------------------------------------------
t_span = (0, 15)
t_eval = np.linspace(*t_span, 1000)
z0 = [1.0, 1.0]


# -------------------------------------------------
# Solve ODE
# -------------------------------------------------
sol = solve_ivp(lotka_volterra, t_span, z0, t_eval=t_eval)

x_clean = sol.y.T


# -------------------------------------------------
# Plot
# -------------------------------------------------
plt.figure()
plt.plot(x_clean[:, 0], x_clean[:, 1])
plt.xlabel("Prey (x)")
plt.ylabel("Predator (y)")
plt.title("Clean Lotka–Volterra Phase Plot")
plt.grid()
plt.show()
plt.close()
