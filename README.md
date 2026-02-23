# Data-Driven Dynamical Systems with SINDy

This project demonstrates the use of the **Sparse Identification of Nonlinear Dynamics (SINDy)** framework to identify governing equations of dynamical systems from data.

As a case study, the **Lotka–Volterra predator–prey system** is simulated, and SINDy is applied to recover the underlying differential equations.

---

## 📌 Overview

The main steps of the project are:
1. Simulate a known dynamical system (Lotka–Volterra)
2. Collect state trajectory data
3. Build a library of candidate nonlinear functions
4. Apply sparse regression to identify governing equations
5. Compare the identified model with the true dynamics

---

## 🧠 Methodology

The SINDy algorithm assumes that the dynamics can be written as:

dx/dt = Θ(x) ξ

where Θ(x) is a library of candidate functions and ξ is a sparse coefficient vector.  
Sparse regression is used to select only the most relevant terms.

---

## 🚀 How to Run the Code

Make sure you have Python installed along with the required packages:
- `numpy`
- `scipy`
- `matplotlib`

Run the main script:
```bash
python src/simulate_sindy.py
```
This script:
- Simulates the Lotka–Volterra system
- Applies SINDy to the generated data
- Displays and/or saves the results
 ---

## 📊 Results
The SINDy algorithm successfully recovers the dominant terms of the Lotka–Volterra equations, demonstrating that sparse regression can accurately identify governing equations from data.

Example identified dynamics:

(x₀)’ = 1.500 x₀ − 1.000 x₀ x₁

(x₁)’ = −1.001 x₁ + 0.751 x₀ x₁

These results closely match the true system parameters.

## 🔜 Next Steps
- Add noise to the simulated data
- Evaluate the robustness of SINDy under noisy conditions
- Compare different sparsification thresholds
---

## 📚 Reference

Brunton, S. L., Proctor, J. L., & Kutz, J. N.  
*Discovering governing equations from data by sparse identification of nonlinear dynamical systems.*  
Proceedings of the National Academy of Sciences, 2016.

---


## 👤 Author
Mahsa Hosseini

---
