<div align="center">

# NeuroWave-PINN

**Physics-Informed Neural Network for Continuous Spatio-Temporal PDE Simulation**

A PyTorch Physics-Informed Neural Network (PINN) that solves 1D spatio-temporal dissipation and wave propagation partial differential equations by embedding governing differential residuals directly into the training objective.

[![PyTorch](https://img.shields.io/badge/PyTorch-PINN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scientific Computing](https://img.shields.io/badge/Domain-PDE_%26_Physics_ML-0F766E?style=for-the-badge)](https://pytorch.org/docs/stable/autograd.html)

</div>

---

## Overview

Traditional numerical PDE solvers rely on spatial-temporal grids that can struggle with sparse observations or high-dimensional parameterization. **NeuroWave-PINN** trains a continuous neural surrogate $u(x, t)$ in **PyTorch** to reconstruct 1D physical fields from sparse, noisy sensor telemetry while enforcing governing differential constraints directly during backpropagation.

---

## Key Highlights & Mechanics

- **Physics-Constrained Optimization:** Combines empirical sensor supervision with differential equation residuals ($u_t - \alpha u_{xx} = 0$) inside a composite loss function.
- **Mesh-Free Spatio-Temporal Sampling:** Evaluates collocation points $(x, t)$ across continuous coordinates and computes exact partial derivatives via automatic differentiation (`torch.autograd.grad`).
- **Smooth Manifold Activations:** Uses smooth $C^\infty$ `Tanh` activations so higher-order spatial derivatives ($u_{xx}$) remain non-zero and well-behaved during optimization.
- **Noisy Sensor Reconstruction:** Reconstructs continuous spatio-temporal fields from sparse probe measurements corrupted by synthetic Gaussian noise.

---

## Mathematical Formulation

The neural network approximates the scalar field $u(x, t)$ by minimizing a weighted loss over sensor measurements and interior collocation points:

$$\mathcal{L}_{total} = \lambda \mathcal{L}_{data} + \mathcal{L}_{pde}$$

where:

$$\mathcal{L}_{data} = \frac{1}{N} \sum_{i=1}^{N} \left(u_{pred}(x_i, t_i) - u_{measured}(x_i, t_i)\right)^2$$

$$\mathcal{L}_{pde} = \frac{1}{M} \sum_{j=1}^{M} \left( \frac{\partial u}{\partial t} - \alpha \frac{\partial^2 u}{\partial x^2} \right)^2$$

---

## Project Structure

    ├── Untitled.ipynb       # Interactive training, autograd engine & simulation plots
    ├── sensor_data.csv      # Telemetry dataset with synthetic Gaussian noise
    ├── neurowave_pinn.pth   # Converged model checkpoint
    ├── .gitignore           # Python & PyTorch ignore configurations
    └── README.md            # Technical architecture documentation

---

## Getting Started

### Prerequisites

- Python 3.8+
- PyTorch, NumPy, Pandas, and Matplotlib

### Installation & Execution

1. **Clone the repository**

       git clone https://github.com/muratmvv/your-repo-name.git
       cd your-repo-name

2. **Install dependencies**

       pip install torch numpy pandas matplotlib jupyter

3. **Run the notebook**

       jupyter notebook Untitled.ipynb
