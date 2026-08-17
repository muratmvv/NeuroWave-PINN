"""# NeuroWave-PINN: Physics-Informed Neural Network for Continuous PDE Simulation

A Physics-Informed Neural Network (PINN) implemented in PyTorch that solves 1D spatio-temporal dissipation and wave propagation partial differential equations (PDEs) by embedding mathematical conservation laws directly into the backpropagation objective.

---

## Key Highlights & Mechanics
- **Physics-Constrained Optimization:** Augments sparse empirical loss with differential equation residuals ($u_t - \\alpha u_{xx} = 0$).
- **Mesh-Free Spatio-Temporal Domain:** Dynamically samples collocation coordinates $(x, t)$ over continuous manifolds using automated differentiation (`torch.autograd.grad`).
- **Smooth Manifold Mapping:** Utilizes $C^\\infty$ continuous Tanh non-linearities to avoid second-order gradient vanishing.
- **Sensor Fusion:** Reconstructs continuous physical fields from sparse, noisy probe telemetry.

---

## Mathematical Formulation

The neural surrogate models the scalar potential field $u(x, t)$:

$$\\mathcal{L}_{total} = \\lambda \\mathcal{L}_{data} + \\mathcal{L}_{pde}$$

Where:
- $\\mathcal{L}_{data} = \\frac{1}{N} \\sum (u_{pred} - u_{measured})^2$
- $\\mathcal{L}_{pde} = \\frac{1}{M} \\sum \\left( \\frac{\\partial u}{\\partial t} - \\alpha \\frac{\\partial^2 u}{\\partial x^2} \\right)^2$

---

## Project Structure
```text
├── Untitled.ipynb       # Interactive training, autograd engine & simulation plots
├── sensor_data.csv      # Telemetry dataset with synthetic Gaussian noise
├── neurowave_pinn.pth   # Converged model checkpoint
├── .gitignore           # Python & PyTorch ignore configurations
└── README.md            # Technical architecture documentation
