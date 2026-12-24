# AeroTwin – PINN-Based Digital Twin for Gas Turbine Blade Thermal Analysis

## Project Overview

AeroTwin is a Physics-Informed Neural Network (PINN)-based Digital Twin project focused on predicting transient temperature distribution in gas turbine blades using heat conduction physics and deep learning.

The project aims to integrate governing thermal equations with neural networks to develop an accurate and physics-consistent thermal prediction model.

## Objectives

- Develop 2D and 3D transient heat conduction models.
- Formulate PDE residuals for PINN implementation.
- Derive spatial and temporal temperature derivatives.
- Define initial and boundary conditions.
- Develop physics-based loss functions.
- Build a foundation for a thermal Digital Twin.

## Baseline Physical Parameters

| Parameter | Value |
|---|---:|
| Thermal Conductivity | 11 W/(m·K) |
| Density | 8190 kg/m³ |
| Specific Heat | 435 J/(kg·K) |
| Reference Temperature | 300 K |
| Hot Gas Temperature | 1200 K |
| Coolant Temperature | 480 K |
| Thermal Diffusivity | 3.087589294 × 10⁻⁶ m²/s |

## Methodology

1. Mathematical modelling of transient heat conduction.
2. Formulation of 2D and 3D heat equations.
3. PINN PDE residual derivation.
4. Initial and boundary-condition formulation.
5. Physics-based loss-function development.
6. Future PINN implementation and validation.

## Technology Stack

- Python
- PyTorch / TensorFlow
- NumPy
- SciPy
- Matplotlib
- Jupyter Notebook

## Project Progress

**Completed:**
- Governing heat equation derivation.
- 2D and 3D PDE formulation.
- Temperature derivative formulation.
- Initial and boundary conditions.
- PINN physics-loss formulation.

**Upcoming:**
- PINN architecture development.
- Model implementation and training.
- Temperature visualization.
- Model validation and Digital Twin development.

## Documentation

The repository includes the mathematical formulation document covering PDE residuals, temperature derivatives, initial and boundary conditions, and PINN loss functions.

## Project Domain

Scientific Machine Learning | Heat Transfer | Physics-Informed Neural Networks | Digital Twin Technology

---

*This project is under development.*
