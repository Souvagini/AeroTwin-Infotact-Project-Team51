# AeroTwin – Infotact Project Team 51

## Project Overview

AeroTwin is a project developed as part of the Infotact Solutions Data Science and Machine Learning Internship. It explores an AI/ML-based digital twin solution for an aerospace-related application.

## Project Information

- Organization: Infotact Solutions
- Team:51
- Batch: 24
- Domain: Data Science and Machine Learning
- Project: AeroTwin

## Individual Contributor

- Contributor: Souvagini Indrajitsingh
- Working Branch: Souvagini
- Assigned Track: Scientific Machine Learning (PyTorch & PINNs)

---

# Scientific Machine Learning – Implementation

## Week 1 – Temperature Prediction Using PyTorch

Developed a baseline deep learning model for spatiotemporal temperature prediction.

### Implementation

- Generated 5,000 synthetic temperature samples using spatial coordinates (x, y, z) and time (t).
- Developed a fully connected neural network using PyTorch.
- Implemented three hidden layers with 64 neurons each and Tanh activation.
- Split the dataset into 80% training and 20% validation data.
- Implemented model training, validation, checkpoint management, and loss visualization.
- Evaluated predictions using MAE, RMSE, and R² metrics.

### Model Performance

| Metric | Result |
|---|---:|
| MAE | 0.6599 K |
| RMSE | 0.8846 K |
| R² Score | 0.9989 |

## Week 2 – Physics-Informed Neural Network (PINN)

Extended the baseline temperature prediction model by developing a Physics-Informed Neural Network using PyTorch and DeepXDE.

### Implementation

1. Physical Domain and Configuration
- Defined the three-dimensional spatial domain and time domain.
- Configured thermal properties and physical parameters.
- Implemented the heat conduction governing equation.

2. Physics-Based Modelling
- Implemented PDE residual calculations using automatic differentiation.
- Defined initial and boundary conditions.
- Implemented Robin, Dirichlet, and insulated boundary conditions.

3. Data and Physics Integration
- Integrated the pretrained Week 1 temperature model.
- Implemented supervised data loss and physics-based PDE loss.
- Combined data, physics, initial-condition, and boundary-condition losses.

4. Training Optimization
- Implemented batched PDE loss computation.
- Added adaptive collocation point resampling.
- Integrated gradient clipping and learning rate scheduling.
- Implemented early stopping and training loss monitoring.

5. Evaluation and Validation
- Developed independent PINN evaluation procedures.
- Implemented residual statistics and evaluation metrics.
- Generated training and validation visualizations.
- Added automated tests for PINN components.

### Physical Model Configuration

| Parameter | Value |
|---|---:|
| Thermal Conductivity | 11 W/m·K |
| Density | 8190 kg/m³ |
| Specific Heat Capacity | 435 J/kg·K |
| Reference Temperature | 300 K |
| Hot Gas Temperature | 1200 K |

### Testing

- Verified PDE loss calculations and gradient computation.
- Tested batched PDE loss implementation.
- Tested adaptive collocation sampling.
- Validated training and evaluation workflows through automated tests.

## Development Progress

| Week | Focus | Status |
|---|---|---|
| Week 1 | Temperature Prediction using PyTorch | Completed |
| Week 2 | PINN Development and Optimization | Implemented |
| Week 3 | Inverse Problem Solving and Time-Series Analysis | Upcoming |

## Technologies Used

- Python 3.11
- PyTorch
- DeepXDE
- NumPy
- Pandas
- Matplotlib
- Pytest
- Git and GitHub

## Development Status

Week 1 baseline temperature prediction and Week 2 PINN development have been implemented. Further development will focus on inverse problem solving, time-series analysis, and improving the Scientific ML component for final project integration.