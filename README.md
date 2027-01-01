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
| Week 3 | Inverse Problem Solving and Time-Series Analysis | In Progress |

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

Week 1 baseline temperature prediction and Week 2 PINN development have been implemented. Week 3 inverse PINN training, evaluation, and visualization have also been implemented. Time-series analysis, further model validation, and final project integration remain ongoing.

## Week 3 - Inverse Problem Solving Using PINN

Developed an inverse PINN framework to estimate thermal properties using sensor observations and physics-based constraints.

### Implementation

- Created an inverse PINN model and training package.
- Implemented trainable thermal conductivity.
- Implemented thermal diffusivity and diffusivity ratio calculations.
- Integrated sensor observations with physics-based loss functions.
- Added conductivity gradient monitoring and training history.
- Implemented adaptive collocation point resampling.
- Developed an inverse experiment training pipeline.
- Implemented evaluation metrics and sensor prediction exports.
- Generated training and evaluation visualizations.

### Experimental Results

| Metric | Result |
|---|---:|
| Initial Thermal Conductivity | 7.000000 W/(m*K) |
| Reference Thermal Conductivity | 11.000000 W/(m*K) |
| Estimated Thermal Conductivity | 7.204148 W/(m*K) |
| Absolute Conductivity Error | 3.795852 W/(m*K) |
| Relative Conductivity Error | 34.5077% |
| Estimated Thermal Diffusivity | 2.02213e-6 m2/s |
| Diffusivity Ratio | 0.654923 |
| Sensor MAE | 108.564082 K |
| Sensor RMSE | 132.340023 K |

The reference conductivity is an illustrative experimental value, not a verified material measurement. The results demonstrate an operational experimental pipeline, but parameter estimation accuracy requires further investigation.

### Training and Evaluation

- Completed 300 training epochs.
- Recorded conductivity gradients and gradient norms.
- Implemented adaptive collocation sampling.
- Saved the trained inverse model checkpoint and training history.
- Generated evaluation metrics and sensor prediction results.

### Generated Visualizations

- `conductivity_vs_epoch.png`
- `total_loss_vs_epoch.png`
- `loss_components_vs_epoch.png`
- `reference_vs_estimated_conductivity.png`
- `predicted_vs_observed_temperatures.png`

Experiment outputs are stored in `scientific_ml/pinn/outputs/inverse_experiment/`.

### Week 3 - Day 6: Validation and Stability Analysis

- Analyzed inverse PINN training convergence over 300 epochs.
- Recorded loss reduction, conductivity updates, gradient norms and learning-rate behavior.
- Evaluated estimated thermal conductivity against the configured reference.
- Generated stability summary JSON and CSV files.
- Exported 48 sensor-coordinate temperature predictions for dashboard integration.
- Generated conductivity, loss-convergence and gradient-stability plots.
- Executed the complete automated test suite: 120 tests passed.

**Validation results:** Total loss reduction was 93.20%. Estimated conductivity was 7.204148 W/(m�K), with a relative error of 34.51%. Sensor MAE was 108.56 K and RMSE was 132.34 K.

These results are preliminary. The synthetic benchmark is not a verified exact solution of the implemented PDE, so successful physical parameter recovery has not yet been established.

Day 6 outputs are stored in `scientific_ml/pinn/outputs/day6_inverse_validation/`.
