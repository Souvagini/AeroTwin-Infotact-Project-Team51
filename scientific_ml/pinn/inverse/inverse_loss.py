"""Combined sensor and physics losses for the inverse AeroTwin PINN."""

import torch
import torch.nn.functional as F

from scientific_ml.pinn.initial_condition import (
    compute_initial_condition_loss,
)
from scientific_ml.pinn.inverse.physics import (
    compute_inverse_pde_loss,
)
from scientific_ml.pinn.combined_loss import (
    compute_combined_loss,
)


def compute_sensor_data_loss(
    model,
    sensor_coordinates,
    sensor_temperature_normalized,
):
    """Calculate sensor observation MSE using dimensionless T*."""

    if sensor_coordinates.ndim != 2 or sensor_coordinates.shape[1] != 4:
        raise ValueError("Sensor coordinates must have shape (N, 4).")

    if sensor_coordinates.shape[0] == 0:
        raise ValueError("Sensor coordinates cannot be empty.")

    if sensor_temperature_normalized.ndim == 1:
        sensor_temperature_normalized = (
            sensor_temperature_normalized.unsqueeze(1)
        )

    if sensor_temperature_normalized.shape != (
        sensor_coordinates.shape[0], 1
    ):
        raise ValueError("Sensor targets must have shape (N, 1).")

    if not torch.isfinite(sensor_coordinates).all():
        raise ValueError("Sensor coordinates must be finite.")

    if not torch.isfinite(sensor_temperature_normalized).all():
        raise ValueError("Sensor temperatures must be finite.")

    predictions = model.predict_temperature(sensor_coordinates)

    if predictions.shape != sensor_temperature_normalized.shape:
        raise ValueError("Prediction and sensor target shapes must match.")

    loss = F.mse_loss(
        predictions,
        sensor_temperature_normalized,
    )

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite sensor-data loss.")

    return loss


def compute_inverse_combined_loss(
    model,
    sensor_coordinates,
    sensor_temperature_normalized,
    collocation_coordinates,
    initial_coordinates,
    boundary_data,
    lambda_data=1.0,
    lambda_physics=1.0,
    lambda_initial=1.0,
    lambda_boundary=1.0,
    T_c_star=0.2,
    T_root_star=0.0,
):
    """Calculate all four inverse PINN loss components."""

    if not isinstance(boundary_data, dict):
        raise TypeError("boundary_data must be a dictionary.")

    required = {"gas", "coolant", "root", "tip"}

    if not required.issubset(boundary_data):
        raise ValueError("Missing required boundary data.")

    data_loss = compute_sensor_data_loss(
        model,
        sensor_coordinates,
        sensor_temperature_normalized,
    )

    physics_loss = compute_inverse_pde_loss(
        model,
        collocation_coordinates,
        model.thermal_parameters,
    )

    initial_loss = compute_initial_condition_loss(
        model,
        initial_coordinates,
    )

    gas_coordinates, gas_normals = boundary_data["gas"]
    coolant_coordinates, coolant_normals = boundary_data["coolant"]
    root_coordinates, _ = boundary_data["root"]
    tip_coordinates, tip_normals = boundary_data["tip"]

    from scientific_ml.pinn.boundary_loss import (
        compute_inverse_boundary_condition_loss,
    )

    boundary_losses = compute_inverse_boundary_condition_loss(
        model=model,
        hot_gas_coordinates=gas_coordinates,
        hot_gas_normals=gas_normals,
        coolant_coordinates=coolant_coordinates,
        coolant_normals=coolant_normals,
        root_coordinates=root_coordinates,
        tip_coordinates=tip_coordinates,
        tip_normals=tip_normals,
        thermal_parameters=model.thermal_parameters,
        T_c_star=T_c_star,
        T_root_star=T_root_star,
    )

    boundary_loss = boundary_losses["boundary_condition_loss"]

    losses = compute_combined_loss(
        data_loss=data_loss,
        physics_loss=physics_loss,
        initial_condition_loss=initial_loss,
        boundary_condition_loss=boundary_loss,
        lambda_data=lambda_data,
        lambda_physics=lambda_physics,
        lambda_initial=lambda_initial,
        lambda_boundary=lambda_boundary,
    )

    losses["Bi_g"] = boundary_losses["Bi_g"]
    losses["Bi_c"] = boundary_losses["Bi_c"]

    return losses


def create_inverse_optimizer(model, learning_rate=1e-4):
    """Create an optimizer for network and physical parameters."""

    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    parameters = list(model.parameters())

    parameter_ids = [id(parameter) for parameter in parameters]

    if len(parameter_ids) != len(set(parameter_ids)):
        raise ValueError("Duplicate trainable parameters detected.")

    if not parameters:
        raise ValueError("Model has no trainable parameters.")

    return torch.optim.Adam(
        parameters,
        lr=learning_rate,
    )
