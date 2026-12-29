
"""
Boundary-condition losses for the AeroTwin PINN.

Supports:
1. Forward PINN boundary losses with fixed Biot numbers.
2. Inverse PINN boundary losses with trainable thermal conductivity.

The forward implementation is retained so existing forward training
and evaluation code can continue using the same function.
"""

import torch

from scientific_ml.pinn import config
from scientific_ml.pinn.inverse.parameters import (
    InverseThermalParameters,
)


def _normal_derivative(model, coordinates, normals):
    """
    Calculate the spatial temperature derivative along boundary normals.

    Args:
        model: PINN model exposing predict_temperature().
        coordinates: Boundary coordinates with shape (N, 4).
        normals: Spatial boundary normals with shape (N, 3).

    Returns:
        Temperature derivative along the boundary normals, shape (N, 1).
    """
    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError(
            "coordinates must have shape (N, 4)."
        )

    if normals.ndim != 2 or normals.shape[1] != 3:
        raise ValueError(
            "normals must have shape (N, 3)."
        )

    if coordinates.shape[0] != normals.shape[0]:
        raise ValueError(
            "coordinates and normals must have the same number of rows."
        )

    if coordinates.device != normals.device:
        raise ValueError(
            "coordinates and normals must be on the same device."
        )

    if coordinates.dtype != normals.dtype:
        raise ValueError(
            "coordinates and normals must have the same dtype."
        )

    if not torch.isfinite(coordinates).all():
        raise ValueError("coordinates contain non-finite values.")

    if not torch.isfinite(normals).all():
        raise ValueError("normals contain non-finite values.")

    coordinates_with_grad = (
        coordinates.detach().clone().requires_grad_(True)
    )

    temperature = model.predict_temperature(
        coordinates_with_grad
    )

    if temperature.ndim != 2 or temperature.shape[1] != 1:
        raise ValueError(
            "model.predict_temperature() must return shape (N, 1)."
        )

    temperature_gradient = torch.autograd.grad(
        outputs=temperature,
        inputs=coordinates_with_grad,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
        retain_graph=True,
    )[0]

    spatial_gradient = temperature_gradient[:, :3]

    normal_derivative = torch.sum(
        spatial_gradient * normals,
        dim=1,
        keepdim=True,
    )

    return normal_derivative


def compute_boundary_condition_loss(
    model,
    hot_gas_coordinates,
    hot_gas_normals,
    coolant_coordinates,
    coolant_normals,
    root_coordinates,
    tip_coordinates,
    tip_normals,
    Bi_g,
    Bi_c,
    T_c_star,
    T_root_star,
):
    """
    Calculate the forward PINN boundary-condition loss.

    Boundary conditions:
    - Hot gas: Robin boundary condition.
    - Coolant: Robin boundary condition.
    - Root: Dirichlet boundary condition.
    - Tip: Insulated Neumann boundary condition.

    Bi_g and Bi_c are fixed inputs for forward PINN training.
    """

    hot_gas_temperature = model.predict_temperature(
        hot_gas_coordinates
    )

    coolant_temperature = model.predict_temperature(
        coolant_coordinates
    )

    root_temperature = model.predict_temperature(
        root_coordinates
    )

    hot_gas_derivative = _normal_derivative(
        model,
        hot_gas_coordinates,
        hot_gas_normals,
    )

    coolant_derivative = _normal_derivative(
        model,
        coolant_coordinates,
        coolant_normals,
    )

    tip_derivative = _normal_derivative(
        model,
        tip_coordinates,
        tip_normals,
    )

    # Convert boundary parameters to compatible tensors.
    Bi_g = torch.as_tensor(
        Bi_g,
        dtype=hot_gas_temperature.dtype,
        device=hot_gas_temperature.device,
    )

    Bi_c = torch.as_tensor(
        Bi_c,
        dtype=coolant_temperature.dtype,
        device=coolant_temperature.device,
    )

    T_c_star = torch.as_tensor(
        T_c_star,
        dtype=coolant_temperature.dtype,
        device=coolant_temperature.device,
    )

    T_root_star = torch.as_tensor(
        T_root_star,
        dtype=root_temperature.dtype,
        device=root_temperature.device,
    )

    # Hot-gas Robin boundary condition.
    hot_gas_residual = (
        -hot_gas_derivative
        - Bi_g * (hot_gas_temperature - 1.0)
    )

    # Coolant Robin boundary condition.
    coolant_residual = (
        -coolant_derivative
        - Bi_c * (coolant_temperature - T_c_star)
    )

    # Root Dirichlet boundary condition.
    root_residual = (
        root_temperature - T_root_star
    )

    # Insulated tip Neumann boundary condition.
    tip_residual = tip_derivative

    hot_gas_loss = torch.mean(
        hot_gas_residual ** 2
    )

    coolant_loss = torch.mean(
        coolant_residual ** 2
    )

    root_loss = torch.mean(
        root_residual ** 2
    )

    tip_loss = torch.mean(
        tip_residual ** 2
    )

    boundary_condition_loss = (
        hot_gas_loss
        + coolant_loss
        + root_loss
        + tip_loss
    )

    return {
        "boundary_condition_loss": boundary_condition_loss,
        "hot_gas_loss": hot_gas_loss,
        "coolant_loss": coolant_loss,
        "root_loss": root_loss,
        "tip_loss": tip_loss,
    }


def compute_inverse_biot_numbers(thermal_parameters):
    """
    Calculate conductivity-dependent dimensionless Biot numbers.

    Bi_g = h_g * L / k
    Bi_c = h_c * L / k

    The convection coefficients and characteristic length are fixed.
    Thermal conductivity is trainable.

    Returns:
        Bi_g: Hot-gas Biot number.
        Bi_c: Coolant Biot number.

    Both returned tensors remain connected to Autograd.
    """

    if not isinstance(
        thermal_parameters,
        InverseThermalParameters,
    ):
        raise TypeError(
            "thermal_parameters must be an "
            "InverseThermalParameters instance."
        )

    conductivity = thermal_parameters.thermal_conductivity

    if not torch.isfinite(conductivity).all():
        raise ValueError(
            "Thermal conductivity must be finite."
        )

    if conductivity.detach().item() <= 0:
        raise ValueError(
            "Thermal conductivity must be positive."
        )

    gas_numerator = (
        config.HOT_GAS_CONVECTION_COEFFICIENT
        * config.CHARACTERISTIC_LENGTH
    )

    coolant_numerator = (
        config.COOLANT_CONVECTION_COEFFICIENT
        * config.CHARACTERISTIC_LENGTH
    )

    Bi_g = gas_numerator / conductivity
    Bi_c = coolant_numerator / conductivity

    return Bi_g, Bi_c


def compute_inverse_boundary_condition_loss(
    model,
    hot_gas_coordinates,
    hot_gas_normals,
    coolant_coordinates,
    coolant_normals,
    root_coordinates,
    tip_coordinates,
    tip_normals,
    thermal_parameters,
    T_c_star,
    T_root_star,
):
    """
    Calculate inverse PINN boundary-condition losses.

    Unlike the forward implementation, the Biot numbers are calculated
    dynamically from the trainable thermal conductivity.

    This allows boundary-condition loss gradients to flow back to
    thermal_parameters.log_thermal_conductivity.

    Returns:
        Dictionary containing:
        - boundary_condition_loss
        - hot_gas_loss
        - coolant_loss
        - root_loss
        - tip_loss
        - Bi_g
        - Bi_c
    """

    Bi_g, Bi_c = compute_inverse_biot_numbers(
        thermal_parameters
    )

    boundary_losses = compute_boundary_condition_loss(
        model=model,
        hot_gas_coordinates=hot_gas_coordinates,
        hot_gas_normals=hot_gas_normals,
        coolant_coordinates=coolant_coordinates,
        coolant_normals=coolant_normals,
        root_coordinates=root_coordinates,
        tip_coordinates=tip_coordinates,
        tip_normals=tip_normals,
        Bi_g=Bi_g,
        Bi_c=Bi_c,
        T_c_star=T_c_star,
        T_root_star=T_root_star,
    )

    boundary_losses["Bi_g"] = Bi_g
    boundary_losses["Bi_c"] = Bi_c

    return boundary_losses
