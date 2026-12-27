"""
Inverse PDE formulation for the AeroTwin inverse PINN.

The forward PINN uses a fixed dimensionless diffusivity ratio of 1.
The inverse PINN replaces that coefficient with a trainable,
dynamically calculated thermal diffusivity ratio.
"""

import torch

from scientific_ml.pinn.derivatives import (
    compute_temperature_derivatives,
)
from scientific_ml.pinn.inverse.parameters import (
    InverseThermalParameters,
)


def compute_inverse_pde_residual(
    model,
    coordinates,
    thermal_parameters,
):
    """
    Calculate the inverse dimensionless heat-conduction residual.

    Governing equation:

        T_t* - beta * (T_xx* + T_yy* + T_zz*) = 0

    where:

        beta = alpha / alpha_reference

    The diffusivity ratio remains connected to the trainable
    thermal conductivity, allowing gradients to propagate
    through the PDE residual.

    Parameters
    ----------
    model : torch.nn.Module
        Temperature prediction model.

    coordinates : torch.Tensor
        Coordinates with shape (N, 4), ordered as x*, y*, z*, t*.

    thermal_parameters : InverseThermalParameters
        Trainable physical thermal parameters.

    Returns
    -------
    torch.Tensor
        Inverse PDE residual with shape (N, 1).
    """

    if not isinstance(coordinates, torch.Tensor):
        raise TypeError("Coordinates must be a PyTorch tensor.")

    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError("Coordinates must have shape (N, 4).")

    if coordinates.shape[0] == 0:
        raise ValueError("Coordinates cannot be empty.")

    if not isinstance(
        thermal_parameters,
        InverseThermalParameters,
    ):
        raise TypeError(
            "thermal_parameters must be an "
            "InverseThermalParameters instance."
        )

    diffusivity_ratio = thermal_parameters.diffusivity_ratio

    if diffusivity_ratio.numel() != 1:
        raise ValueError(
            "Diffusivity ratio must be a scalar."
        )

    if not torch.isfinite(diffusivity_ratio).all():
        raise ValueError(
            "Diffusivity ratio must be finite."
        )

    if diffusivity_ratio.detach().item() <= 0:
        raise ValueError(
            "Diffusivity ratio must be positive."
        )

    derivatives = compute_temperature_derivatives(
        model,
        coordinates,
    )

    spatial_laplacian = (
        derivatives["T_xx"]
        + derivatives["T_yy"]
        + derivatives["T_zz"]
    )

    residual = (
        derivatives["T_t"]
        - diffusivity_ratio * spatial_laplacian
    )

    return residual


def compute_inverse_pde_loss(
    model,
    coordinates,
    thermal_parameters,
):
    """
    Calculate the mean squared inverse PDE residual.

        L_inverse_PDE = mean(residual ** 2)

    The loss remains differentiable with respect to both
    temperature-model parameters and thermal conductivity.
    """

    residual = compute_inverse_pde_residual(
        model,
        coordinates,
        thermal_parameters,
    )

    loss = torch.mean(residual ** 2)

    if not torch.isfinite(loss).all():
        raise RuntimeError(
            "Non-finite inverse PDE loss detected."
        )

    return loss
