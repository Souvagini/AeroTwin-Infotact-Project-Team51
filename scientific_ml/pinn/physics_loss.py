
import torch

from scientific_ml.pinn.derivatives import (
    compute_temperature_derivatives,
)


def compute_pde_residual(model, coordinates):
    """
    Calculate the 3D transient heat-conduction PDE residual.

    Assumes dimensionless coordinates:
        x*, y*, z*, t*

    Governing equation:
        T_t* = T_x*x* + T_y*y* + T_z*z*

    Volumetric heat generation:
        q_v = 0
    """

    derivatives = compute_temperature_derivatives(
        model,
        coordinates
    )

    # Time derivative
    T_t = derivatives["T_t"]

    # Sum of second-order spatial derivatives
    laplacian = (
        derivatives["T_xx"]
        + derivatives["T_yy"]
        + derivatives["T_zz"]
    )

    # Dimensionless PDE residual (q_v = 0)
    residual = T_t - laplacian

    return residual


def compute_pde_loss(model, coordinates):
    """
    Calculate mean squared PDE residual.

    L_PDE = mean(residual^2)
    """

    residual = compute_pde_residual(
        model,
        coordinates
    )

    loss = torch.mean(residual ** 2)

    return loss
