
import torch

from scientific_ml.pinn.derivatives import (
    compute_temperature_derivatives,
)


def compute_pde_residual(model, coordinates):
    """
    Calculate the dimensionless PDE residual for transient
    three-dimensional heat conduction.

    Governing equation:

        dT*/dt* = d2T*/dx*2 + d2T*/dy*2 + d2T*/dz*2

    The volumetric heat source is zero (q_v = 0).

    Coordinate order:
        x*, y*, z*, t*

    Parameters
    ----------
    model : torch.nn.Module
        Temperature prediction model.

    coordinates : torch.Tensor
        Tensor with shape (N, 4).

    Returns
    -------
    torch.Tensor
        PDE residual with shape (N, 1).
    """

    if not isinstance(coordinates, torch.Tensor):
        raise TypeError("Coordinates must be a PyTorch tensor.")

    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError(
            "Coordinates must have shape (N, 4)."
        )

    if coordinates.shape[0] == 0:
        raise ValueError("Coordinates cannot be empty.")

    derivatives = compute_temperature_derivatives(
        model,
        coordinates,
    )

    temperature_time = derivatives["T_t"]

    temperature_xx = derivatives["T_xx"]
    temperature_yy = derivatives["T_yy"]
    temperature_zz = derivatives["T_zz"]

    residual = (
        temperature_time
        - temperature_xx
        - temperature_yy
        - temperature_zz
    )

    return residual


def compute_pde_loss(model, coordinates):
    """
    Calculate the mean squared PDE residual.

    L_PDE = mean(residual ** 2)

    Parameters
    ----------
    model : torch.nn.Module
        Temperature prediction model.

    coordinates : torch.Tensor
        Collocation coordinates with shape (N, 4).

    Returns
    -------
    torch.Tensor
        Scalar PDE loss.
    """

    residual = compute_pde_residual(
        model,
        coordinates,
    )

    return torch.mean(residual ** 2)


def compute_batched_pde_loss(
    model,
    coordinates,
    batch_size=256,
    backward=False,
):
    """
    Calculate the mean PDE loss using smaller collocation batches.

    When backward=False:
        Calculates the complete mean PDE loss without retaining
        all batch computation graphs simultaneously.

    When backward=True:
        Performs backward propagation for each appropriately
        weighted batch. Gradients accumulate in model parameters.

        The caller must clear existing gradients before invoking
        this function.

    The final returned loss is detached from the computation graph.

    Parameters
    ----------
    model : torch.nn.Module
        Temperature prediction model.

    coordinates : torch.Tensor
        Complete collocation coordinate tensor (N, 4).

    batch_size : int, optional
        Number of collocation points processed per batch.
        Default is 256.

    backward : bool, optional
        Whether to accumulate parameter gradients during
        batch processing. Default is False.

    Returns
    -------
    torch.Tensor
        Detached scalar representing the mean PDE loss
        across the complete collocation dataset.
    """

    if not isinstance(coordinates, torch.Tensor):
        raise TypeError("Coordinates must be a PyTorch tensor.")

    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError(
            "Coordinates must have shape (N, 4)."
        )

    if coordinates.shape[0] == 0:
        raise ValueError("Coordinates cannot be empty.")

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        raise ValueError(
            "Batch size must be a positive integer."
        )

    if not isinstance(backward, bool):
        raise TypeError("backward must be a boolean.")

    total_points = coordinates.shape[0]

    total_loss = torch.zeros(
        (),
        dtype=coordinates.dtype,
        device=coordinates.device,
    )

    for start in range(0, total_points, batch_size):

        end = min(start + batch_size, total_points)

        batch_coordinates = coordinates[start:end]

        batch_loss = compute_pde_loss(
            model,
            batch_coordinates,
        )

        if not torch.isfinite(batch_loss).all():

            raise RuntimeError(
                "Non-finite PDE loss detected during "
                "batched evaluation."
            )

        # Preserve the mathematical equivalence of the
        # full-dataset mean, including the final smaller batch.

        batch_weight = (
            batch_coordinates.shape[0] / total_points
        )

        weighted_loss = batch_loss * batch_weight

        if backward:

            weighted_loss.backward()

        total_loss += weighted_loss.detach()

    return total_loss
