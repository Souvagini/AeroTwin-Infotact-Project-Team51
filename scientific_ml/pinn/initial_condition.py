
import torch


def compute_initial_condition_loss(
    model,
    coordinates: torch.Tensor,
) -> torch.Tensor:
    """
    Enforce the dimensionless uniform initial condition:

        T*(x*, y*, z*, 0) = 0

    Coordinates:
        (x*, y*, z*, t*)

    Model output:
        Dimensionless temperature T*.
    """

    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError(
            "Coordinates must have shape (N, 4)."
        )

    if coordinates.shape[0] == 0:
        raise ValueError("Coordinates cannot be empty.")

    initial_coordinates = coordinates.detach().clone()

    initial_coordinates[:, 3] = 0.0

    predicted_temperature = model.predict_temperature(
        initial_coordinates
    )

    target_temperature = torch.zeros_like(
        predicted_temperature
    )

    return torch.mean(
        (predicted_temperature - target_temperature) ** 2
    )
