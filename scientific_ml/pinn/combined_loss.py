
import torch
import torch.nn.functional as F


def compute_data_loss(predicted_temperature, target_temperature):
    """
    Calculate supervised MSE loss.

    Both predicted and target temperatures must use
    the same representation, preferably dimensionless T*.
    """
    return F.mse_loss(predicted_temperature, target_temperature)


def compute_combined_loss(
    data_loss,
    physics_loss,
    initial_condition_loss,
    boundary_condition_loss=None,
    lambda_data=1.0,
    lambda_physics=1.0,
    lambda_initial=1.0,
    lambda_boundary=1.0,
):
    """
    Combine weighted data, PDE, initial-condition and
    boundary-condition losses.

    Each loss component has an independently configurable
    weight. All weights default to 1.0.

    If boundary_condition_loss is not provided, it is
    treated as zero.
    """

    if boundary_condition_loss is None:
        boundary_condition_loss = torch.zeros_like(data_loss)

    total_loss = (
        lambda_data * data_loss
        + lambda_physics * physics_loss
        + lambda_initial * initial_condition_loss
        + lambda_boundary * boundary_condition_loss
    )

    return {
        "total_loss": total_loss,
        "data_loss": data_loss,
        "physics_loss": physics_loss,
        "initial_condition_loss": initial_condition_loss,
        "boundary_condition_loss": boundary_condition_loss,
    }
