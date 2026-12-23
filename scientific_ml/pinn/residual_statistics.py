import torch


def calculate_residual_statistics(residuals):
    """
    Calculate statistical measures of PDE residual values.

    The supplied residuals must be the actual pointwise
    PDE residuals, not an already-reduced scalar loss.

    Statistics retain the units and scaling of the
    supplied residual values.
    """

    if not isinstance(residuals, torch.Tensor):
        residuals = torch.as_tensor(
            residuals,
            dtype=torch.float32,
        )

    residuals = residuals.detach().to(dtype=torch.float64)

    if residuals.numel() == 0:
        raise ValueError("PDE residuals cannot be empty.")

    residuals = residuals.reshape(-1)

    if not torch.isfinite(residuals).all():
        raise ValueError("PDE residuals contain non-finite values.")

    absolute_residuals = torch.abs(residuals)

    statistics = {
        "residual_count": int(residuals.numel()),
        "residual_mean": residuals.mean().item(),
        "residual_std": residuals.std(unbiased=False).item(),
        "residual_mae": absolute_residuals.mean().item(),
        "residual_rmse": torch.sqrt(
            torch.mean(residuals ** 2)
        ).item(),
        "residual_max_absolute": absolute_residuals.max().item(),
    }

    return statistics
