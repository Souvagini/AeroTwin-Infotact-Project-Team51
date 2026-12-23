import numpy as np
import torch


def evaluate_predictions(
    model,
    coordinates,
    actual_temperature,
    temperature_scale,
    temperature_reference,
):
    """
    Evaluate PINN temperature predictions against
    independent reference observations.

    Predictions and targets are evaluated in Kelvin.
    """

    if temperature_scale <= 0:
        raise ValueError("Temperature scale must be positive.")

    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError("Coordinates must have shape (N, 4).")

    if coordinates.shape[0] == 0:
        raise ValueError("Evaluation coordinates cannot be empty.")

    if actual_temperature.ndim == 1:
        actual_temperature = actual_temperature.reshape(-1, 1)

    if actual_temperature.shape != (coordinates.shape[0], 1):
        raise ValueError("Actual temperatures must have shape (N, 1).")

    if not torch.isfinite(coordinates).all():
        raise ValueError("Coordinates contain non-finite values.")

    if not torch.isfinite(actual_temperature).all():
        raise ValueError("Actual temperatures contain non-finite values.")

    model.eval()

    device = next(model.parameters()).device

    coordinates = coordinates.to(device)
    actual_temperature = actual_temperature.to(device)

    with torch.no_grad():

        predicted_star = model(coordinates)

        predicted_kelvin = (
            predicted_star * temperature_scale
            + temperature_reference
        )

    if not torch.isfinite(predicted_kelvin).all():
        raise RuntimeError("Model predictions contain non-finite values.")

    errors = predicted_kelvin - actual_temperature

    mae = torch.mean(torch.abs(errors)).item()
    mse = torch.mean(errors ** 2).item()
    rmse = float(np.sqrt(mse))

    target_mean = torch.mean(actual_temperature)

    total_sum_squares = torch.sum(
        (actual_temperature - target_mean) ** 2
    )

    residual_sum_squares = torch.sum(errors ** 2)

    if total_sum_squares.item() == 0:
        r2 = float("nan")
    else:
        r2 = (
            1.0 - residual_sum_squares / total_sum_squares
        ).item()

    return {
        "evaluation_samples": int(coordinates.shape[0]),
        "mae_kelvin": mae,
        "mse_kelvin_squared": mse,
        "rmse_kelvin": rmse,
        "r2": r2,
        "prediction_min_kelvin": predicted_kelvin.min().item(),
        "prediction_max_kelvin": predicted_kelvin.max().item(),
        "actual_min_kelvin": actual_temperature.min().item(),
        "actual_max_kelvin": actual_temperature.max().item(),
        "all_predictions_finite": True,
    }
