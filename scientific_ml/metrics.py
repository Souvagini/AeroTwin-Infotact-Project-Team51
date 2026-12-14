
import numpy as np


def calculate_metrics(actual, predicted):
    """
    Calculate regression metrics for temperature prediction.

    MAE  : Kelvin
    MSE  : Kelvin squared
    RMSE : Kelvin
    R2   : Dimensionless
    """

    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    predicted = np.asarray(
        predicted, dtype=np.float64
    ).reshape(-1)

    if actual.shape != predicted.shape:
        raise ValueError(
            "Actual and predicted values must have the same shape."
        )

    if actual.size == 0:
        raise ValueError("Evaluation arrays cannot be empty.")

    if not np.isfinite(actual).all():
        raise ValueError("Actual values contain non-finite numbers.")

    if not np.isfinite(predicted).all():
        raise ValueError(
            "Predicted values contain non-finite numbers."
        )

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)

    r2 = (
        1 - (ss_res / ss_tot)
        if ss_tot > 0
        else float("nan")
    )

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "R2": float(r2)
    }
