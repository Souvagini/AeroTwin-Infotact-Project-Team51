"""
Evaluation utilities for the AeroTwin inverse PINN.

Evaluates recovered thermal properties and sensor temperature
predictions against the synthetic reference observations.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scientific_ml.pinn import config
from scientific_ml.pinn.inverse.model import InversePINNModel
from scientific_ml.pinn.inverse.sensor_data import load_sensor_data


DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "inverse_experiment"
)


def evaluate_inverse_model(
    checkpoint_path=None,
    sensor_csv_path=None,
    output_dir=None,
):
    """Evaluate an inverse PINN checkpoint and save its metrics."""

    output_dir = Path(output_dir or DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(
        checkpoint_path or output_dir / "best_inverse_model.pth"
    )

    sensor_csv_path = Path(
        sensor_csv_path or output_dir / "sensor_observations.csv"
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if not sensor_csv_path.is_file():
        raise FileNotFoundError(
            f"Sensor CSV not found: {sensor_csv_path}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint does not contain model_state_dict.")

    model = InversePINNModel().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    model.validate_current_parameters()

    sensor_data = load_sensor_data(sensor_csv_path)

    coordinates = torch.tensor(
        sensor_data[["x", "y", "z", "t"]].to_numpy(),
        dtype=torch.float32,
        device=device,
    )

    with torch.no_grad():
        predicted_star = model.predict_temperature(coordinates)

    predicted_star = predicted_star.detach().cpu().numpy().reshape(-1)

    observed_kelvin = sensor_data["temperature"].to_numpy(dtype=float)

    predicted_kelvin = (
        config.T_REFERENCE
        + config.TEMPERATURE_SCALE * predicted_star
    )

    if not np.all(np.isfinite(predicted_kelvin)):
        raise ValueError("Predicted temperatures contain non-finite values.")

    residuals = predicted_kelvin - observed_kelvin

    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    estimated_k = float(model.thermal_conductivity.detach().item())
    reference_k = float(checkpoint["reference_conductivity"])

    absolute_error = abs(estimated_k - reference_k)
    relative_error = absolute_error / reference_k * 100.0

    estimated_alpha = float(
        model.thermal_diffusivity.detach().item()
    )

    estimated_ratio = float(
        model.diffusivity_ratio.detach().item()
    )

    predictions = sensor_data.copy()
    predictions["predicted_temperature_kelvin"] = predicted_kelvin
    predictions["temperature_error_kelvin"] = residuals
    predictions["absolute_error_kelvin"] = np.abs(residuals)

    predictions_path = output_dir / "sensor_predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    metrics = {
        "device": str(device),
        "reference_conductivity_W_per_mK": reference_k,
        "estimated_conductivity_W_per_mK": estimated_k,
        "conductivity_absolute_error_W_per_mK": absolute_error,
        "conductivity_relative_error_percent": relative_error,
        "estimated_thermal_diffusivity_m2_per_s": estimated_alpha,
        "estimated_diffusivity_ratio": estimated_ratio,
        "sensor_count": int(len(sensor_data)),
        "sensor_mae_kelvin": mae,
        "sensor_rmse_kelvin": rmse,
        "mean_observed_temperature_kelvin": float(
            np.mean(observed_kelvin)
        ),
        "mean_predicted_temperature_kelvin": float(
            np.mean(predicted_kelvin)
        ),
        "checkpoint": str(checkpoint_path),
    }

    metrics_path = output_dir / "evaluation_metrics.json"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    metrics_frame = pd.DataFrame(
        [{"metric": key, "value": value}
         for key, value in metrics.items()]
    )

    metrics_csv_path = output_dir / "evaluation_metrics.csv"
    metrics_frame.to_csv(metrics_csv_path, index=False)

    print("\nINVERSE PINN EVALUATION")
    print("-----------------------")
    print(f"Reference conductivity : {reference_k:.6f} W/m.K")
    print(f"Estimated conductivity : {estimated_k:.6f} W/m.K")
    print(f"Absolute error         : {absolute_error:.6f} W/m.K")
    print(f"Relative error         : {relative_error:.4f}%")
    print(f"Thermal diffusivity    : {estimated_alpha:.8e} m2/s")
    print(f"Diffusivity ratio      : {estimated_ratio:.6f}")
    print(f"Sensor MAE             : {mae:.6f} K")
    print(f"Sensor RMSE            : {rmse:.6f} K")
    print(f"Sensor observations    : {len(sensor_data)}")

    print("\nEvaluation files saved:")
    print(metrics_path)
    print(metrics_csv_path)
    print(predictions_path)

    return {
        "metrics": metrics,
        "predictions": predictions,
        "metrics_path": metrics_path,
        "metrics_csv_path": metrics_csv_path,
        "predictions_path": predictions_path,
    }


if __name__ == "__main__":
    evaluate_inverse_model()
