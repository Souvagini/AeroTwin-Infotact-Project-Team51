import json
from pathlib import Path

import numpy as np
import pandas as pd

base = Path("scientific_ml/pinn/outputs/inverse_experiment")
out = Path("scientific_ml/pinn/outputs/day6_inverse_validation")
out.mkdir(parents=True, exist_ok=True)

history = pd.read_csv(base / "training_history.csv")
metrics = json.loads((base / "evaluation_metrics.json").read_text())
predictions = pd.read_csv(base / "sensor_predictions.csv")

# 1. Dashboard export
dashboard = predictions[
    ["x", "y", "z", "t", "predicted_temperature_kelvin"]
].copy()

dashboard.columns = [
    "x", "y", "z", "t", "predicted_temperature"
]

dashboard.to_csv(
    out / "dashboard_temperature_predictions.csv",
    index=False
)

# 2. Stability analysis
k = history["thermal_conductivity"]
loss = history["total_loss"]
gradient = history["gradient_norm"]

summary = {
    "epochs_completed": int(len(history)),
    "first_total_loss": float(loss.iloc[0]),
    "last_total_loss": float(loss.iloc[-1]),
    "loss_reduction_percent": float(
        (loss.iloc[0] - loss.iloc[-1]) / loss.iloc[0] * 100
    ),
    "initial_conductivity": float(k.iloc[0]),
    "final_conductivity": float(k.iloc[-1]),
    "conductivity_change": float(k.iloc[-1] - k.iloc[0]),
    "minimum_conductivity": float(k.min()),
    "maximum_conductivity": float(k.max()),
    "mean_gradient_norm": float(gradient.mean()),
    "maximum_gradient_norm": float(gradient.max()),
    "minimum_gradient_norm": float(gradient.min()),
    "mean_absolute_conductivity_gradient": float(
        history["conductivity_gradient"].abs().mean()
    ),
    "learning_rate_initial": float(history["learning_rate"].iloc[0]),
    "learning_rate_final": float(history["learning_rate"].iloc[-1]),
    "collocation_points_initial": int(
        history["collocation_points"].iloc[0]
    ),
    "collocation_points_final": int(
        history["collocation_points"].iloc[-1]
    ),
    "reference_conductivity": metrics[
        "reference_conductivity_W_per_mK"
    ],
    "estimated_conductivity": metrics[
        "estimated_conductivity_W_per_mK"
    ],
    "conductivity_relative_error_percent": metrics[
        "conductivity_relative_error_percent"
    ],
    "sensor_mae_kelvin": metrics["sensor_mae_kelvin"],
    "sensor_rmse_kelvin": metrics["sensor_rmse_kelvin"],
    "interpretation": (
        "Numerical training completed, but the current experiment "
        "does not establish reliable physical parameter recovery."
    ),
}

(out / "stability_summary.json").write_text(
    json.dumps(summary, indent=4)
)

pd.DataFrame([
    {"metric": key, "value": value}
    for key, value in summary.items()
]).to_csv(out / "stability_summary.csv", index=False)

print("DAY 6 OUTPUTS CREATED")
print("Dashboard rows:", len(dashboard))
print("Dashboard columns:", list(dashboard.columns))
print("Stability summary:", out / "stability_summary.json")
print("Dashboard CSV:", out / "dashboard_temperature_predictions.csv")
print("Loss reduction: {:.2f}%".format(summary["loss_reduction_percent"]))
print("Conductivity relative error: {:.2f}%".format(
    summary["conductivity_relative_error_percent"]
))
