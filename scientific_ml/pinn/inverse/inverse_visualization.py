"""Generate inverse PINN training and evaluation visualizations."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "inverse_experiment"
)


def generate_inverse_visualizations():
    history_path = OUTPUT_DIR / "training_history.csv"
    metrics_path = OUTPUT_DIR / "evaluation_metrics.json"
    predictions_path = OUTPUT_DIR / "sensor_predictions.csv"

    for path in (history_path, metrics_path, predictions_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    history = pd.read_csv(history_path)
    predictions = pd.read_csv(predictions_path)

    with metrics_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    required_history = {
        "epoch", "total_loss", "data_loss", "physics_loss",
        "initial_condition_loss", "boundary_condition_loss",
        "thermal_conductivity",
    }
    missing = required_history - set(history.columns)
    if missing:
        raise ValueError(f"Missing training columns: {sorted(missing)}")

    required_predictions = {
        "temperature", "predicted_temperature_kelvin"
    }
    missing = required_predictions - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")

    # 1. Conductivity estimate vs epoch
    plt.figure(figsize=(8, 5))
    plt.plot(
        history["epoch"],
        history["thermal_conductivity"],
        label="Estimated conductivity",
    )
    plt.axhline(
        metrics["reference_conductivity_W_per_mK"],
        linestyle="--",
        label="Reference conductivity",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Thermal conductivity (W/m.K)")
    plt.title("Inverse PINN: Conductivity Estimate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "conductivity_vs_epoch.png", dpi=300)
    plt.close()

    # 2. Total loss vs epoch
    plt.figure(figsize=(8, 5))
    plt.plot(history["epoch"], history["total_loss"])
    plt.xlabel("Epoch")
    plt.ylabel("Total loss")
    plt.title("Inverse PINN: Total Training Loss")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "total_loss_vs_epoch.png", dpi=300)
    plt.close()

    # 3. Individual loss components
    plt.figure(figsize=(9, 5))
    for column, label in [
        ("data_loss", "Data"),
        ("physics_loss", "Physics"),
        ("initial_condition_loss", "Initial condition"),
        ("boundary_condition_loss", "Boundary condition"),
    ]:
        plt.plot(history["epoch"], history[column], label=label)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Inverse PINN: Loss Components")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_components_vs_epoch.png", dpi=300)
    plt.close()

    # 4. Reference vs estimated conductivity
    reference = metrics["reference_conductivity_W_per_mK"]
    estimated = metrics["estimated_conductivity_W_per_mK"]

    plt.figure(figsize=(7, 5))
    plt.bar(["Reference", "Estimated"], [reference, estimated])
    plt.ylabel("Thermal conductivity (W/m.K)")
    plt.title("Reference vs Estimated Conductivity")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "reference_vs_estimated_conductivity.png",
        dpi=300,
    )
    plt.close()

    # 5. Predicted vs observed sensor temperatures
    observed = predictions["temperature"]
    predicted = predictions["predicted_temperature_kelvin"]

    lower = min(observed.min(), predicted.min())
    upper = max(observed.max(), predicted.max())

    plt.figure(figsize=(7, 6))
    plt.scatter(observed, predicted, alpha=0.75)
    plt.plot([lower, upper], [lower, upper], linestyle="--")
    plt.xlabel("Observed temperature (K)")
    plt.ylabel("Predicted temperature (K)")
    plt.title("Predicted vs Observed Sensor Temperatures")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "predicted_vs_observed_temperatures.png",
        dpi=300,
    )
    plt.close()

    print("\nGenerated 5 inverse PINN visualizations:")
    for filename in [
        "conductivity_vs_epoch.png",
        "total_loss_vs_epoch.png",
        "loss_components_vs_epoch.png",
        "reference_vs_estimated_conductivity.png",
        "predicted_vs_observed_temperatures.png",
    ]:
        print(OUTPUT_DIR / filename)


if __name__ == "__main__":
    generate_inverse_visualizations()

