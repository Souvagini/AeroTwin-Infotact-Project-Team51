from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"
EVAL = OUTPUT / "model_evaluation"
VIS = OUTPUT / "day5_visualizations"
VIS.mkdir(parents=True, exist_ok=True)

# 1. PINN training loss curves
history = pd.read_csv(EVAL / "training_history.csv")

plt.figure(figsize=(10, 6))
for column, label in [
    ("total_loss", "Total Loss"),
    ("physics_loss", "Physics Loss"),
    ("data_loss", "Data Loss"),
]:
    if column in history.columns:
        plt.plot(history["epoch"], history[column], label=label)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("PINN Training Loss Curves")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(VIS / "pinn_loss_plot.png", dpi=300)
plt.close()

# 2. Actual vs predicted temperature
comparison = pd.read_csv(EVAL / "model_prediction_comparison.csv")

plt.figure(figsize=(8, 8))
plt.scatter(
    comparison["actual_temperature_K"],
    comparison["week1_prediction_K"],
    alpha=0.5,
    label="Week 1"
)
plt.scatter(
    comparison["actual_temperature_K"],
    comparison["day4_combined_pinn_prediction_K"],
    alpha=0.5,
    label="Day 4 Combined PINN"
)
plt.scatter(
    comparison["actual_temperature_K"],
    comparison["day4_validation_pinn_prediction_K"],
    alpha=0.5,
    label="Day 4 Validation PINN"
)

minimum = comparison["actual_temperature_K"].min()
maximum = comparison["actual_temperature_K"].max()
plt.plot([minimum, maximum], [minimum, maximum], "k--", label="Ideal prediction")
plt.xlabel("Actual Temperature (K)")
plt.ylabel("Predicted Temperature (K)")
plt.title("Week 1 vs Week 2 Temperature Predictions")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(VIS / "prediction_comparison.png", dpi=300)
plt.close()

# 3. PDE residual statistics
residual_mean = -0.17556889284658245
residual_mae = 0.2428208928462271
residual_rmse = 0.2885585176959499
residual_max = 1.1797044277191162

labels = ["Absolute Mean", "MAE", "RMSE", "Maximum Absolute"]
values = [
    abs(residual_mean),
    residual_mae,
    residual_rmse,
    residual_max
]

plt.figure(figsize=(9, 6))
plt.bar(labels, values)
plt.ylabel("Dimensionless PDE Residual")
plt.title("PINN PDE Residual Statistics")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(VIS / "physics_residual_plot.png", dpi=300)
plt.close()

# 4. Temperature distribution
plt.figure(figsize=(10, 6))
plt.hist(
    comparison["actual_temperature_K"],
    bins=35,
    alpha=0.5,
    label="Actual Temperature"
)
plt.hist(
    comparison["week1_prediction_K"],
    bins=35,
    alpha=0.5,
    label="Week 1 Prediction"
)
plt.hist(
    comparison["day4_combined_pinn_prediction_K"],
    bins=35,
    alpha=0.5,
    label="Combined PINN Prediction"
)
plt.hist(
    comparison["day4_validation_pinn_prediction_K"],
    bins=35,
    alpha=0.5,
    label="Validation PINN Prediction"
)

plt.xlabel("Temperature (K)")
plt.ylabel("Frequency")
plt.title("Temperature Prediction Distributions")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(VIS / "temperature_distribution.png", dpi=300)
plt.close()

print("\nDAY 5 VISUALIZATIONS GENERATED")
for file in sorted(VIS.glob("*.png")):
    print(f"{file.name} - {file.stat().st_size:,} bytes")

