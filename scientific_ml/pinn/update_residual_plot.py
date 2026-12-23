from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

base = Path("scientific_ml/pinn/outputs")
source = base / "model_evaluation" / "pde_residual_statistics.csv"
output = base / "day5_visualizations" / "physics_residual_plot.png"

df = pd.read_csv(source)
row = df.iloc[0]

labels = [
    "Mean",
    "Standard Deviation",
    "MAE",
    "RMSE",
    "Maximum Absolute"
]

values = [
    row["residual_mean"],
    row["residual_std"],
    row["residual_mae"],
    row["residual_rmse"],
    row["residual_max_absolute"]
]

plt.figure(figsize=(10, 6))
plt.bar(labels, values)
plt.axhline(0, linewidth=0.8)
plt.ylabel("Dimensionless PDE Residual")
plt.title("PINN PDE Residual Statistics")
plt.xticks(rotation=15)
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(output, dpi=300)
plt.close()

print("Residual statistics plot updated from actual evaluation CSV.")
print(df.to_string(index=False))
