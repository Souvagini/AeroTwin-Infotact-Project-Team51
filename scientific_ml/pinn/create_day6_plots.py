from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

base = Path("scientific_ml/pinn/outputs/inverse_experiment")
out = Path("scientific_ml/pinn/outputs/day6_inverse_validation")

history = pd.read_csv(base / "training_history.csv")

# Conductivity convergence
plt.figure(figsize=(8, 5))
plt.plot(history["epoch"], history["thermal_conductivity"])
plt.axhline(11.0, linestyle="--", label="Reference: 11 W/(m·K)")
plt.xlabel("Epoch")
plt.ylabel("Thermal conductivity (W/(m·K))")
plt.title("Day 6 - Conductivity Parameter Updates")
plt.legend()
plt.tight_layout()
plt.savefig(out / "conductivity_stability.png", dpi=200)
plt.close()

# Loss convergence
plt.figure(figsize=(8, 5))
plt.plot(history["epoch"], history["total_loss"], label="Total")
plt.plot(history["epoch"], history["data_loss"], label="Data")
plt.plot(history["epoch"], history["physics_loss"], label="Physics")
plt.plot(history["epoch"], history["boundary_condition_loss"], label="Boundary")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Day 6 - Inverse PINN Loss Convergence")
plt.legend()
plt.tight_layout()
plt.savefig(out / "loss_convergence.png", dpi=200)
plt.close()

# Gradient monitoring
plt.figure(figsize=(8, 5))
plt.plot(history["epoch"], history["gradient_norm"], label="Gradient norm")
plt.plot(
    history["epoch"],
    history["conductivity_gradient"].abs(),
    label="Absolute conductivity gradient"
)
plt.xlabel("Epoch")
plt.ylabel("Gradient magnitude")
plt.title("Day 6 - Gradient Stability Monitoring")
plt.legend()
plt.tight_layout()
plt.savefig(out / "gradient_stability.png", dpi=200)
plt.close()

print("Generated Day 6 stability plots:")
for name in [
    "conductivity_stability.png",
    "loss_convergence.png",
    "gradient_stability.png"
]:
    print(out / name)
