"""
Day 5 inverse PINN experiment runner.
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scientific_ml.pinn.collocation import generate_collocation_points
from scientific_ml.pinn.boundary_points import generate_boundary_points
from scientific_ml.pinn.inverse.model import InversePINNModel
from scientific_ml.pinn.inverse.parameters import InverseThermalParameters
from scientific_ml.pinn.inverse.sensor_data import (
    generate_mock_sensor_data,
    save_sensor_data,
)
from scientific_ml.pinn.inverse.training import train_inverse_pinn


OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "inverse_experiment"
)

REFERENCE_CONDUCTIVITY = 11.0
INITIAL_CONDUCTIVITY = 7.0
N_COLLOCATION = 1000
N_INITIAL = 200
N_BOUNDARY = 200
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_sensor_tensors(dataframe, device):
    coordinates = torch.tensor(
        dataframe[["x", "y", "z", "t"]].to_numpy(),
        dtype=torch.float32,
        device=device,
    )

    temperatures = torch.tensor(
        dataframe["temperature_normalized"].to_numpy(),
        dtype=torch.float32,
        device=device,
    ).reshape(-1, 1)

    return coordinates, temperatures


def prepare_physics_data(device):
    dataframe = generate_collocation_points(
        n_points=N_COLLOCATION,
        seed=SEED,
    )

    coordinates = torch.tensor(
        dataframe[["x", "y", "z", "t"]].to_numpy(),
        dtype=torch.float32,
        device=device,
    )

    initial = coordinates[:N_INITIAL].clone()
    initial[:, 3] = 0.0

    boundaries = generate_boundary_points(
        n_points=N_BOUNDARY,
        seed=SEED,
    )

    boundaries = {
        name: (points.to(device), normals.to(device))
        for name, (points, normals) in boundaries.items()
    }

    return coordinates, initial, boundaries


def run_experiment(epochs=300, adaptive_sampling=True):
    if epochs <= 0:
        raise ValueError("epochs must be positive.")

    set_seed()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nAEROTWIN INVERSE PINN EXPERIMENT")
    print("Device:", device)
    print("Reference conductivity:", REFERENCE_CONDUCTIVITY)
    print("Initial conductivity:", INITIAL_CONDUCTIVITY)
    print("Epochs:", epochs)

    sensor_data = generate_mock_sensor_data(
        reference_conductivity=REFERENCE_CONDUCTIVITY,
        noise_std_kelvin=0.0,
        seed=SEED,
    )

    sensor_csv = save_sensor_data(
        sensor_data,
        OUTPUT_DIR / "sensor_observations.csv",
    )

    sensor_coordinates, sensor_temperatures = (
        prepare_sensor_tensors(sensor_data, device)
    )

    collocation, initial, boundaries = prepare_physics_data(device)

    model = InversePINNModel(
        thermal_parameters=InverseThermalParameters(
            initial_conductivity=INITIAL_CONDUCTIVITY,
        )
    ).to(device)

    result = train_inverse_pinn(
        model=model,
        sensor_coordinates=sensor_coordinates,
        sensor_temperature_normalized=sensor_temperatures,
        collocation_coordinates=collocation,
        initial_coordinates=initial,
        boundary_data=boundaries,
        epochs=epochs,
        learning_rate=1e-4,
        early_stopping_patience=max(epochs, 10),
        adaptive_sampling_enabled=adaptive_sampling,
        adaptive_resampling_interval=50,
        adaptive_new_points=250,
        adaptive_candidates=2000,
        seed=SEED,
    )

    model = result["model"]
    history = result["history"]

    history_frame = pd.DataFrame(history)
    history_frame.insert(
        0, "epoch", np.arange(1, len(history_frame) + 1)
    )

    history_path = OUTPUT_DIR / "training_history.csv"
    history_frame.to_csv(history_path, index=False)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "reference_conductivity": REFERENCE_CONDUCTIVITY,
        "initial_conductivity": INITIAL_CONDUCTIVITY,
        "estimated_conductivity": (
            model.thermal_conductivity.detach().item()
        ),
        "estimated_diffusivity": (
            model.thermal_diffusivity.detach().item()
        ),
        "estimated_diffusivity_ratio": (
            model.diffusivity_ratio.detach().item()
        ),
        "epochs_completed": len(history_frame),
        "best_epoch": result["best_epoch"],
        "best_loss": result["best_loss"],
        "training_history": history,
    }

    checkpoint_path = OUTPUT_DIR / "best_inverse_model.pth"
    torch.save(checkpoint, checkpoint_path)

    print("\nEXPERIMENT SAVED")
    print("Sensor CSV:", sensor_csv)
    print("History:", history_path)
    print("Checkpoint:", checkpoint_path)
    print("Estimated conductivity:", checkpoint["estimated_conductivity"])
    print("Reference conductivity:", REFERENCE_CONDUCTIVITY)

    return {
        **result,
        "sensor_data": sensor_data,
        "history_frame": history_frame,
        "output_dir": OUTPUT_DIR,
        "checkpoint_path": checkpoint_path,
    }


if __name__ == "__main__":
    run_experiment()
