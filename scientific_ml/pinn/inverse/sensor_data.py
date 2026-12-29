"""
Synthetic sensor observations for the AeroTwin inverse PINN.

The data are generated from a manufactured analytical benchmark field.
They are not measured data or a validated gas-turbine blade simulation.

Coordinates and time are dimensionless and lie in [0, 1].
Temperature is stored in Kelvin; temperature_normalized stores T*.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scientific_ml.pinn import config


REQUIRED_COLUMNS = [
    "x", "y", "z", "t", "temperature", "sensor_id"
]

DEFAULT_SENSOR_LOCATIONS = np.array([
    [0.10, 0.20, 0.20],
    [0.20, 0.70, 0.30],
    [0.35, 0.30, 0.70],
    [0.45, 0.80, 0.80],
    [0.60, 0.20, 0.60],
    [0.70, 0.60, 0.20],
    [0.80, 0.40, 0.50],
    [0.90, 0.80, 0.40],
], dtype=float)


def normalize_temperature(temperature_kelvin):
    """Convert Kelvin observations to the PINN dimensionless T* scale."""
    values = np.asarray(temperature_kelvin, dtype=float)

    if not np.all(np.isfinite(values)):
        raise ValueError("Temperature values must be finite.")

    return (values - config.T_REFERENCE) / config.TEMPERATURE_SCALE


def _reference_temperature(points, reference_conductivity):
    """
    Evaluate a manufactured smooth transient temperature benchmark.

    The field starts uniformly at T_REFERENCE. Its time response depends
    on the thermal diffusivity relative to the project's reference value.
    This is a controlled benchmark, not the project's full mixed-boundary
    blade solution.
    """
    if reference_conductivity <= 0:
        raise ValueError("Reference conductivity must be positive.")

    reference_alpha = (
        reference_conductivity
        / (config.DENSITY * config.SPECIFIC_HEAT)
    )
    diffusivity_ratio = reference_alpha / config.THERMAL_DIFFUSIVITY

    x, y, z, t = points.T

    spatial_profile = (
        0.2
        + 0.8
        * np.exp(-2.0 * x)
        * np.cos(np.pi * y / 2.0)
        * np.cos(np.pi * z / 2.0)
    )

    temperature_star = (
        0.35
        * (1.0 - np.exp(-4.0 * diffusivity_ratio * t))
        * spatial_profile
    )

    return (
        config.T_REFERENCE
        + config.TEMPERATURE_SCALE * temperature_star
    )


def generate_mock_sensor_data(
    sensor_locations=None,
    observation_times=None,
    reference_conductivity=None,
    noise_std_kelvin=0.0,
    seed=42,
):
    """
    Generate synthetic temperature observations for multiple sensors.

    Sensor locations must have shape (number_of_sensors, 3).
    Observation times and coordinates must lie in [0, 1].
    """
    if sensor_locations is None:
        sensor_locations = DEFAULT_SENSOR_LOCATIONS

    if observation_times is None:
        observation_times = np.linspace(0.0, 1.0, 6)

    if reference_conductivity is None:
        reference_conductivity = config.THERMAL_CONDUCTIVITY

    locations = np.asarray(sensor_locations, dtype=float)
    times = np.asarray(observation_times, dtype=float)

    if locations.ndim != 2 or locations.shape[1] != 3:
        raise ValueError("sensor_locations must have shape (N, 3).")

    if len(locations) == 0:
        raise ValueError("At least one sensor location is required.")

    if times.ndim != 1 or len(times) == 0:
        raise ValueError("observation_times must be a non-empty 1D array.")

    if not np.all(np.isfinite(locations)) or not np.all(np.isfinite(times)):
        raise ValueError("Coordinates and times must be finite.")

    if np.any((locations < 0.0) | (locations > 1.0)):
        raise ValueError("Sensor coordinates must lie in [0, 1].")

    if np.any((times < 0.0) | (times > 1.0)):
        raise ValueError("Observation times must lie in [0, 1].")

    if noise_std_kelvin < 0:
        raise ValueError("noise_std_kelvin cannot be negative.")

    if reference_conductivity <= 0:
        raise ValueError("Reference conductivity must be positive.")

    rows = []

    rng = np.random.default_rng(seed)

    for sensor_index, location in enumerate(locations):
        for time_value in times:
            point = np.array(
                [[location[0], location[1], location[2], time_value]]
            )

            temperature = float(
                _reference_temperature(point, reference_conductivity)[0]
            )

            if noise_std_kelvin > 0:
                temperature += float(rng.normal(0.0, noise_std_kelvin))

            rows.append({
                "x": location[0],
                "y": location[1],
                "z": location[2],
                "t": time_value,
                "temperature": temperature,
                "sensor_id": f"S{sensor_index + 1:02d}",
            })

    data = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    data["temperature_normalized"] = normalize_temperature(
        data["temperature"].to_numpy()
    )

    return data


def save_sensor_data(data, output_path):
    """Validate and save sensor observations to CSV."""
    validate_sensor_data(data)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)

    return output_path


def load_sensor_data(csv_path):
    """Load and validate sensor observations from CSV."""
    data = pd.read_csv(csv_path)
    validate_sensor_data(data)

    data["temperature_normalized"] = normalize_temperature(
        data["temperature"].to_numpy()
    )

    return data


def validate_sensor_data(data):
    """Raise ValueError when sensor observations are invalid."""
    missing_columns = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("Sensor dataset cannot be empty.")

    if data[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Sensor dataset contains missing values.")

    numeric_columns = ["x", "y", "z", "t", "temperature"]

    try:
        numeric_values = data[numeric_columns].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Sensor measurements must be numeric.") from exc

    if not np.all(np.isfinite(numeric_values)):
        raise ValueError("Sensor measurements must be finite.")

    coordinates_and_time = data[["x", "y", "z", "t"]].to_numpy(dtype=float)

    if np.any(
        (coordinates_and_time < 0.0)
        | (coordinates_and_time > 1.0)
    ):
        raise ValueError("Coordinates and time must lie in [0, 1].")

    if np.any(data["temperature"].to_numpy(dtype=float) < 0.0):
        raise ValueError("Temperature cannot be below 0 Kelvin.")

    if data["sensor_id"].astype(str).str.strip().eq("").any():
        raise ValueError("sensor_id cannot be empty.")

    return True
