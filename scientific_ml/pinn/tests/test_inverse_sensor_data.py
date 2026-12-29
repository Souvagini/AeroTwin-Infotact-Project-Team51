import numpy as np
import pandas as pd
import pytest

from scientific_ml.pinn.inverse.sensor_data import (
    generate_mock_sensor_data,
    normalize_temperature,
    save_sensor_data,
    load_sensor_data,
    validate_sensor_data,
)


def test_default_sensor_data_generation():
    data = generate_mock_sensor_data()

    assert len(data) == 48
    assert data["sensor_id"].nunique() == 8
    assert data["temperature"].notna().all()


def test_uniform_initial_condition():
    data = generate_mock_sensor_data()
    initial = data[data["t"] == 0.0]

    assert len(initial) == 8
    assert np.allclose(initial["temperature"], 300.0)
    assert np.allclose(initial["temperature_normalized"], 0.0)


def test_temperature_normalization():
    result = normalize_temperature(np.array([300.0, 750.0, 1200.0]))

    assert np.allclose(result, [0.0, 0.5, 1.0])


def test_reproducible_noise():
    first = generate_mock_sensor_data(noise_std_kelvin=1.0, seed=42)
    second = generate_mock_sensor_data(noise_std_kelvin=1.0, seed=42)

    assert np.allclose(first["temperature"], second["temperature"])


def test_csv_round_trip(tmp_path):
    data = generate_mock_sensor_data()
    path = tmp_path / "sensor_data.csv"

    save_sensor_data(data, path)
    loaded = load_sensor_data(path)

    assert len(loaded) == len(data)
    assert np.allclose(
        loaded["temperature"],
        data["temperature"]
    )
    assert np.allclose(
        loaded["temperature_normalized"],
        data["temperature_normalized"]
    )


def test_invalid_sensor_coordinates():
    with pytest.raises(ValueError):
        generate_mock_sensor_data(
            sensor_locations=[[1.5, 0.2, 0.3]]
        )


def test_invalid_observation_times():
    with pytest.raises(ValueError):
        generate_mock_sensor_data(observation_times=[-0.1, 0.5])


def test_missing_values_rejected():
    data = generate_mock_sensor_data()
    data.loc[0, "temperature"] = np.nan

    with pytest.raises(ValueError):
        validate_sensor_data(data)


def test_missing_required_column_rejected():
    data = generate_mock_sensor_data()
    data = data.drop(columns=["sensor_id"])

    with pytest.raises(ValueError):
        validate_sensor_data(data)


def test_invalid_temperature_rejected():
    data = generate_mock_sensor_data()
    data.loc[0, "temperature"] = -10.0

    with pytest.raises(ValueError):
        validate_sensor_data(data)


def test_non_finite_measurements_rejected():
    data = generate_mock_sensor_data()
    data.loc[0, "x"] = np.inf

    with pytest.raises(ValueError):
        validate_sensor_data(data)
