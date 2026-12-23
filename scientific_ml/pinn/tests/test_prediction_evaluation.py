import pytest
import torch
import torch.nn as nn

from scientific_ml.pinn.prediction_evaluation import evaluate_predictions


class DummyTemperatureModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, coordinates):
        return torch.zeros(
            (coordinates.shape[0], 1),
            device=coordinates.device,
        ) + self.bias


def test_prediction_metrics():

    model = DummyTemperatureModel()

    coordinates = torch.rand(10, 4)

    actual = torch.full((10, 1), 300.0)

    results = evaluate_predictions(
        model,
        coordinates,
        actual,
        temperature_scale=900.0,
        temperature_reference=300.0,
    )

    assert results["evaluation_samples"] == 10
    assert results["mae_kelvin"] == pytest.approx(0.0)
    assert results["mse_kelvin_squared"] == pytest.approx(0.0)
    assert results["rmse_kelvin"] == pytest.approx(0.0)
    assert results["r2"] != results["r2"]  # Undefined for constant targets
    assert results["all_predictions_finite"]


def test_non_finite_coordinates_rejected():

    model = DummyTemperatureModel()

    coordinates = torch.rand(10, 4)
    coordinates[0, 0] = float("nan")

    actual = torch.full((10, 1), 300.0)

    with pytest.raises(ValueError):

        evaluate_predictions(
            model,
            coordinates,
            actual,
            900.0,
            300.0,
        )


def test_invalid_temperature_scale_rejected():

    model = DummyTemperatureModel()

    with pytest.raises(ValueError):

        evaluate_predictions(
            model,
            torch.rand(10, 4),
            torch.full((10, 1), 300.0),
            0.0,
            300.0,
        )
