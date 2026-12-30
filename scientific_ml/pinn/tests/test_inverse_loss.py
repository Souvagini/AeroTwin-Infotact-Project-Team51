import pytest
import torch
import torch.nn as nn

from scientific_ml.pinn.inverse.model import InversePINNModel
from scientific_ml.pinn.inverse.inverse_loss import (
    compute_sensor_data_loss,
    compute_inverse_combined_loss,
    create_inverse_optimizer,
)


class DummyThermalParameters(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_thermal_conductivity = nn.Parameter(torch.tensor(0.0))


class DummyInverseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))
        self.thermal_parameters = DummyThermalParameters()

    def predict_temperature(self, coordinates):
        return self.weight * coordinates.sum(dim=1, keepdim=True)


def test_sensor_data_loss_returns_finite_value():
    model = DummyInverseModel()
    coordinates = torch.rand(8, 4)
    targets = torch.rand(8, 1)

    loss = compute_sensor_data_loss(model, coordinates, targets)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_sensor_data_loss_supports_one_dimensional_targets():
    model = DummyInverseModel()
    coordinates = torch.rand(8, 4)
    targets = torch.rand(8)

    loss = compute_sensor_data_loss(model, coordinates, targets)

    assert torch.isfinite(loss)


def test_sensor_data_loss_rejects_invalid_coordinate_shape():
    model = DummyInverseModel()

    with pytest.raises(ValueError):
        compute_sensor_data_loss(
            model,
            torch.rand(8, 3),
            torch.rand(8, 1),
        )


def test_sensor_data_loss_rejects_non_finite_targets():
    model = DummyInverseModel()
    coordinates = torch.rand(8, 4)
    targets = torch.rand(8, 1)
    targets[0] = float("nan")

    with pytest.raises(ValueError):
        compute_sensor_data_loss(model, coordinates, targets)


def test_combined_inverse_loss_returns_all_components(monkeypatch):
    import scientific_ml.pinn.inverse.inverse_loss as inverse_loss

    model = DummyInverseModel()
    coordinates = torch.rand(8, 4)
    targets = torch.rand(8, 1)

    boundary_data = {
        "gas": (coordinates, coordinates),
        "coolant": (coordinates, coordinates),
        "root": (coordinates, coordinates),
        "tip": (coordinates, coordinates),
    }

    monkeypatch.setattr(
        inverse_loss,
        "compute_inverse_pde_loss",
        lambda model, coords, params: model.weight.square(),
    )
    monkeypatch.setattr(
        inverse_loss,
        "compute_initial_condition_loss",
        lambda model, coords: model.weight.square(),
    )
    import scientific_ml.pinn.boundary_loss as boundary_loss_module

    monkeypatch.setattr(
        boundary_loss_module,
        "compute_inverse_boundary_condition_loss",
        lambda **kwargs: {
            "boundary_condition_loss": model.weight.square(),
            "Bi_g": torch.tensor(1.0),
            "Bi_c": torch.tensor(0.5),
        },
    )

    losses = compute_inverse_combined_loss(
        model=model,
        sensor_coordinates=coordinates,
        sensor_temperature_normalized=targets,
        collocation_coordinates=coordinates,
        initial_coordinates=coordinates,
        boundary_data=boundary_data,
    )

    for key in (
        "total_loss",
        "data_loss",
        "physics_loss",
        "initial_condition_loss",
        "boundary_condition_loss",
        "Bi_g",
        "Bi_c",
    ):
        assert key in losses

    assert torch.isfinite(losses["total_loss"])


def test_combined_inverse_loss_rejects_missing_boundary_data():
    model = DummyInverseModel()
    coordinates = torch.rand(8, 4)

    with pytest.raises(ValueError):
        compute_inverse_combined_loss(
            model=model,
            sensor_coordinates=coordinates,
            sensor_temperature_normalized=torch.rand(8, 1),
            collocation_coordinates=coordinates,
            initial_coordinates=coordinates,
            boundary_data={"gas": (coordinates, coordinates)},
        )


def test_optimizer_includes_network_and_conductivity_parameters():
    model = InversePINNModel()
    optimizer = create_inverse_optimizer(model, learning_rate=1e-4)

    optimized_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    assert id(model.thermal_parameters.log_thermal_conductivity) in optimized_ids

    for parameter in model.temperature_model.parameters():
        if parameter.requires_grad:
            assert id(parameter) in optimized_ids


def test_optimizer_rejects_non_positive_learning_rate():
    model = DummyInverseModel()

    with pytest.raises(ValueError):
        create_inverse_optimizer(model, learning_rate=0)


