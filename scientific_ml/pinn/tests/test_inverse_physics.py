import math

import pytest
import torch
import torch.nn as nn

from scientific_ml.pinn.physics_loss import compute_pde_residual
from scientific_ml.pinn.inverse.parameters import (
    InverseThermalParameters,
)
from scientific_ml.pinn.inverse.physics import (
    compute_inverse_pde_residual,
    compute_inverse_pde_loss,
)


class AnalyticalTemperatureModel(nn.Module):
    """
    T* = x***2 + y***2 + z***2 + 8t*

    Therefore:
        T_t* = 8
        T_xx* + T_yy* + T_zz* = 6

    At beta = 1, residual = 2.
    """

    def predict_temperature(self, coordinates):
        x = coordinates[:, 0:1]
        y = coordinates[:, 1:2]
        z = coordinates[:, 2:3]
        t = coordinates[:, 3:4]

        return x**2 + y**2 + z**2 + 8.0 * t


def create_test_coordinates():
    return torch.tensor(
        [
            [0.2, 0.3, 0.4, 0.1],
            [0.5, 0.6, 0.7, 0.2],
            [0.1, 0.8, 0.9, 0.3],
        ],
        dtype=torch.float32,
    )


def test_inverse_residual_matches_forward_at_reference_diffusivity():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()
    thermal_parameters = InverseThermalParameters()

    inverse_residual = compute_inverse_pde_residual(
        model,
        coordinates,
        thermal_parameters,
    )

    forward_residual = compute_pde_residual(
        model,
        coordinates,
    )

    assert torch.allclose(
        thermal_parameters.diffusivity_ratio.detach(),
        torch.tensor(1.0),
        atol=1e-5,
    )

    assert torch.allclose(
        inverse_residual,
        forward_residual,
        atol=1e-5,
    )


def test_inverse_residual_matches_analytical_value():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()
    thermal_parameters = InverseThermalParameters()

    residual = compute_inverse_pde_residual(
        model,
        coordinates,
        thermal_parameters,
    )

    expected = torch.full((3, 1), 2.0)

    assert torch.allclose(
        residual,
        expected,
        atol=1e-5,
    )


def test_inverse_residual_changes_with_conductivity():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()
    thermal_parameters = InverseThermalParameters()

    initial_residual = compute_inverse_pde_residual(
        model,
        coordinates,
        thermal_parameters,
    )

    with torch.no_grad():
        thermal_parameters.log_thermal_conductivity.add_(
            math.log(2.0)
        )

    updated_residual = compute_inverse_pde_residual(
        model,
        coordinates,
        thermal_parameters,
    )

    assert not torch.allclose(
        initial_residual,
        updated_residual,
    )

    assert torch.allclose(
        updated_residual,
        torch.full((3, 1), -4.0),
        atol=1e-4,
    )


def test_inverse_pde_loss_is_finite_and_scalar():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()
    thermal_parameters = InverseThermalParameters()

    loss = compute_inverse_pde_loss(
        model,
        coordinates,
        thermal_parameters,
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0


def test_inverse_pde_loss_propagates_gradient_to_conductivity():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()
    thermal_parameters = InverseThermalParameters()

    loss = compute_inverse_pde_loss(
        model,
        coordinates,
        thermal_parameters,
    )

    loss.backward()

    gradient = thermal_parameters.log_thermal_conductivity.grad

    assert gradient is not None
    assert torch.isfinite(gradient)
    assert gradient.abs().item() > 0


def test_optimizer_updates_conductivity_through_inverse_pde_loss():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()
    thermal_parameters = InverseThermalParameters()

    optimizer = torch.optim.SGD(
        thermal_parameters.parameters(),
        lr=0.01,
    )

    initial_conductivity = (
        thermal_parameters.thermal_conductivity.detach().clone()
    )

    optimizer.zero_grad()

    loss = compute_inverse_pde_loss(
        model,
        coordinates,
        thermal_parameters,
    )

    loss.backward()
    optimizer.step()

    thermal_parameters.validate_current_parameters()

    updated_conductivity = (
        thermal_parameters.thermal_conductivity.detach()
    )

    assert not torch.allclose(
        initial_conductivity,
        updated_conductivity,
    )


def test_inverse_residual_rejects_invalid_coordinate_shape():
    model = AnalyticalTemperatureModel()
    thermal_parameters = InverseThermalParameters()

    with pytest.raises(ValueError):
        compute_inverse_pde_residual(
            model,
            torch.rand(5, 3),
            thermal_parameters,
        )


def test_inverse_residual_rejects_empty_coordinates():
    model = AnalyticalTemperatureModel()
    thermal_parameters = InverseThermalParameters()

    with pytest.raises(ValueError):
        compute_inverse_pde_residual(
            model,
            torch.empty(0, 4),
            thermal_parameters,
        )


def test_inverse_residual_rejects_non_tensor_coordinates():
    model = AnalyticalTemperatureModel()
    thermal_parameters = InverseThermalParameters()

    with pytest.raises(TypeError):
        compute_inverse_pde_residual(
            model,
            [[0.1, 0.2, 0.3, 0.4]],
            thermal_parameters,
        )


def test_inverse_residual_rejects_invalid_parameter_object():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()

    with pytest.raises(TypeError):
        compute_inverse_pde_residual(
            model,
            coordinates,
            object(),
        )
