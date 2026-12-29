
import torch
import torch.nn as nn

from scientific_ml.pinn import config
from scientific_ml.pinn.inverse.parameters import (
    InverseThermalParameters,
)
from scientific_ml.pinn.boundary_loss import (
    compute_inverse_biot_numbers,
    compute_inverse_boundary_condition_loss,
)


class LinearTemperatureModel(nn.Module):
    """Simple differentiable temperature model for boundary tests."""

    def predict_temperature(self, coordinates):
        x = coordinates[:, 0:1]
        y = coordinates[:, 1:2]
        z = coordinates[:, 2:3]
        t = coordinates[:, 3:4]

        return (
            0.2 * x
            + 0.1 * y
            + 0.3 * z
            + 0.05 * t
            + 0.2
        )


def create_boundary_data():
    """Create representative boundary coordinates and normals."""

    hot_gas_coordinates = torch.tensor([
        [1.0, 0.2, 0.3, 0.2],
        [1.0, 0.5, 0.6, 0.3],
    ])

    hot_gas_normals = torch.tensor([
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])

    coolant_coordinates = torch.tensor([
        [0.0, 0.3, 0.4, 0.2],
        [0.0, 0.6, 0.7, 0.3],
    ])

    coolant_normals = torch.tensor([
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
    ])

    root_coordinates = torch.tensor([
        [0.2, 0.3, 0.0, 0.2],
        [0.5, 0.6, 0.0, 0.3],
    ])

    tip_coordinates = torch.tensor([
        [0.2, 0.3, 1.0, 0.2],
        [0.5, 0.6, 1.0, 0.3],
    ])

    tip_normals = torch.tensor([
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ])

    return (
        hot_gas_coordinates,
        hot_gas_normals,
        coolant_coordinates,
        coolant_normals,
        root_coordinates,
        tip_coordinates,
        tip_normals,
    )


def calculate_inverse_boundary_losses():
    model = LinearTemperatureModel()
    thermal_parameters = InverseThermalParameters()

    boundary_data = create_boundary_data()

    losses = compute_inverse_boundary_condition_loss(
        model=model,
        hot_gas_coordinates=boundary_data[0],
        hot_gas_normals=boundary_data[1],
        coolant_coordinates=boundary_data[2],
        coolant_normals=boundary_data[3],
        root_coordinates=boundary_data[4],
        tip_coordinates=boundary_data[5],
        tip_normals=boundary_data[6],
        thermal_parameters=thermal_parameters,
        T_c_star=0.2,
        T_root_star=0.0,
    )

    return losses, thermal_parameters


def test_initial_inverse_biot_numbers():
    """Initial conductivity should reproduce configured Biot numbers."""

    parameters = InverseThermalParameters()

    Bi_g, Bi_c = compute_inverse_biot_numbers(parameters)

    assert torch.isclose(
        Bi_g,
        torch.tensor(config.BI_G),
        atol=1e-6,
    )

    assert torch.isclose(
        Bi_c,
        torch.tensor(config.BI_C),
        atol=1e-6,
    )


def test_biot_numbers_change_with_conductivity():
    """Doubling conductivity should halve both Biot numbers."""

    parameters = InverseThermalParameters()

    initial_Bi_g, initial_Bi_c = (
        compute_inverse_biot_numbers(parameters)
    )

    with torch.no_grad():
        parameters.log_thermal_conductivity.add_(
            torch.log(torch.tensor(2.0))
        )

    updated_Bi_g, updated_Bi_c = (
        compute_inverse_biot_numbers(parameters)
    )

    assert torch.allclose(
        updated_Bi_g,
        initial_Bi_g / 2.0,
        atol=1e-6,
    )

    assert torch.allclose(
        updated_Bi_c,
        initial_Bi_c / 2.0,
        atol=1e-6,
    )


def test_inverse_boundary_loss_conductivity_gradient():
    """Boundary loss must propagate a nonzero gradient to conductivity."""

    losses, parameters = calculate_inverse_boundary_losses()

    boundary_loss = losses["boundary_condition_loss"]

    gradient = torch.autograd.grad(
        boundary_loss,
        parameters.log_thermal_conductivity,
    )[0]

    assert torch.isfinite(boundary_loss)
    assert torch.isfinite(gradient)
    assert gradient.abs().item() > 0.0


def test_all_inverse_boundary_losses_are_finite():
    """Every inverse boundary loss and Biot number must be finite."""

    losses, _ = calculate_inverse_boundary_losses()

    expected_keys = [
        "boundary_condition_loss",
        "hot_gas_loss",
        "coolant_loss",
        "root_loss",
        "tip_loss",
        "Bi_g",
        "Bi_c",
    ]

    for key in expected_keys:
        assert key in losses
        assert torch.isfinite(losses[key]).all(), key
