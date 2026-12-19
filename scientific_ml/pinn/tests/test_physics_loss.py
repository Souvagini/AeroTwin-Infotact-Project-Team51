
import torch
import torch.nn as nn

from scientific_ml.pinn.derivatives import (
    compute_temperature_derivatives,
)

from scientific_ml.pinn.physics_loss import (
    compute_pde_residual,
    compute_pde_loss,
)


class AnalyticalTemperatureModel(nn.Module):
    """
    Analytical model used to validate PyTorch Autograd.

    T* = x*² + y*² + z*² + 6t*

    Expected derivatives:
        Tx = 2x
        Ty = 2y
        Tz = 2z
        Tt = 6

        Txx = 2
        Tyy = 2
        Tzz = 2

    Therefore:
        PDE residual = 6 - (2 + 2 + 2) = 0
    """

    def predict_temperature(self, coordinates):
        x = coordinates[:, 0:1]
        y = coordinates[:, 1:2]
        z = coordinates[:, 2:3]
        t = coordinates[:, 3:4]

        return x**2 + y**2 + z**2 + 6.0 * t


def create_test_coordinates():
    return torch.tensor(
        [
            [0.2, 0.3, 0.4, 0.1],
            [0.5, 0.6, 0.7, 0.2],
            [0.1, 0.8, 0.9, 0.3],
        ],
        dtype=torch.float32,
    )


def test_first_order_derivatives():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()

    derivatives = compute_temperature_derivatives(
        model,
        coordinates,
    )

    assert torch.allclose(
        derivatives["T_x"],
        2 * coordinates[:, 0:1],
    )

    assert torch.allclose(
        derivatives["T_y"],
        2 * coordinates[:, 1:2],
    )

    assert torch.allclose(
        derivatives["T_z"],
        2 * coordinates[:, 2:3],
    )

    assert torch.allclose(
        derivatives["T_t"],
        torch.full((3, 1), 6.0),
    )


def test_second_order_derivatives():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()

    derivatives = compute_temperature_derivatives(
        model,
        coordinates,
    )

    expected = torch.full((3, 1), 2.0)

    assert torch.allclose(derivatives["T_xx"], expected)
    assert torch.allclose(derivatives["T_yy"], expected)
    assert torch.allclose(derivatives["T_zz"], expected)


def test_pde_residual():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()

    residual = compute_pde_residual(
        model,
        coordinates,
    )

    assert torch.allclose(
        residual,
        torch.zeros_like(residual),
        atol=1e-6,
    )


def test_pde_loss():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()

    loss = compute_pde_loss(
        model,
        coordinates,
    )

    assert torch.isfinite(loss)
    assert loss.item() < 1e-10


def test_invalid_coordinate_shape():
    model = AnalyticalTemperatureModel()

    invalid_coordinates = torch.rand(10, 3)

    try:
        compute_pde_residual(model, invalid_coordinates)
    except ValueError:
        return

    raise AssertionError("Invalid coordinate shape was accepted.")


def test_physics_loss_supports_backpropagation():
    model = AnalyticalTemperatureModel()
    coordinates = create_test_coordinates()

    loss = compute_pde_loss(model, coordinates)

    loss.backward()

    # The analytical model has no trainable parameters.
    # The test verifies that the loss remains differentiable.
    assert loss.requires_grad
