
import copy

import torch
import torch.nn as nn

from scientific_ml.pinn.derivatives import (
    compute_temperature_derivatives,
)

from scientific_ml.pinn.physics_loss import (
    compute_pde_residual,
    compute_pde_loss,
    compute_batched_pde_loss,
)


# --------------------------------------------------
# ANALYTICAL MODEL
# --------------------------------------------------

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

        return (
            x**2
            + y**2
            + z**2
            + 6.0 * t
        )


# --------------------------------------------------
# TRAINABLE NONLINEAR MODEL
# --------------------------------------------------

class TrainableTemperatureModel(nn.Module):
    """
    Smooth nonlinear trainable model used to verify
    PDE loss gradients and batch-wise gradient accumulation.

    Tanh activation provides meaningful second-order
    derivatives for the PDE residual calculation.
    """

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def predict_temperature(self, coordinates):

        return self.network(coordinates)


# --------------------------------------------------
# TEST DATA
# --------------------------------------------------

def create_test_coordinates():

    return torch.tensor(
        [
            [0.2, 0.3, 0.4, 0.1],
            [0.5, 0.6, 0.7, 0.2],
            [0.1, 0.8, 0.9, 0.3],
        ],
        dtype=torch.float32,
    )


# --------------------------------------------------
# FIRST-ORDER DERIVATIVES
# --------------------------------------------------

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


# --------------------------------------------------
# SECOND-ORDER DERIVATIVES
# --------------------------------------------------

def test_second_order_derivatives():

    model = AnalyticalTemperatureModel()

    coordinates = create_test_coordinates()

    derivatives = compute_temperature_derivatives(
        model,
        coordinates,
    )

    expected = torch.full((3, 1), 2.0)

    assert torch.allclose(
        derivatives["T_xx"],
        expected,
    )

    assert torch.allclose(
        derivatives["T_yy"],
        expected,
    )

    assert torch.allclose(
        derivatives["T_zz"],
        expected,
    )


# --------------------------------------------------
# PDE RESIDUAL
# --------------------------------------------------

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


# --------------------------------------------------
# PDE LOSS
# --------------------------------------------------

def test_pde_loss():

    model = AnalyticalTemperatureModel()

    coordinates = create_test_coordinates()

    loss = compute_pde_loss(
        model,
        coordinates,
    )

    assert torch.isfinite(loss)

    assert loss.item() < 1e-10


# --------------------------------------------------
# INVALID COORDINATES
# --------------------------------------------------

def test_invalid_coordinate_shape():

    model = AnalyticalTemperatureModel()

    invalid_coordinates = torch.rand(10, 3)

    try:

        compute_pde_residual(
            model,
            invalid_coordinates,
        )

    except ValueError:

        return

    raise AssertionError(
        "Invalid coordinate shape was accepted."
    )


def test_empty_coordinates():

    model = AnalyticalTemperatureModel()

    empty_coordinates = torch.empty(0, 4)

    try:

        compute_pde_loss(
            model,
            empty_coordinates,
        )

    except ValueError:

        return

    raise AssertionError(
        "Empty coordinates were accepted."
    )


# --------------------------------------------------
# BACKPROPAGATION
# --------------------------------------------------

def test_physics_loss_supports_backpropagation():

    model = AnalyticalTemperatureModel()

    coordinates = create_test_coordinates()

    loss = compute_pde_loss(
        model,
        coordinates,
    )

    loss.backward()

    # Analytical model has no trainable parameters.
    # This confirms that the loss remains differentiable.

    assert loss.requires_grad


def test_physics_loss_produces_finite_parameter_gradients():

    torch.manual_seed(42)

    model = TrainableTemperatureModel()

    coordinates = torch.rand(8, 4)

    loss = compute_pde_loss(
        model,
        coordinates,
    )

    loss.backward()

    assert torch.isfinite(loss)

    gradients_found = False

    for parameter in model.parameters():

        # Parameters that do not influence PDE derivatives
        # may legitimately have no gradient.
        if parameter.grad is not None:

            assert torch.isfinite(
                parameter.grad
            ).all()

            gradients_found = True

    assert gradients_found


# --------------------------------------------------
# BATCHED PDE LOSS
# --------------------------------------------------

def test_batched_pde_loss_matches_full_loss():

    torch.manual_seed(42)

    model = TrainableTemperatureModel()

    coordinates = torch.rand(7, 4)

    full_loss = compute_pde_loss(
        model,
        coordinates,
    )

    batched_loss = compute_batched_pde_loss(
        model,
        coordinates,
        batch_size=3,
    )

    assert torch.allclose(
        full_loss.detach(),
        batched_loss,
        atol=1e-7,
    )


def test_batched_pde_loss_matches_full_gradients():

    torch.manual_seed(42)

    full_model = TrainableTemperatureModel()

    batched_model = copy.deepcopy(full_model)

    coordinates = torch.rand(7, 4)

    # Full-dataset reference gradients.

    full_loss = compute_pde_loss(
        full_model,
        coordinates,
    )

    full_loss.backward()

    # Batch-wise gradient accumulation.

    batched_loss = compute_batched_pde_loss(
        batched_model,
        coordinates,
        batch_size=3,
        backward=True,
    )

    assert torch.allclose(
        full_loss.detach(),
        batched_loss,
        atol=1e-7,
    )

    gradients_found = False

    for full_parameter, batched_parameter in zip(
        full_model.parameters(),
        batched_model.parameters(),
    ):

        # Both models should agree on whether a parameter
        # participates in the PDE gradient graph.

        if full_parameter.grad is None:

            assert batched_parameter.grad is None

            continue

        assert batched_parameter.grad is not None

        assert torch.isfinite(
            batched_parameter.grad
        ).all()

        assert torch.allclose(
            full_parameter.grad,
            batched_parameter.grad,
            atol=1e-6,
        )

        gradients_found = True

    assert gradients_found


# --------------------------------------------------
# BATCH VALIDATION
# --------------------------------------------------

def test_batched_pde_loss_rejects_invalid_batch_size():

    model = TrainableTemperatureModel()

    coordinates = torch.rand(5, 4)

    for invalid_batch_size in [0, -1, 1.5, True]:

        try:

            compute_batched_pde_loss(
                model,
                coordinates,
                batch_size=invalid_batch_size,
            )

        except ValueError:

            continue

        raise AssertionError(
            f"Invalid batch size {invalid_batch_size} was accepted."
        )


def test_batched_pde_loss_rejects_empty_coordinates():

    model = TrainableTemperatureModel()

    coordinates = torch.empty(0, 4)

    try:

        compute_batched_pde_loss(
            model,
            coordinates,
            batch_size=3,
        )

    except ValueError:

        return

    raise AssertionError(
        "Empty coordinates were accepted."
    )


def test_batched_pde_loss_rejects_invalid_coordinate_shape():

    model = TrainableTemperatureModel()

    coordinates = torch.rand(5, 3)

    try:

        compute_batched_pde_loss(
            model,
            coordinates,
            batch_size=3,
        )

    except ValueError:

        return

    raise AssertionError(
        "Invalid coordinate shape was accepted."
    )
