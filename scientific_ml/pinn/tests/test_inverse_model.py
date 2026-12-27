
import pytest
import torch

from scientific_ml.pinn.model import PINNTemperatureModel
from scientific_ml.pinn.inverse import (
    InversePINNModel,
    InverseThermalParameters,
)
from scientific_ml.pinn.inverse.physics import (
    compute_inverse_pde_loss,
)


def test_inverse_model_contains_forward_model():
    forward_model = PINNTemperatureModel()

    inverse_model = InversePINNModel(
        temperature_model=forward_model
    )

    assert inverse_model.temperature_model is forward_model


def test_inverse_model_preserves_forward_predictions():
    forward_model = PINNTemperatureModel()

    inverse_model = InversePINNModel(
        temperature_model=forward_model
    )

    coordinates = torch.rand(10, 4)

    forward_output = forward_model.predict_temperature(coordinates)
    inverse_output = inverse_model.predict_temperature(coordinates)

    assert torch.allclose(forward_output, inverse_output)


def test_inverse_model_returns_correct_output_shape():
    inverse_model = InversePINNModel()

    coordinates = torch.rand(10, 4)

    output = inverse_model(coordinates)

    assert output.shape == (10, 1)


def test_inverse_model_contains_trainable_thermal_parameters():
    inverse_model = InversePINNModel()

    assert isinstance(
        inverse_model.thermal_parameters,
        InverseThermalParameters,
    )

    assert (
        inverse_model.thermal_parameters
        .log_thermal_conductivity.requires_grad
    )


def test_inverse_model_exposes_derived_properties():
    inverse_model = InversePINNModel()

    assert inverse_model.thermal_conductivity.item() > 0
    assert inverse_model.thermal_diffusivity.item() > 0
    assert inverse_model.diffusivity_ratio.item() > 0


def test_inverse_model_validates_thermal_parameters():
    inverse_model = InversePINNModel()

    assert inverse_model.validate_current_parameters() is True


def test_inverse_model_rejects_invalid_temperature_model():
    with pytest.raises(TypeError):
        InversePINNModel(temperature_model=object())


def test_inverse_model_rejects_invalid_thermal_parameters():
    with pytest.raises(TypeError):
        InversePINNModel(thermal_parameters=object())


def test_inverse_model_optimizer_updates_trainable_conductivity():
    """
    Verify that the complete inverse model optimizer
    updates trainable thermal conductivity through
    the inverse PDE loss.
    """

    torch.manual_seed(42)

    inverse_model = InversePINNModel()

    # Register all inverse model parameters with Adam.
    optimizer = torch.optim.Adam(
        inverse_model.parameters(),
        lr=1e-3,
    )

    conductivity_parameter = (
        inverse_model.thermal_parameters.log_thermal_conductivity
    )

    # Confirm conductivity is registered with the optimizer.
    optimizer_parameter_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    assert id(conductivity_parameter) in optimizer_parameter_ids

    # Confirm temperature network parameters are also registered.
    temperature_parameter = next(
        inverse_model.temperature_model.parameters()
    )

    assert id(temperature_parameter) in optimizer_parameter_ids

    # Generate collocation coordinates.
    coordinates = torch.rand(32, 4)

    initial_conductivity = (
        inverse_model.thermal_conductivity.detach().clone()
    )

    # Calculate inverse PDE loss.
    optimizer.zero_grad()

    loss = compute_inverse_pde_loss(
        inverse_model,
        coordinates,
        inverse_model.thermal_parameters,
    )

    assert torch.isfinite(loss)
    assert loss.ndim == 0

    # Backpropagate through the complete inverse model.
    loss.backward()

    conductivity_gradient = conductivity_parameter.grad

    assert conductivity_gradient is not None
    assert torch.isfinite(conductivity_gradient)
    assert conductivity_gradient.abs().item() > 0

    # Update trainable parameters.
    optimizer.step()

    # Validate updated thermal properties.
    assert inverse_model.validate_current_parameters()

    updated_conductivity = (
        inverse_model.thermal_conductivity.detach()
    )

    updated_diffusivity = (
        inverse_model.thermal_diffusivity.detach()
    )

    updated_ratio = (
        inverse_model.diffusivity_ratio.detach()
    )

    # Confirm conductivity was updated.
    assert not torch.allclose(
        initial_conductivity,
        updated_conductivity,
    )

    # Confirm derived physical properties are consistent.
    expected_diffusivity = (
        updated_conductivity
        / (
            inverse_model.thermal_parameters.density
            * inverse_model.thermal_parameters.specific_heat
        )
    )

    expected_ratio = (
        expected_diffusivity
        / inverse_model.thermal_parameters.reference_diffusivity
    )

    assert torch.allclose(
        updated_diffusivity,
        expected_diffusivity,
    )

    assert torch.allclose(
        updated_ratio,
        expected_ratio,
    )
