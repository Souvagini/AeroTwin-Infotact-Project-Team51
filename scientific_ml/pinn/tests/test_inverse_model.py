import pytest
import torch

from scientific_ml.pinn.model import PINNTemperatureModel
from scientific_ml.pinn.inverse import (
    InversePINNModel,
    InverseThermalParameters,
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
