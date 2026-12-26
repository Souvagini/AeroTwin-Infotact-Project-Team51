import math

import pytest
import torch

from scientific_ml.pinn.inverse import InverseThermalParameters
from scientific_ml.pinn import config


# --------------------------------------------------
# DEFAULT PARAMETER INITIALIZATION
# --------------------------------------------------

def test_default_parameter_initialization():

    parameters = InverseThermalParameters()

    assert parameters.thermal_conductivity.item() == pytest.approx(
        config.THERMAL_CONDUCTIVITY,
        rel=1e-6,
    )

    assert parameters.thermal_diffusivity.item() == pytest.approx(
        config.THERMAL_DIFFUSIVITY,
        rel=1e-6,
    )

    assert parameters.diffusivity_ratio.item() == pytest.approx(
        1.0,
        rel=1e-6,
    )


# --------------------------------------------------
# CUSTOM PARAMETER INITIALIZATION
# --------------------------------------------------

def test_custom_parameter_initialization():

    parameters = InverseThermalParameters(
        initial_conductivity=22.0,
        density=8190.0,
        specific_heat=435.0,
    )

    expected_diffusivity = 22.0 / (8190.0 * 435.0)

    assert parameters.thermal_conductivity.item() == pytest.approx(
        22.0,
        rel=1e-6,
    )

    assert parameters.thermal_diffusivity.item() == pytest.approx(
        expected_diffusivity,
        rel=1e-6,
    )


# --------------------------------------------------
# PHYSICAL PARAMETER VALIDATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "parameter_name",
    [
        "initial_conductivity",
        "density",
        "specific_heat",
        "reference_diffusivity",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [0.0, -1.0, float("inf"), float("-inf"), float("nan")],
)
def test_rejects_invalid_physical_parameters(
    parameter_name,
    invalid_value,
):

    with pytest.raises(ValueError):

        InverseThermalParameters(
            **{parameter_name: invalid_value}
        )


@pytest.mark.parametrize(
    "parameter_name",
    [
        "initial_conductivity",
        "density",
        "specific_heat",
        "reference_diffusivity",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    ["invalid", True],
)
def test_rejects_non_numeric_physical_parameters(
    parameter_name,
    invalid_value,
):

    with pytest.raises(TypeError):

        InverseThermalParameters(
            **{parameter_name: invalid_value}
        )


# --------------------------------------------------
# POSITIVITY AND DERIVED PARAMETERS
# --------------------------------------------------

def test_thermal_conductivity_remains_positive():

    parameters = InverseThermalParameters()

    assert parameters.thermal_conductivity.item() > 0


def test_thermal_diffusivity_formula():

    parameters = InverseThermalParameters()

    expected = (
        parameters.thermal_conductivity
        / (parameters.density * parameters.specific_heat)
    )

    assert torch.allclose(
        parameters.thermal_diffusivity,
        expected,
    )


def test_diffusivity_ratio_formula():

    parameters = InverseThermalParameters()

    expected = (
        parameters.thermal_diffusivity
        / parameters.reference_diffusivity
    )

    assert torch.allclose(
        parameters.diffusivity_ratio,
        expected,
    )


# --------------------------------------------------
# TRAINABLE PARAMETER AND GRADIENTS
# --------------------------------------------------

def test_conductivity_is_trainable():

    parameters = InverseThermalParameters()

    assert isinstance(
        parameters.log_thermal_conductivity,
        torch.nn.Parameter,
    )

    assert parameters.log_thermal_conductivity.requires_grad


def test_diffusivity_supports_gradient_propagation():

    parameters = InverseThermalParameters()

    loss = parameters.thermal_diffusivity

    loss.backward()

    gradient = parameters.log_thermal_conductivity.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.item() != 0.0


def test_diffusivity_ratio_supports_gradient_propagation():

    parameters = InverseThermalParameters()

    loss = parameters.diffusivity_ratio

    loss.backward()

    gradient = parameters.log_thermal_conductivity.grad

    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.item() != 0.0


# --------------------------------------------------
# OPTIMIZER UPDATE
# --------------------------------------------------

def test_optimizer_updates_conductivity():

    parameters = InverseThermalParameters()

    optimizer = torch.optim.Adam(
        parameters.parameters(),
        lr=1e-3,
    )

    initial_value = parameters.thermal_conductivity.item()

    optimizer.zero_grad()

    loss = (
        parameters.thermal_conductivity - 8.0
    ) ** 2

    loss.backward()

    optimizer.step()

    updated_value = parameters.thermal_conductivity.item()

    assert updated_value != initial_value
    assert updated_value > 0

    assert parameters.validate_current_parameters()


# --------------------------------------------------
# CURRENT PARAMETER VALIDATION
# --------------------------------------------------

def test_current_parameter_validation_passes():

    parameters = InverseThermalParameters()

    assert parameters.validate_current_parameters() is True


def test_current_parameter_validation_rejects_nan():

    parameters = InverseThermalParameters()

    with torch.no_grad():
        parameters.log_thermal_conductivity.fill_(float("nan"))

    with pytest.raises(ValueError):

        parameters.validate_current_parameters()


def test_current_parameter_validation_rejects_infinity():

    parameters = InverseThermalParameters()

    with torch.no_grad():
        parameters.log_thermal_conductivity.fill_(float("inf"))

    with pytest.raises(ValueError):

        parameters.validate_current_parameters()


def test_current_parameter_validation_rejects_underflow():

    parameters = InverseThermalParameters()

    with torch.no_grad():
        parameters.log_thermal_conductivity.fill_(-1000.0)

    with pytest.raises(ValueError):

        parameters.validate_current_parameters()

