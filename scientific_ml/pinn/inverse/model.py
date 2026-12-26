"""
Inverse PINN model architecture for AeroTwin.

Combines the existing forward temperature model with
trainable inverse thermal parameters.

The original forward PINN remains unchanged.
"""

import torch.nn as nn

from scientific_ml.pinn.model import PINNTemperatureModel
from scientific_ml.pinn.inverse.parameters import (
    InverseThermalParameters,
)


class InversePINNModel(nn.Module):
    """
    Combined model for inverse thermal parameter estimation.

    Components:
        temperature_model:
            Predicts dimensionless temperature T*.

        thermal_parameters:
            Estimates trainable thermal properties.
    """

    def __init__(
        self,
        temperature_model=None,
        thermal_parameters=None,
    ):
        super().__init__()

        if temperature_model is None:
            temperature_model = PINNTemperatureModel()

        if thermal_parameters is None:
            thermal_parameters = InverseThermalParameters()

        if not isinstance(temperature_model, PINNTemperatureModel):
            raise TypeError(
                "temperature_model must be a PINNTemperatureModel."
            )

        if not isinstance(
            thermal_parameters,
            InverseThermalParameters,
        ):
            raise TypeError(
                "thermal_parameters must be an "
                "InverseThermalParameters instance."
            )

        self.temperature_model = temperature_model
        self.thermal_parameters = thermal_parameters

    def forward(self, coordinates):
        """
        Predict dimensionless temperature T*.
        """
        return self.temperature_model.predict_temperature(
            coordinates
        )

    def predict_temperature(self, coordinates):
        """
        Return dimensionless temperature T*.
        """
        return self.forward(coordinates)

    @property
    def thermal_conductivity(self):
        """Return estimated thermal conductivity."""
        return self.thermal_parameters.thermal_conductivity

    @property
    def thermal_diffusivity(self):
        """Return estimated thermal diffusivity."""
        return self.thermal_parameters.thermal_diffusivity

    @property
    def diffusivity_ratio(self):
        """Return estimated dimensionless diffusivity ratio."""
        return self.thermal_parameters.diffusivity_ratio

    def validate_current_parameters(self):
        """Validate the current estimated thermal parameters."""
        return self.thermal_parameters.validate_current_parameters()
