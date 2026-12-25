
"""
Trainable physical parameters for the AeroTwin inverse PINN.

Thermal conductivity is represented as a trainable parameter.
Thermal diffusivity is calculated dynamically from conductivity,
density and specific heat capacity.

The existing forward PINN uses dimensionless coordinates based
on reference thermal diffusivity. Therefore, this module also
provides the diffusivity ratio required by the inverse PDE.
"""

import math

import torch
import torch.nn as nn

from scientific_ml.pinn import config


class InverseThermalParameters(nn.Module):
    """
    Trainable thermal properties for inverse heat conduction.

    Thermal conductivity is parameterized logarithmically:

        k = exp(log_k)

    This guarantees positive conductivity.

    Derived properties:

        alpha = k / (rho * cp)

        diffusivity_ratio = alpha / alpha_reference
    """

    def __init__(
        self,
        initial_conductivity=None,
        density=None,
        specific_heat=None,
        reference_diffusivity=None,
    ):
        super().__init__()

        if initial_conductivity is None:
            initial_conductivity = config.THERMAL_CONDUCTIVITY

        if density is None:
            density = config.DENSITY

        if specific_heat is None:
            specific_heat = config.SPECIFIC_HEAT

        if reference_diffusivity is None:
            reference_diffusivity = config.THERMAL_DIFFUSIVITY

        self._validate_positive(
            initial_conductivity,
            "Initial thermal conductivity",
        )

        self._validate_positive(
            density,
            "Density",
        )

        self._validate_positive(
            specific_heat,
            "Specific heat capacity",
        )

        self._validate_positive(
            reference_diffusivity,
            "Reference thermal diffusivity",
        )

        self.density = float(density)
        self.specific_heat = float(specific_heat)

        self.reference_diffusivity = float(
            reference_diffusivity
        )

        # Store the logarithm so conductivity remains positive.
        initial_log_conductivity = math.log(
            float(initial_conductivity)
        )

        self.log_thermal_conductivity = nn.Parameter(
            torch.tensor(
                initial_log_conductivity,
                dtype=torch.float32,
            )
        )

    @staticmethod
    def _validate_positive(value, name):
        """Validate that a physical parameter is positive and finite."""

        if isinstance(value, bool):
            raise TypeError(f"{name} must be a numeric value.")

        if not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a numeric value.")

        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"{name} must be positive and finite."
            )

    @property
    def thermal_conductivity(self):
        """
        Return trainable thermal conductivity in W/(m*K).
        """

        return torch.exp(self.log_thermal_conductivity)

    @property
    def thermal_diffusivity(self):
        """
        Calculate thermal diffusivity in m^2/s.

        alpha = k / (rho * cp)
        """

        return (
            self.thermal_conductivity
            / (self.density * self.specific_heat)
        )

    @property
    def diffusivity_ratio(self):
        """
        Return the dimensionless diffusivity ratio.

        This is compatible with the existing dimensionless
        coordinates and reference-scaled PDE formulation.
        """

        return (
            self.thermal_diffusivity
            / self.reference_diffusivity
        )

    def validate_current_parameters(self):
        """
        Validate the current trainable parameter values.

        This should be called after optimizer updates or
        during inverse training monitoring.
        """

        conductivity = self.thermal_conductivity.detach()

        diffusivity = self.thermal_diffusivity.detach()

        if not torch.isfinite(conductivity).all():
            raise ValueError(
                "Estimated thermal conductivity is not finite."
            )

        if not torch.isfinite(diffusivity).all():
            raise ValueError(
                "Estimated thermal diffusivity is not finite."
            )

        if conductivity.item() <= 0:
            raise ValueError(
                "Estimated thermal conductivity must be positive."
            )

        if diffusivity.item() <= 0:
            raise ValueError(
                "Estimated thermal diffusivity must be positive."
            )

        return True
