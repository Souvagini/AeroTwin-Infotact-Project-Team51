"""
Inverse PINN modules for AeroTwin.

Provides trainable thermal parameters, inverse model
architecture, and inverse physics components.
"""

from scientific_ml.pinn.inverse.parameters import (
    InverseThermalParameters,
)

from scientific_ml.pinn.inverse.model import (
    InversePINNModel,
)

__all__ = [
    "InverseThermalParameters",
    "InversePINNModel",
]
