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

from scientific_ml.pinn.inverse.inverse_loss import (
    compute_sensor_data_loss,
    compute_inverse_combined_loss,
    create_inverse_optimizer,
)

__all__ += [
    "compute_sensor_data_loss",
    "compute_inverse_combined_loss",
    "create_inverse_optimizer",
]
