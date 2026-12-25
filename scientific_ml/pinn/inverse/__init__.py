"""
Inverse PINN modules for AeroTwin.

This package contains components for estimating unknown
physical parameters using sensor observations and
physics-informed neural networks.
"""

from scientific_ml.pinn.inverse.parameters import (
    InverseThermalParameters,
)

__all__ = [
    "InverseThermalParameters",
]