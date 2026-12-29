
import torch

from scientific_ml.pinn.model import PINNTemperatureModel
from scientific_ml.pinn.inverse.parameters import (
    InverseThermalParameters,
)
from scientific_ml.pinn.inverse.physics import (
    compute_inverse_pde_loss,
)


def test_optimizer_updates_conductivity_through_inverse_pde():
    """Verify the complete inverse PDE gradient and optimizer flow."""

    torch.manual_seed(42)

    model = PINNTemperatureModel(
        hidden_layers=(16, 16),
        activation="tanh",
    )

    thermal_parameters = InverseThermalParameters()

    optimizer = torch.optim.Adam(
        list(model.parameters())
        + list(thermal_parameters.parameters()),
        lr=1e-3,
    )

    coordinates = torch.rand(32, 4) * 0.8 + 0.1

    initial_conductivity = (
        thermal_parameters.thermal_conductivity
        .detach()
        .item()
    )

    optimizer.zero_grad()

    physics_loss = compute_inverse_pde_loss(
        model,
        coordinates,
        thermal_parameters,
    )

    physics_loss.backward()

    conductivity_gradient = (
        thermal_parameters.log_thermal_conductivity.grad
    )

    assert torch.isfinite(physics_loss)
    assert conductivity_gradient is not None
    assert torch.isfinite(conductivity_gradient)
    assert conductivity_gradient.abs().item() > 0.0

    optimizer.step()

    thermal_parameters.validate_current_parameters()

    updated_conductivity = (
        thermal_parameters.thermal_conductivity
        .detach()
        .item()
    )

    assert updated_conductivity != initial_conductivity

    print("\nInverse PINN gradient experiment")
    print("--------------------------------")
    print(f"Initial conductivity: {initial_conductivity:.8f} W/(m·K)")
    print(f"PDE loss: {physics_loss.item():.8f}")
    print(f"Conductivity gradient: {conductivity_gradient.item():.8f}")
    print(f"Updated conductivity: {updated_conductivity:.8f} W/(m·K)")
