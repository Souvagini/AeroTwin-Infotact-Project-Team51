
"""Training loop for the inverse AeroTwin PINN."""

import copy

import torch

from scientific_ml.pinn.inverse.inverse_loss import (
    compute_inverse_combined_loss,
    create_inverse_optimizer,
)
from scientific_ml.pinn.inverse.adaptive_collocation import (
    adaptive_resample_inverse_collocation_points,
)


def _move_boundary_data(boundary_data, device):
    """Move boundary coordinates and normals to the model device."""
    return {
        name: tuple(tensor.to(device) for tensor in values)
        for name, values in boundary_data.items()
    }


def train_inverse_pinn(
    model,
    sensor_coordinates,
    sensor_temperature_normalized,
    collocation_coordinates,
    initial_coordinates,
    boundary_data,
    epochs=500,
    learning_rate=1e-4,
    lambda_data=1.0,
    lambda_physics=1.0,
    lambda_initial=1.0,
    lambda_boundary=1.0,
    gradient_clip_norm=1.0,
    early_stopping_patience=100,
    early_stopping_min_delta=1e-6,
    adaptive_sampling_enabled=True,
    adaptive_resampling_interval=50,
    adaptive_new_points=250,
    adaptive_candidates=2000,
    adaptive_top_fraction=0.20,
    adaptive_batch_size=256,
    seed=42,
):
    """Train the inverse PINN and estimate thermal parameters."""

    if epochs <= 0:
        raise ValueError("epochs must be positive.")

    if gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be positive.")

    if early_stopping_patience <= 0:
        raise ValueError("early_stopping_patience must be positive.")

    if adaptive_sampling_enabled and adaptive_resampling_interval <= 0:
        raise ValueError("Adaptive sampling interval must be positive.")

    device = next(model.parameters()).device

    sensor_coordinates = sensor_coordinates.to(device)
    sensor_temperature_normalized = (
        sensor_temperature_normalized.to(device)
    )
    collocation_coordinates = collocation_coordinates.to(device)
    initial_coordinates = initial_coordinates.to(device)
    boundary_data = _move_boundary_data(boundary_data, device)

    optimizer = create_inverse_optimizer(
        model,
        learning_rate=learning_rate,
    )

    history = {
        "total_loss": [],
        "data_loss": [],
        "physics_loss": [],
        "initial_condition_loss": [],
        "boundary_condition_loss": [],
        "Bi_g": [],
        "Bi_c": [],
        "gradient_norm": [],
        "conductivity_gradient": [],
        "collocation_points": [],
        "thermal_conductivity": [],
        "learning_rate": [],
    }

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        losses = compute_inverse_combined_loss(
            model=model,
            sensor_coordinates=sensor_coordinates,
            sensor_temperature_normalized=sensor_temperature_normalized,
            collocation_coordinates=collocation_coordinates,
            initial_coordinates=initial_coordinates,
            boundary_data=boundary_data,
            lambda_data=lambda_data,
            lambda_physics=lambda_physics,
            lambda_initial=lambda_initial,
            lambda_boundary=lambda_boundary,
        )

        total_loss = losses["total_loss"]

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Non-finite inverse loss at epoch {epoch + 1}."
            )

        total_loss.backward()

        # Capture the conductivity gradient before the optimizer update.
        conductivity_parameter = (
    model.thermal_parameters.log_thermal_conductivity
)
        conductivity_gradient = conductivity_parameter.grad

        if conductivity_gradient is not None:
            conductivity_gradient_value = float(
                conductivity_gradient.detach().item()
            )
        else:
            conductivity_gradient_value = 0.0

        # Capture the combined gradient norm and clip gradients.
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=gradient_clip_norm,
        )

        optimizer.step()

        current_loss = total_loss.detach().item()

        # Record training metrics.
        history["total_loss"].append(current_loss)

        history["data_loss"].append(
            losses["data_loss"].detach().item()
        )

        history["physics_loss"].append(
            losses["physics_loss"].detach().item()
        )

        history["initial_condition_loss"].append(
            losses["initial_condition_loss"].detach().item()
        )

        history["boundary_condition_loss"].append(
            losses["boundary_condition_loss"].detach().item()
        )

        history["Bi_g"].append(
            losses["Bi_g"].detach().item()
        )

        history["Bi_c"].append(
            losses["Bi_c"].detach().item()
        )

        history["gradient_norm"].append(
            float(gradient_norm.detach().item())
        )

        history["conductivity_gradient"].append(
            conductivity_gradient_value
        )

        history["collocation_points"].append(
            len(collocation_coordinates)
        )

        history["thermal_conductivity"].append(
            model.thermal_parameters.thermal_conductivity.detach().item()
        )

        history["learning_rate"].append(
            optimizer.param_groups[0]["lr"]
        )

        # Track the best training state.
        if current_loss < best_loss - early_stopping_min_delta:
            best_loss = current_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        # Adaptive collocation sampling.
        if (
            adaptive_sampling_enabled
            and (epoch + 1) % adaptive_resampling_interval == 0
        ):
            collocation_coordinates, sampling_stats = (
                adaptive_resample_inverse_collocation_points(
                    model=model,
                    existing_coordinates=collocation_coordinates,
                    n_new_points=adaptive_new_points,
                    n_candidates=adaptive_candidates,
                    top_fraction=adaptive_top_fraction,
                    batch_size=adaptive_batch_size,
                    seed=seed + epoch,
                )
            )

            print(
                f"Epoch {epoch + 1}: adaptive sampling added "
                f"{sampling_stats['added_unique_points']} points."
            )

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Loss: {current_loss:.6f} | "
                f"Conductivity: "
                f"{history['thermal_conductivity'][-1]:.6f} | "
                f"Conductivity gradient: "
                f"{conductivity_gradient_value:.6e}"
            )

        if patience_counter >= early_stopping_patience:
            print(
                f"Early stopping at epoch {epoch + 1}. "
                f"Best epoch: {best_epoch}."
            )
            break

    # Restore the best model state.
    if best_state is not None:
        model.load_state_dict(best_state)

    print("\nInverse PINN training completed.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best training loss: {best_loss:.8f}")

    print(
        "Estimated thermal conductivity:",
        model.thermal_parameters.thermal_conductivity.item(),
    )

    print(
        "Estimated thermal diffusivity:",
        model.thermal_parameters.thermal_diffusivity.item(),
    )

    print(
        "Estimated diffusivity ratio:",
        model.thermal_parameters.diffusivity_ratio.item(),
    )

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "optimizer": optimizer,
    }
