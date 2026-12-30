import math

import numpy as np
import torch

from scientific_ml.pinn.collocation import generate_collocation_points
from scientific_ml.pinn.inverse.physics import compute_inverse_pde_residual


def evaluate_inverse_candidate_residuals(
    model,
    candidate_coordinates,
    batch_size=256,
):
    if candidate_coordinates.ndim != 2:
        raise ValueError("Coordinates must be a 2D tensor.")

    if candidate_coordinates.shape[1] != 4:
        raise ValueError("Coordinates must have four columns.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    device = next(model.parameters()).device
    candidate_coordinates = candidate_coordinates.to(device)

    was_training = model.training
    model.eval()

    residual_batches = []

    try:
        with torch.enable_grad():
            for start in range(0, len(candidate_coordinates), batch_size):
                batch = candidate_coordinates[start:start + batch_size]

                residual = compute_inverse_pde_residual(
                    model,
                    batch,
                    model.thermal_parameters,
                )

                if not torch.isfinite(residual).all():
                    raise RuntimeError(
                        "Non-finite inverse PDE residual detected."
                    )

                residual_batches.append(
                    residual.detach().abs().reshape(-1)
                )
    finally:
        model.train(was_training)

    return torch.cat(residual_batches)


def adaptive_resample_inverse_collocation_points(
    model,
    existing_coordinates,
    n_new_points=250,
    n_candidates=2000,
    top_fraction=0.20,
    batch_size=256,
    seed=42,
):
    if not isinstance(existing_coordinates, torch.Tensor):
        raise TypeError("Coordinates must be a torch.Tensor.")

    if existing_coordinates.ndim != 2 or existing_coordinates.shape[1] != 4:
        raise ValueError("Coordinates must have shape (N, 4).")

    if len(existing_coordinates) == 0:
        raise ValueError("Coordinates cannot be empty.")

    if n_new_points <= 0 or n_candidates < n_new_points:
        raise ValueError("Invalid candidate or new-point count.")

    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction must be in (0, 1].")

    if not torch.isfinite(existing_coordinates).all():
        raise ValueError("Coordinates contain non-finite values.")

    if torch.any(existing_coordinates < 0) or torch.any(existing_coordinates > 1):
        raise ValueError("Coordinates must lie inside [0, 1].")

    dataframe = generate_collocation_points(
        n_points=n_candidates,
        seed=seed,
    )

    candidates = torch.tensor(
        dataframe[["x", "y", "z", "t"]].to_numpy(dtype=np.float32),
        dtype=existing_coordinates.dtype,
        device=existing_coordinates.device,
    )

    residuals = evaluate_inverse_candidate_residuals(
        model,
        candidates,
        batch_size,
    )

    values = residuals.cpu().numpy()

    pool_size = min(
        n_candidates,
        max(n_new_points, math.ceil(n_candidates * top_fraction)),
    )

    indices = np.argpartition(
        values,
        n_candidates - pool_size,
    )[n_candidates - pool_size:]

    weights = values[indices] + 1e-12
    probabilities = weights / weights.sum()

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        indices,
        size=n_new_points,
        replace=False,
        p=probabilities,
    )

    selected_points = candidates[
        torch.as_tensor(
            selected,
            dtype=torch.long,
            device=candidates.device,
        )
    ]

    combined = torch.cat(
        [existing_coordinates, selected_points],
        dim=0,
    )

    unique = torch.unique(combined, dim=0, sorted=False)

    statistics = {
        "candidate_count": n_candidates,
        "requested_new_points": n_new_points,
        "added_unique_points": len(unique) - len(existing_coordinates),
        "mean_candidate_residual": residuals.mean().item(),
        "max_candidate_residual": residuals.max().item(),
    }

    return unique, statistics