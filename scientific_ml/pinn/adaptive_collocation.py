import math

import numpy as np
import torch

from scientific_ml.pinn.collocation import generate_collocation_points
from scientific_ml.pinn.physics_loss import compute_pde_residual


def evaluate_candidate_residuals(
    model,
    candidate_coordinates,
    batch_size=256,
):
    """
    Evaluate absolute PDE residuals for candidate coordinates.

    Autograd remains enabled because the PDE residual requires
    first- and second-order temperature derivatives.
    """

    if candidate_coordinates.ndim != 2:
        raise ValueError("Candidate coordinates must be a 2D tensor.")

    if candidate_coordinates.shape[1] != 4:
        raise ValueError("Candidate coordinates must have four columns.")

    if candidate_coordinates.shape[0] == 0:
        raise ValueError("Candidate coordinates cannot be empty.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    device = next(model.parameters(), torch.empty(0)).device
    candidate_coordinates = candidate_coordinates.to(device)

    was_training = model.training
    model.eval()

    residual_batches = []

    try:
        # Do not use torch.no_grad(): second derivatives are required.
        with torch.enable_grad():
            for start in range(0, len(candidate_coordinates), batch_size):
                batch = candidate_coordinates[start:start + batch_size]

                residual = compute_pde_residual(model, batch)

                if not torch.isfinite(residual).all():
                    raise RuntimeError(
                        "Non-finite PDE residual detected during adaptive sampling."
                    )

                residual_batches.append(
                    residual.detach().abs().reshape(-1)
                )
    finally:
        model.train(was_training)

    return torch.cat(residual_batches)


def adaptive_resample_collocation_points(
    model,
    existing_coordinates,
    n_new_points=500,
    n_candidates=2000,
    top_fraction=0.20,
    batch_size=256,
    seed=42,
):
    """
    Add residual-guided collocation points to the existing dataset.

    Candidate points are ranked by absolute PDE residual.
    New points are sampled without replacement from the
    high-residual candidate pool, using residual-weighted
    probabilities.

    Returns:
        updated_coordinates: Tensor containing old and new points.
        statistics: Sampling diagnostics for monitoring.
    """

    if not isinstance(existing_coordinates, torch.Tensor):
        raise TypeError("Existing coordinates must be a torch.Tensor.")

    if existing_coordinates.ndim != 2 or existing_coordinates.shape[1] != 4:
        raise ValueError("Existing coordinates must have shape (N, 4).")

    if len(existing_coordinates) == 0:
        raise ValueError("Existing collocation coordinates cannot be empty.")

    if n_new_points <= 0:
        raise ValueError("Number of new points must be positive.")

    if n_candidates < n_new_points:
        raise ValueError("Candidate count must be at least the new point count.")

    if not 0.0 < top_fraction <= 1.0:
        raise ValueError("top_fraction must be in the interval (0, 1].")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if not torch.isfinite(existing_coordinates).all():
        raise ValueError("Existing coordinates contain non-finite values.")

    if torch.any(existing_coordinates < 0) or torch.any(existing_coordinates > 1):
        raise ValueError("Existing coordinates must lie inside the normalized domain.")

    candidate_dataframe = generate_collocation_points(
        n_points=n_candidates,
        seed=seed,
    )

    candidate_array = candidate_dataframe[["x", "y", "z", "t"]].to_numpy(
        dtype=np.float32,
        copy=True,
    )

    candidates = torch.tensor(
        candidate_array,
        dtype=existing_coordinates.dtype,
        device=existing_coordinates.device,
    )

    residuals = evaluate_candidate_residuals(
        model=model,
        candidate_coordinates=candidates,
        batch_size=batch_size,
    )

    residual_values = residuals.cpu().numpy()

    pool_size = min(
        n_candidates,
        max(n_new_points, math.ceil(n_candidates * top_fraction)),
    )

    high_residual_indices = np.argpartition(
        residual_values,
        n_candidates - pool_size,
    )[n_candidates - pool_size:]

    high_residual_values = residual_values[high_residual_indices]

    # Small epsilon ensures that zero-residual candidates
    # still have valid sampling probabilities.
    weights = high_residual_values + 1e-12
    probabilities = weights / weights.sum()

    rng = np.random.default_rng(seed)

    selected_indices = rng.choice(
        high_residual_indices,
        size=n_new_points,
        replace=False,
        p=probabilities,
    )

    selected_points = candidates[
        torch.as_tensor(
            selected_indices,
            dtype=torch.long,
            device=candidates.device,
        )
    ]

    combined = torch.cat(
        [existing_coordinates, selected_points],
        dim=0,
    )

    # Remove exact duplicate coordinates while preserving
    # the first occurrence.
    unique_coordinates = torch.unique(
        combined,
        dim=0,
        sorted=False,
    )

    statistics = {
        "candidate_count": int(n_candidates),
        "existing_point_count": int(len(existing_coordinates)),
        "requested_new_points": int(n_new_points),
        "added_unique_points": int(
            len(unique_coordinates) - len(existing_coordinates)
        ),
        "high_residual_pool_size": int(pool_size),
        "mean_candidate_residual": float(residuals.mean().item()),
        "max_candidate_residual": float(residuals.max().item()),
        "mean_selected_residual": float(
            residuals[
                torch.as_tensor(
                    selected_indices,
                    dtype=torch.long,
                    device=residuals.device,
                )
            ].mean().item()
        ),
        "selection_threshold": float(high_residual_values.min()),
    }

    return unique_coordinates, statistics
