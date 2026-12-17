
import numpy as np
import torch

from scientific_ml.pinn.config import (
    SPACE_MIN,
    SPACE_MAX,
    TIME_MIN,
    TIME_MAX,
)


def generate_boundary_points(n_points=500, seed=42):
    """
    Generate temporary boundary points for cuboid-based PINN testing.

    Coordinate order: x, y, z, t

    Temporary face mapping:
        x = SPACE_MIN[0] : hot-gas boundary
        x = SPACE_MAX[0] : coolant boundary
        y = SPACE_MIN[1] : root boundary
        y = SPACE_MAX[1] : tip boundary

    All normals point outward from the cuboid.

    This is a numerical testing geometry, not the
    actual turbine blade geometry.
    """

    if n_points <= 0:
        raise ValueError("n_points must be positive.")

    rng = np.random.default_rng(seed)

    def sample_face(axis, value, normal):
        points = np.zeros((n_points, 4), dtype=np.float32)

        for dim in range(3):
            points[:, dim] = rng.uniform(
                SPACE_MIN[dim],
                SPACE_MAX[dim],
                n_points
            )

        points[:, axis] = value

        points[:, 3] = rng.uniform(
            TIME_MIN,
            TIME_MAX,
            n_points
        )

        normals = np.tile(
            np.asarray(normal, dtype=np.float32),
            (n_points, 1)
        )

        return (
            torch.tensor(points, dtype=torch.float32),
            torch.tensor(normals, dtype=torch.float32)
        )

    boundaries = {
        "gas": sample_face(
            axis=0,
            value=SPACE_MIN[0],
            normal=(-1, 0, 0)
        ),

        "coolant": sample_face(
            axis=0,
            value=SPACE_MAX[0],
            normal=(1, 0, 0)
        ),

        "root": sample_face(
            axis=1,
            value=SPACE_MIN[1],
            normal=(0, -1, 0)
        ),

        "tip": sample_face(
            axis=1,
            value=SPACE_MAX[1],
            normal=(0, 1, 0)
        ),
    }

    return boundaries


if __name__ == "__main__":

    boundary_data = generate_boundary_points()

    for name, (coordinates, normals) in boundary_data.items():
        print(f"\n{name.upper()} BOUNDARY")
        print("Coordinates:", coordinates.shape)
        print("Normals:", normals.shape)
        print("Sample coordinate:", coordinates[0])
        print("Outward normal:", normals[0])
