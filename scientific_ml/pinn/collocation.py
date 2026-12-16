
import numpy as np
import pandas as pd

from .config import (
    RANDOM_SEED,
    N_COLLOCATION_POINTS,
    OUTPUT_DIR,
)
from .domain import create_geometry_time


def generate_collocation_points(
    n_points=N_COLLOCATION_POINTS,
    seed=RANDOM_SEED,
):
    """Generate normalized spatiotemporal collocation points."""

    if n_points <= 0:
        raise ValueError("Number of points must be positive")

    np.random.seed(seed)

    geometry_time = create_geometry_time()

    points = geometry_time.random_points(n_points)

    columns = ["x", "y", "z", "t"]

    return pd.DataFrame(points, columns=columns)


def save_collocation_points(data):
    """Save collocation points to CSV."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "collocation_points.csv"

    data.to_csv(output_path, index=False)

    return output_path


if __name__ == "__main__":

    points = generate_collocation_points()

    output_path = save_collocation_points(points)

    print("COLLOCATION POINT GENERATION COMPLETED")
    print("--------------------------------------")
    print("Number of points:", len(points))
    print("Columns:", list(points.columns))
    print("Minimum coordinates:")
    print(points.min())
    print("Maximum coordinates:")
    print(points.max())
    print("CSV saved at:", output_path)
