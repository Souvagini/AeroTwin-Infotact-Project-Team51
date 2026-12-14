
import numpy as np


def generate_temperature_data(n_samples=5000, seed=42):
    """
    Generate synthetic spatiotemporal temperature data.

    Inputs:
        x, y, z: normalized spatial coordinates
        t: normalized time

    Output:
        X: Input features (n_samples, 4)
        T: Temperature targets (n_samples, 1)
    """

    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    rng = np.random.default_rng(seed)

    # Generate random spatial and temporal coordinates
    x = rng.uniform(0, 1, n_samples)
    y = rng.uniform(0, 1, n_samples)
    z = rng.uniform(0, 1, n_samples)
    t = rng.uniform(0, 1, n_samples)

    # Combine input features
    X = np.column_stack((x, y, z, t))

    # Simulate a localized temperature hotspot
    hotspot = 120 * np.exp(
        -(
            ((x - 0.65) ** 2) / 0.08
            + ((y - 0.50) ** 2) / 0.12
            + ((z - 0.35) ** 2) / 0.10
        )
    )

    # Spatial temperature variation
    spatial_variation = 15 * x - 8 * y + 5 * z

    # Temporal temperature variation
    temporal_variation = (
        10 * np.sin(2 * np.pi * t) * np.exp(-z)
    )

    # Final temperature calculation
    T = 300 + hotspot + spatial_variation + temporal_variation

    T = T.reshape(-1, 1)

    return X.astype(np.float32), T.astype(np.float32)


if __name__ == "__main__":

    X, T = generate_temperature_data()

    print("DATA GENERATION COMPLETED")
    print("--------------------------------")
    print("Input shape:", X.shape)
    print("Target shape:", T.shape)
    print("Temperature minimum:", T.min(), "K")
    print("Temperature maximum:", T.max(), "K")
    print("Temperature mean:", T.mean(), "K")
