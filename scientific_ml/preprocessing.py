
import numpy as np
import torch

from .data_generation import generate_temperature_data


def prepare_temperature_data(
    n_samples=5000,
    train_ratio=0.8,
    seed=42
):
    """
    Generate, split, normalize and convert temperature data
    into PyTorch tensors.
    """

    # 1. Generate synthetic dataset
    X, T = generate_temperature_data(
        n_samples=n_samples,
        seed=seed
    )

    # 2. Shuffle and split into training and validation sets
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)

    split_index = int(n_samples * train_ratio)

    train_indices = indices[:split_index]
    val_indices = indices[split_index:]

    X_train = X[train_indices]
    X_val = X[val_indices]

    T_train = T[train_indices]
    T_val = T[val_indices]

    # 3. Calculate normalization statistics using training data only
    X_mean = X_train.mean(axis=0)
    X_std = X_train.std(axis=0)

    T_mean = T_train.mean(axis=0)
    T_std = T_train.std(axis=0)

    # Prevent division by zero
    X_std = np.where(X_std < 1e-8, 1.0, X_std)
    T_std = np.where(T_std < 1e-8, 1.0, T_std)

    # 4. Normalize training and validation data
    X_train_norm = (X_train - X_mean) / X_std
    X_val_norm = (X_val - X_mean) / X_std

    T_train_norm = (T_train - T_mean) / T_std
    T_val_norm = (T_val - T_mean) / T_std

    # 5. Convert NumPy arrays into PyTorch tensors
    X_train_tensor = torch.tensor(
        X_train_norm, dtype=torch.float32
    )

    X_val_tensor = torch.tensor(
        X_val_norm, dtype=torch.float32
    )

    T_train_tensor = torch.tensor(
        T_train_norm, dtype=torch.float32
    )

    T_val_tensor = torch.tensor(
        T_val_norm, dtype=torch.float32
    )

    return {
        "X_train": X_train_tensor,
        "X_val": X_val_tensor,
        "T_train": T_train_tensor,
        "T_val": T_val_tensor,
        "X_mean": X_mean,
        "X_std": X_std,
        "T_mean": T_mean,
        "T_std": T_std
    }


if __name__ == "__main__":

    data = prepare_temperature_data()

    print("\nDATA PREPROCESSING COMPLETED")

    print("\nTraining inputs:", data["X_train"].shape)
    print("Validation inputs:", data["X_val"].shape)

    print("Training targets:", data["T_train"].shape)
    print("Validation targets:", data["T_val"].shape)

    print("\nNormalized training input mean:",
          data["X_train"].mean(dim=0))

    print("Normalized training target mean:",
          data["T_train"].mean().item())

    print("\nAll tensors are ready for PyTorch training!")
