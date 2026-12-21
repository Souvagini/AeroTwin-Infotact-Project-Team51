
import numpy as np
import torch

from scientific_ml.data_generation import generate_temperature_data
from scientific_ml.pinn.config import T_REFERENCE, T_HOT_GAS


def prepare_pinn_observations(
    n_samples=5000,
    train_ratio=0.8,
    seed=42,
    checkpoint_path="scientific_ml/models/best_temperature_model.pth",
):
    """
    Prepare Week 1 synthetic observations for Week 2 PINN training.

    Coordinates remain in their original [0, 1] range.
    Temperatures are converted from Kelvin to dimensionless T*.

    The original Week 1 train-validation split is reproduced exactly.
    """

    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")

    if T_HOT_GAS <= T_REFERENCE:
        raise ValueError("T_HOT_GAS must be greater than T_REFERENCE")

    # 1. Reproduce the original Week 1 dataset.
    X, T_kelvin = generate_temperature_data(
        n_samples=n_samples,
        seed=seed,
    )

    # 2. Reproduce the exact Week 1 split.
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)

    split_index = int(n_samples * train_ratio)

    train_indices = indices[:split_index]
    val_indices = indices[split_index:]

    X_train = X[train_indices]
    X_val = X[val_indices]

    T_train_kelvin = T_kelvin[train_indices]
    T_val_kelvin = T_kelvin[val_indices]

    # 3. Verify that the data normalization matches the Week 1 checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    required_keys = {
        "input_mean",
        "input_std",
        "target_mean",
        "target_std",
    }

    missing_keys = required_keys - set(checkpoint.keys())

    if missing_keys:
        raise ValueError(
            f"Checkpoint is missing normalization values: {missing_keys}"
        )

    input_mean = X_train.mean(axis=0)
    input_std = X_train.std(axis=0)
    target_mean = T_train_kelvin.mean(axis=0)
    target_std = T_train_kelvin.std(axis=0)

    comparisons = {
        "input_mean": (input_mean, checkpoint["input_mean"]),
        "input_std": (input_std, checkpoint["input_std"]),
        "target_mean": (target_mean, checkpoint["target_mean"]),
        "target_std": (target_std, checkpoint["target_std"]),
    }

    for name, (calculated, saved) in comparisons.items():
        saved = np.asarray(saved).reshape(calculated.shape)

        if not np.allclose(
            calculated,
            saved,
            rtol=1e-5,
            atol=1e-6,
        ):
            raise ValueError(
                f"{name} does not match the Week 1 checkpoint. "
                "Check the dataset seed, sample count, and train split."
            )

    # 4. Convert Kelvin temperatures to dimensionless T*.
    temperature_scale = T_HOT_GAS - T_REFERENCE

    T_train_star = (
        T_train_kelvin - T_REFERENCE
    ) / temperature_scale

    T_val_star = (
        T_val_kelvin - T_REFERENCE
    ) / temperature_scale

    # 5. Convert raw coordinates and dimensionless targets to tensors.
    data = {
        "X_train_raw": torch.tensor(
            X_train.copy(), dtype=torch.float32
        ),
        "X_val_raw": torch.tensor(
            X_val.copy(), dtype=torch.float32
        ),
        "T_train_star": torch.tensor(
            T_train_star.copy(), dtype=torch.float32
        ),
        "T_val_star": torch.tensor(
            T_val_star.copy(), dtype=torch.float32
        ),
        "T_train_kelvin": torch.tensor(
            T_train_kelvin.copy(), dtype=torch.float32
        ),
        "T_val_kelvin": torch.tensor(
            T_val_kelvin.copy(), dtype=torch.float32
        ),
    }

    return data


if __name__ == "__main__":
    data = prepare_pinn_observations()

    print("PINN SUPERVISED DATA PREPARATION COMPLETED")
    print("------------------------------------------")

    for name, tensor in data.items():
        print(f"{name}: {tuple(tensor.shape)}")

    print("\nTraining temperature range (K):")
    print(
        data["T_train_kelvin"].min().item(),
        "to",
        data["T_train_kelvin"].max().item(),
    )

    print("\nTraining dimensionless temperature range:")
    print(
        data["T_train_star"].min().item(),
        "to",
        data["T_train_star"].max().item(),
    )

    print("\nAll tensors finite:")
    print(
        all(torch.isfinite(tensor).all().item()
            for tensor in data.values())
    )
