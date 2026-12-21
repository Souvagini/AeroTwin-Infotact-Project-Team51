
from pathlib import Path

import torch
import torch.nn as nn

from scientific_ml.temperature_model import TemperatureNN
from scientific_ml.pinn.config import (
    T_REFERENCE,
    T_HOT_GAS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

WEEK1_CHECKPOINT = (
    PROJECT_ROOT
    / "scientific_ml"
    / "models"
    / "best_temperature_model.pth"
)


class PretrainedPINNTemperatureModel(nn.Module):
    """
    Week 2 PINN initialized using the Week 1 pretrained model.

    Input:
        Dimensionless coordinates (x*, y*, z*, t*).

    Output:
        Dimensionless temperature T*.

    The Week 1 input and output normalization statistics
    are restored from its saved checkpoint.

    All transformations remain differentiable for Autograd.
    """

    def __init__(self, checkpoint_path=WEEK1_CHECKPOINT):

        super().__init__()

        if T_HOT_GAS <= T_REFERENCE:
            raise ValueError(
                "T_HOT_GAS must be greater than T_REFERENCE."
            )

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Week 1 checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        required_keys = {
            "model_state_dict",
            "input_mean",
            "input_std",
            "target_mean",
            "target_std",
        }

        missing_keys = required_keys - set(checkpoint)

        if missing_keys:
            raise ValueError(
                f"Checkpoint missing required keys: {missing_keys}"
            )

        # Reconstruct the exact Week 1 architecture.
        self.network = TemperatureNN(
            input_features=4,
            hidden_layers=(64, 64, 64),
            output_features=1,
            activation="tanh",
        )

        # Restore pretrained Week 1 weights.
        self.network.load_state_dict(
            checkpoint["model_state_dict"]
        )

        # Restore Week 1 normalization statistics.
        self.register_buffer(
            "input_mean",
            torch.as_tensor(
                checkpoint["input_mean"],
                dtype=torch.float32,
            ).reshape(1, 4),
        )

        self.register_buffer(
            "input_std",
            torch.as_tensor(
                checkpoint["input_std"],
                dtype=torch.float32,
            ).reshape(1, 4),
        )

        self.register_buffer(
            "target_mean",
            torch.as_tensor(
                checkpoint["target_mean"],
                dtype=torch.float32,
            ).reshape(1, 1),
        )

        self.register_buffer(
            "target_std",
            torch.as_tensor(
                checkpoint["target_std"],
                dtype=torch.float32,
            ).reshape(1, 1),
        )

        if torch.any(self.input_std <= 0):
            raise ValueError("Input standard deviations must be positive.")

        if torch.any(self.target_std <= 0):
            raise ValueError("Target standard deviation must be positive.")

        self.temperature_reference = float(T_REFERENCE)

        self.temperature_scale = float(
            T_HOT_GAS - T_REFERENCE
        )

        print("Week 1 pretrained checkpoint loaded.")
        print("Best Week 1 epoch:", checkpoint.get("epoch"))
        print("Week 1 validation loss:", checkpoint.get("best_val_loss"))

    def forward(self, coordinates):

        if coordinates.ndim != 2 or coordinates.shape[1] != 4:
            raise ValueError(
                "Coordinates must have shape (N, 4)."
            )

        if coordinates.shape[0] == 0:
            raise ValueError("Coordinates cannot be empty.")

        # Convert Week 2 dimensionless coordinates into
        # Week 1 normalized network inputs.
        normalized_inputs = (
            coordinates - self.input_mean
        ) / self.input_std

        # Week 1 network predicts standardized temperature.
        normalized_temperature = self.network(
            normalized_inputs
        )

        # Recover physical temperature in Kelvin.
        temperature_kelvin = (
            normalized_temperature * self.target_std
            + self.target_mean
        )

        # Convert Kelvin into Week 2 dimensionless temperature.
        dimensionless_temperature = (
            temperature_kelvin - self.temperature_reference
        ) / self.temperature_scale

        return dimensionless_temperature

    def predict_temperature(self, coordinates):
        """
        Return dimensionless temperature T*.

        Keeps the computational graph intact for
        first- and second-order PyTorch Autograd derivatives.
        """
        return self.forward(coordinates)
