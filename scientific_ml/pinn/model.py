
import torch
import torch.nn as nn

from scientific_ml.temperature_model import TemperatureNN


class PINNTemperatureModel(nn.Module):
    """
    Physical PINN model for AeroTwin.

    Inputs:
        x*, y*, z*, t* (dimensionless coordinates)

    Output:
        T* (dimensionless temperature)

    The model uses a fresh network rather than assuming
    that Week 1 synthetic checkpoint weights are physical.
    """

    def __init__(
        self,
        input_features=4,
        hidden_layers=(64, 64, 64),
        output_features=1,
        activation="tanh",
    ):
        super().__init__()

        self.network = TemperatureNN(
            input_features=input_features,
            hidden_layers=hidden_layers,
            output_features=output_features,
            activation=activation,
        )

    def forward(self, coordinates):
        if coordinates.ndim != 2 or coordinates.shape[1] != 4:
            raise ValueError(
                "Coordinates must have shape (N, 4): x*, y*, z*, t*."
            )

        return self.network(coordinates)

    def predict_temperature(self, coordinates):
        """
        Return dimensionless temperature T*.

        Physical temperature can be recovered using:
        T = T0 + T* * (Tg - T0).
        """
        return self.forward(coordinates)
