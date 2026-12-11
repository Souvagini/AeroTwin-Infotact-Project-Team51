
import torch
import torch.nn as nn


class TemperatureNN(nn.Module):
    """
    Neural network for spatiotemporal temperature prediction.

    Inputs: x, y, z, t
    Output: predicted temperature T
    """

    def __init__(
        self,
        input_features=4,
        hidden_layers=(64, 64, 64),
        output_features=1,
        activation="tanh"
    ):
        super().__init__()

        activations = {
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
            "sigmoid": nn.Sigmoid
        }

        if activation not in activations:
            raise ValueError(f"Unsupported activation: {activation}")

        layers = []
        previous_features = input_features

        for neurons in hidden_layers:
            layers.append(nn.Linear(previous_features, neurons))
            layers.append(activations[activation]())
            previous_features = neurons

        layers.append(nn.Linear(previous_features, output_features))

        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        if inputs.ndim != 2 or inputs.shape[1] != 4:
            raise ValueError("Input must have shape (N, 4): x, y, z, t")

        return self.network(inputs)
