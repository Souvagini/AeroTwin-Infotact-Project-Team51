
import torch


def compute_temperature_derivatives(model, coordinates):
    """
    Calculate first and second derivatives of dimensionless
    temperature T* using PyTorch Autograd.

    Coordinate order: x*, y*, z*, t*.

    Returns:
        temperature: Dimensionless temperature T*.
        T_x, T_y, T_z: First spatial derivatives.
        T_t: First temporal derivative.
        T_xx, T_yy, T_zz: Second spatial derivatives.
    """

    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError("Coordinates must have shape (N, 4).")

    if coordinates.shape[0] == 0:
        raise ValueError("Coordinates cannot be empty.")

    coordinates = coordinates.detach().clone()
    coordinates.requires_grad_(True)

    temperature = model.predict_temperature(coordinates)

    first_derivatives = torch.autograd.grad(
        outputs=temperature,
        inputs=coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
        retain_graph=True,
    )[0]

    T_x = first_derivatives[:, 0:1]
    T_y = first_derivatives[:, 1:2]
    T_z = first_derivatives[:, 2:3]
    T_t = first_derivatives[:, 3:4]

    second_x = torch.autograd.grad(
        outputs=T_x,
        inputs=coordinates,
        grad_outputs=torch.ones_like(T_x),
        create_graph=True,
        retain_graph=True,
    )[0]

    second_y = torch.autograd.grad(
        outputs=T_y,
        inputs=coordinates,
        grad_outputs=torch.ones_like(T_y),
        create_graph=True,
        retain_graph=True,
    )[0]

    second_z = torch.autograd.grad(
        outputs=T_z,
        inputs=coordinates,
        grad_outputs=torch.ones_like(T_z),
        create_graph=True,
        retain_graph=True,
    )[0]

    return {
        "temperature": temperature,
        "T_x": T_x,
        "T_y": T_y,
        "T_z": T_z,
        "T_t": T_t,
        "T_xx": second_x[:, 0:1],
        "T_yy": second_y[:, 1:2],
        "T_zz": second_z[:, 2:3],
    }
