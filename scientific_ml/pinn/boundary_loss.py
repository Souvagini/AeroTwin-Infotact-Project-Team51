
import torch
import torch.nn.functional as F


def _normal_derivative(model, coordinates, normals):
    """
    Calculate the spatial normal derivative of dimensionless
    temperature T* using PyTorch Autograd.

    Normals must be outward unit normals with shape (N, 3).
    Coordinate order: x*, y*, z*, t*.
    """

    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError("Coordinates must have shape (N, 4).")

    if coordinates.shape[0] == 0:
        raise ValueError("Boundary coordinates cannot be empty.")

    if normals.ndim != 2 or normals.shape[1] != 3:
        raise ValueError("Normals must have shape (N, 3).")

    if normals.shape[0] != coordinates.shape[0]:
        raise ValueError("Normals and coordinates must have equal rows.")

    coordinates = coordinates.detach().clone()
    coordinates.requires_grad_(True)

    normals = normals.to(
        device=coordinates.device,
        dtype=coordinates.dtype,
    )

    temperature = model.predict_temperature(coordinates)

    gradients = torch.autograd.grad(
        outputs=temperature,
        inputs=coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
        retain_graph=True,
    )[0]

    spatial_gradients = gradients[:, :3]

    return torch.sum(
        spatial_gradients * normals,
        dim=1,
        keepdim=True,
    ), temperature


def compute_boundary_condition_loss(
    model,
    hot_gas_coordinates,
    hot_gas_normals,
    coolant_coordinates,
    coolant_normals,
    root_coordinates,
    tip_coordinates,
    tip_normals,
    Bi_g,
    Bi_c,
    T_c_star,
    T_root_star,
):
    """
    Calculate the four dimensionless boundary-condition losses.

    Bi_g: Hot-gas Biot number.
    Bi_c: Coolant Biot number.
    T_c_star: Dimensionless coolant temperature.
    T_root_star: Dimensionless root temperature.

    All numerical parameters must be finalized from the
    mathematical model before physical training.
    """

    # 1. Hot-gas convection boundary
    gas_derivative, gas_temperature = _normal_derivative(
        model,
        hot_gas_coordinates,
        hot_gas_normals,
    )

    Bi_g = torch.as_tensor(
        Bi_g,
        dtype=gas_temperature.dtype,
        device=gas_temperature.device,
    )

    gas_residual = (
        -gas_derivative
        - Bi_g * (gas_temperature - 1.0)
    )

    gas_loss = F.mse_loss(
        gas_residual,
        torch.zeros_like(gas_residual),
    )

    # 2. Coolant convection boundary
    coolant_derivative, coolant_temperature = _normal_derivative(
        model,
        coolant_coordinates,
        coolant_normals,
    )

    Bi_c = torch.as_tensor(
        Bi_c,
        dtype=coolant_temperature.dtype,
        device=coolant_temperature.device,
    )

    T_c_star = torch.as_tensor(
        T_c_star,
        dtype=coolant_temperature.dtype,
        device=coolant_temperature.device,
    )

    coolant_residual = (
        -coolant_derivative
        - Bi_c * (coolant_temperature - T_c_star)
    )

    coolant_loss = F.mse_loss(
        coolant_residual,
        torch.zeros_like(coolant_residual),
    )

    # 3. Fixed root temperature boundary
    if root_coordinates.ndim != 2 or root_coordinates.shape[1] != 4:
        raise ValueError("Root coordinates must have shape (N, 4).")

    if root_coordinates.shape[0] == 0:
        raise ValueError("Root coordinates cannot be empty.")

    root_temperature = model.predict_temperature(root_coordinates)

    T_root_star = torch.as_tensor(
        T_root_star,
        dtype=root_temperature.dtype,
        device=root_temperature.device,
    )

    root_residual = root_temperature - T_root_star

    root_loss = F.mse_loss(
        root_residual,
        torch.zeros_like(root_residual),
    )

    # 4. Insulated blade tip
    tip_derivative, tip_temperature = _normal_derivative(
        model,
        tip_coordinates,
        tip_normals,
    )

    tip_residual = tip_derivative

    tip_loss = F.mse_loss(
        tip_residual,
        torch.zeros_like(tip_residual),
    )

    # Total boundary-condition loss
    total_boundary_loss = (
        gas_loss
        + coolant_loss
        + root_loss
        + tip_loss
    )

    return {
        "boundary_condition_loss": total_boundary_loss,
        "hot_gas_loss": gas_loss,
        "coolant_loss": coolant_loss,
        "root_loss": root_loss,
        "tip_loss": tip_loss,
    }
