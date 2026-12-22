import torch

from scientific_ml.pinn.model import PINNTemperatureModel
from scientific_ml.pinn.physics_loss import compute_pde_loss
from scientific_ml.pinn.initial_condition import (
    compute_initial_condition_loss,
)
from scientific_ml.pinn.boundary_loss import (
    compute_boundary_condition_loss,
)
from scientific_ml.pinn.combined_loss import (
    compute_data_loss,
    compute_combined_loss,
)


def test_complete_combined_pinn_loss_backpropagation():

    torch.manual_seed(42)

    model = PINNTemperatureModel(
        hidden_layers=(16, 16),
        activation="tanh",
    )

    parameters = list(model.parameters())

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
    )

    # --------------------------------------------------
    # 1. SUPERVISED DATA
    # --------------------------------------------------

    X_train = torch.rand(8, 4) * 0.8 + 0.1
    T_train = torch.full((8, 1), 0.25)

    predictions = model.predict_temperature(X_train)

    data_loss = compute_data_loss(
        predictions,
        T_train,
    )

    # --------------------------------------------------
    # 2. PDE PHYSICS LOSS
    # --------------------------------------------------

    collocation_coordinates = torch.rand(8, 4) * 0.8 + 0.1

    physics_loss = compute_pde_loss(
        model,
        collocation_coordinates,
    )

    # --------------------------------------------------
    # 3. INITIAL CONDITION LOSS
    # --------------------------------------------------

    initial_coordinates = torch.rand(6, 4) * 0.8 + 0.1

    initial_loss = compute_initial_condition_loss(
        model,
        initial_coordinates,
    )

    # --------------------------------------------------
    # 4. BOUNDARY CONDITION LOSSES
    # --------------------------------------------------

    gas_coordinates = torch.tensor([
        [1.0, 0.2, 0.3, 0.2],
        [1.0, 0.5, 0.6, 0.3],
    ])

    gas_normals = torch.tensor([
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])

    coolant_coordinates = torch.tensor([
        [0.0, 0.3, 0.4, 0.2],
        [0.0, 0.6, 0.7, 0.3],
    ])

    coolant_normals = torch.tensor([
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
    ])

    root_coordinates = torch.tensor([
        [0.2, 0.3, 0.0, 0.2],
        [0.5, 0.6, 0.0, 0.3],
    ])

    tip_coordinates = torch.tensor([
        [0.2, 0.3, 1.0, 0.2],
        [0.5, 0.6, 1.0, 0.3],
    ])

    tip_normals = torch.tensor([
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ])

    boundary_losses = compute_boundary_condition_loss(
        model=model,
        hot_gas_coordinates=gas_coordinates,
        hot_gas_normals=gas_normals,
        coolant_coordinates=coolant_coordinates,
        coolant_normals=coolant_normals,
        root_coordinates=root_coordinates,
        tip_coordinates=tip_coordinates,
        tip_normals=tip_normals,
        Bi_g=1.0,
        Bi_c=1.0,
        T_c_star=0.0,
        T_root_star=0.0,
    )

    boundary_loss = boundary_losses[
        "boundary_condition_loss"
    ]

    # --------------------------------------------------
    # 5. COMBINE ALL FOUR LOSS COMPONENTS
    # --------------------------------------------------

    losses = compute_combined_loss(
        data_loss=data_loss,
        physics_loss=physics_loss,
        initial_condition_loss=initial_loss,
        boundary_condition_loss=boundary_loss,
        lambda_physics=1.0,
        lambda_initial=1.0,
        lambda_boundary=1.0,
    )

    total_loss = losses["total_loss"]

    # --------------------------------------------------
    # 6. CHECK FINITE LOSS VALUES
    # --------------------------------------------------

    for name, loss in losses.items():

        assert torch.isfinite(loss).all(), (
            f"{name} contains non-finite values."
        )

    # --------------------------------------------------
    # 7. VERIFY EACH LOSS CONTRIBUTES GRADIENTS
    # --------------------------------------------------

    individual_losses = {
        "data": data_loss,
        "physics": physics_loss,
        "initial": initial_loss,
        "boundary": boundary_loss,
    }

    for name, loss in individual_losses.items():

        gradients = torch.autograd.grad(
            loss,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )

        valid_gradients = [
            gradient
            for gradient in gradients
            if gradient is not None
        ]

        assert valid_gradients, (
            f"{name} loss did not reach model parameters."
        )

        assert all(
            torch.isfinite(gradient).all()
            for gradient in valid_gradients
        ), f"{name} produced non-finite gradients."

        assert any(
            torch.count_nonzero(gradient).item() > 0
            for gradient in valid_gradients
        ), f"{name} produced only zero gradients."

    # --------------------------------------------------
    # 8. BACKPROPAGATION
    # --------------------------------------------------

    optimizer.zero_grad()

    total_loss.backward()

    model_gradients = [
        parameter.grad
        for parameter in parameters
        if parameter.grad is not None
    ]

    assert model_gradients, (
        "Combined loss did not produce model gradients."
    )

    assert all(
        torch.isfinite(gradient).all()
        for gradient in model_gradients
    )

    # --------------------------------------------------
    # 9. VERIFY OPTIMIZER UPDATE
    # --------------------------------------------------

    parameters_before = [
        parameter.detach().clone()
        for parameter in parameters
    ]

    optimizer.step()

    parameters_changed = any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            parameters_before,
            parameters,
        )
    )

    assert parameters_changed, (
        "Optimizer did not update model parameters."
    )
