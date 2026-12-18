
import copy
import random

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from scientific_ml.pinn.config import (
    RANDOM_SEED,
    OUTPUT_DIR,
)

from scientific_ml.pinn.model import PINNTemperatureModel

from scientific_ml.pinn.collocation import (
    generate_collocation_points,
)

from scientific_ml.pinn.boundary_points import (
    generate_boundary_points,
)

from scientific_ml.pinn.physics_loss import (
    compute_pde_loss,
)

from scientific_ml.pinn.initial_condition import (
    compute_initial_condition_loss,
)

from scientific_ml.pinn.boundary_loss import (
    compute_boundary_condition_loss,
)

from scientific_ml.pinn.combined_loss import (
    compute_combined_loss,
)


# --------------------------------------------------
# TRAINING CONFIGURATION
# --------------------------------------------------

N_COLLOCATION = 1000
N_INITIAL = 200
N_BOUNDARY = 200

EPOCHS = 500
LEARNING_RATE = 0.001

LAMBDA_PHYSICS = 1.0
LAMBDA_INITIAL = 1.0
LAMBDA_BOUNDARY = 1.0

# Temporary software-testing parameters only.
# Replace with finalized physical parameters later.

BI_G = 1.0
BI_C = 0.5

T_C_STAR = 0.2
T_ROOT_STAR = 0.3


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed=RANDOM_SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

def prepare_training_data(device):

    print("\nGenerating collocation points...")

    dataframe = generate_collocation_points(
        n_points=N_COLLOCATION,
        seed=RANDOM_SEED,
    )

    collocation_coordinates = torch.tensor(
        dataframe[["x", "y", "z", "t"]].values,
        dtype=torch.float32,
        device=device,
    )

    # Generate initial-condition points.
    initial_coordinates = collocation_coordinates[
        :N_INITIAL
    ].clone()

    initial_coordinates[:, 3] = 0.0

    # Generate four boundary datasets.
    boundaries = generate_boundary_points(
        n_points=N_BOUNDARY,
        seed=RANDOM_SEED,
    )

    # Move boundary tensors to selected device.
    for name in boundaries:

        coordinates, normals = boundaries[name]

        boundaries[name] = (
            coordinates.to(device),
            normals.to(device),
        )

    print("Collocation points:", collocation_coordinates.shape)
    print("Initial points:", initial_coordinates.shape)

    for name, (coordinates, normals) in boundaries.items():

        print(
            f"{name} boundary:",
            coordinates.shape,
            normals.shape,
        )

    return (
        collocation_coordinates,
        initial_coordinates,
        boundaries,
    )


# --------------------------------------------------
# TRAINING FUNCTION
# --------------------------------------------------

def train_pinn():

    set_seed()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nAEROTWIN PINN TRAINING")
    print("----------------------")
    print("Device:", device)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)

    # Initialize fresh PINN.
    model = PINNTemperatureModel().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    (
        collocation_coordinates,
        initial_coordinates,
        boundaries,
    ) = prepare_training_data(device)

    history = []

    best_loss = float("inf")
    best_epoch = 0
    best_state = None

    print("\nStarting PINN training...\n")

    for epoch in range(1, EPOCHS + 1):

        model.train()

        optimizer.zero_grad()

        # 1. Interior PDE loss.
        physics_loss = compute_pde_loss(
            model,
            collocation_coordinates,
        )

        # 2. Initial-condition loss.
        initial_loss = compute_initial_condition_loss(
            model,
            initial_coordinates,
        )

        # 3. Four boundary-condition losses.
        boundary_losses = compute_boundary_condition_loss(
            model=model,

            hot_gas_coordinates=boundaries["gas"][0],
            hot_gas_normals=boundaries["gas"][1],

            coolant_coordinates=boundaries["coolant"][0],
            coolant_normals=boundaries["coolant"][1],

            root_coordinates=boundaries["root"][0],

            tip_coordinates=boundaries["tip"][0],
            tip_normals=boundaries["tip"][1],

            Bi_g=BI_G,
            Bi_c=BI_C,
            T_c_star=T_C_STAR,
            T_root_star=T_ROOT_STAR,
        )

        boundary_loss = boundary_losses[
            "boundary_condition_loss"
        ]

        # No trusted supervised observations are available.
        # Use zero data loss to preserve the existing API.
        data_loss = torch.zeros(
            (),
            dtype=physics_loss.dtype,
            device=device,
        )

        # 4. Combine the three active PINN losses.
        losses = compute_combined_loss(
            data_loss=data_loss,
            physics_loss=physics_loss,
            initial_condition_loss=initial_loss,
            boundary_condition_loss=boundary_loss,

            lambda_physics=LAMBDA_PHYSICS,
            lambda_initial=LAMBDA_INITIAL,
            lambda_boundary=LAMBDA_BOUNDARY,
        )

        total_loss = losses["total_loss"]

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Non-finite loss at epoch {epoch}."
            )

        # 5. Backpropagation.
        total_loss.backward()

        optimizer.step()

        # Record training history.
        record = {
            "epoch": epoch,
            "total_loss": total_loss.item(),
            "physics_loss": physics_loss.item(),
            "initial_loss": initial_loss.item(),
            "boundary_loss": boundary_loss.item(),
            "hot_gas_loss": boundary_losses["hot_gas_loss"].item(),
            "coolant_loss": boundary_losses["coolant_loss"].item(),
            "root_loss": boundary_losses["root_loss"].item(),
            "tip_loss": boundary_losses["tip_loss"].item(),
        }

        history.append(record)

        current_loss = total_loss.item()

        if current_loss < best_loss:

            best_loss = current_loss
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

        if epoch == 1 or epoch % 50 == 0:

            print(
                f"Epoch [{epoch}/{EPOCHS}] "
                f"Total: {current_loss:.8f} | "
                f"PDE: {physics_loss.item():.8f} | "
                f"IC: {initial_loss.item():.8f} | "
                f"BC: {boundary_loss.item():.8f}"
            )

    # --------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------

    checkpoint_path = OUTPUT_DIR / "best_pinn_model.pth"

    torch.save(
        {
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_loss": best_loss,
            "model_config": {
                "input_features": 4,
                "hidden_layers": (64, 64, 64),
                "output_features": 1,
                "activation": "tanh",
            },
            "training_parameters": {
                "epochs": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "Bi_g": BI_G,
                "Bi_c": BI_C,
                "T_c_star": T_C_STAR,
                "T_root_star": T_ROOT_STAR,
            },
        },
        checkpoint_path,
    )

    # --------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------

    history_dataframe = pd.DataFrame(history)

    history_path = OUTPUT_DIR / "training_history.csv"

    history_dataframe.to_csv(
        history_path,
        index=False,
    )

    # --------------------------------------------------
    # PLOT TRAINING LOSSES
    # --------------------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["total_loss"],
        label="Total Loss",
    )

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["physics_loss"],
        label="PDE Loss",
    )

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["initial_loss"],
        label="Initial Condition Loss",
    )

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["boundary_loss"],
        label="Boundary Condition Loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("AeroTwin PINN Training Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plot_path = OUTPUT_DIR / "training_loss.png"

    plt.savefig(
        plot_path,
        dpi=300,
    )

    plt.close()

    # --------------------------------------------------
    # TRAINING SUMMARY
    # --------------------------------------------------

    print("\nPINN TRAINING COMPLETED")
    print("-----------------------")

    print("Best epoch:", best_epoch)
    print("Best training loss:", best_loss)

    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)
    print("Training plot:", plot_path)

    return model, history_dataframe


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    train_pinn()
