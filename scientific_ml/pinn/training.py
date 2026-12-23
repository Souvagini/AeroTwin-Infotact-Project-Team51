import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from scientific_ml.pinn.config import (
    RANDOM_SEED,
    OUTPUT_DIR,
    BI_G,
    BI_C,
    T_C_STAR,
    T_ROOT_STAR,
    VOLUMETRIC_HEAT_SOURCE,
)

from scientific_ml.pinn.pretrained_model import (
    PretrainedPINNTemperatureModel,
)

from scientific_ml.pinn.supervised_data import (
    prepare_pinn_observations,
)

from scientific_ml.pinn.collocation import (
    generate_collocation_points,
)

from scientific_ml.pinn.adaptive_collocation import (
    adaptive_resample_collocation_points,
)

from scientific_ml.pinn.boundary_points import (
    generate_boundary_points,
)

from scientific_ml.pinn.physics_loss import (
    compute_batched_pde_loss,
)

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


# --------------------------------------------------
# TRAINING CONFIGURATION
# --------------------------------------------------

N_COLLOCATION = 1000
N_INITIAL = 200
N_BOUNDARY = 200

# Independent, fixed physics-validation points
N_VALIDATION_COLLOCATION = 1000
N_VALIDATION_INITIAL = 200
N_VALIDATION_BOUNDARY = 200

VALIDATION_COLLOCATION_SEED = RANDOM_SEED + 10000
VALIDATION_INITIAL_SEED = RANDOM_SEED + 15000
VALIDATION_BOUNDARY_SEED = RANDOM_SEED + 20000

EPOCHS = 500
LEARNING_RATE = 0.0001

# Configurable combined-loss weights
LAMBDA_DATA = 1.0
LAMBDA_PHYSICS = 1.0
LAMBDA_INITIAL = 1.0
LAMBDA_BOUNDARY = 1.0

# Gradient clipping
GRADIENT_CLIP_NORM = 1.0

# Learning-rate scheduler
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 30
SCHEDULER_THRESHOLD = 1e-6

# Early stopping
EARLY_STOPPING_PATIENCE = 100
EARLY_STOPPING_MIN_DELTA = 1e-6

# Residual-guided adaptive collocation
ADAPTIVE_SAMPLING_ENABLED = True
ADAPTIVE_RESAMPLING_INTERVAL = 50
ADAPTIVE_NEW_POINTS = 250
ADAPTIVE_CANDIDATES = 2000
ADAPTIVE_TOP_FRACTION = 0.20
ADAPTIVE_RESIDUAL_BATCH_SIZE = 256

# Memory-conscious PDE gradient accumulation
PDE_BATCH_SIZE = 256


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
# PHYSICS TRAINING DATA PREPARATION
# --------------------------------------------------

def prepare_training_data(device):

    print("\nGenerating training collocation points...")

    dataframe = generate_collocation_points(
        n_points=N_COLLOCATION,
        seed=RANDOM_SEED,
    )

    collocation_coordinates = torch.tensor(
        dataframe[["x", "y", "z", "t"]].values,
        dtype=torch.float32,
        device=device,
    )

    if len(collocation_coordinates) < N_INITIAL:
        raise ValueError(
            "Not enough collocation points for initial conditions."
        )

    initial_coordinates = collocation_coordinates[
        :N_INITIAL
    ].clone()

    initial_coordinates[:, 3] = 0.0

    boundaries = generate_boundary_points(
        n_points=N_BOUNDARY,
        seed=RANDOM_SEED,
    )

    required_boundaries = {
        "gas",
        "coolant",
        "root",
        "tip",
    }

    if set(boundaries.keys()) != required_boundaries:
        raise ValueError(
            "Boundary generator must return gas, coolant, root and tip."
        )

    for name in boundaries:

        coordinates, normals = boundaries[name]

        boundaries[name] = (
            coordinates.to(device),
            normals.to(device),
        )

    print("Training collocation points:", collocation_coordinates.shape)
    print("Training initial points:", initial_coordinates.shape)

    for name, (coordinates, normals) in boundaries.items():

        print(
            f"Training {name} boundary:",
            coordinates.shape,
            normals.shape,
        )

    return (
        collocation_coordinates,
        initial_coordinates,
        boundaries,
    )


# --------------------------------------------------
# INDEPENDENT PHYSICS VALIDATION DATA
# --------------------------------------------------

def prepare_physics_validation_data(device):

    """
    Generate fixed physics-validation points.

    These points are generated with separate random seeds
    and are not changed by adaptive training resampling.
    """

    print("\nGenerating independent physics-validation points...")

    # Independent interior collocation points
    collocation_dataframe = generate_collocation_points(
        n_points=N_VALIDATION_COLLOCATION,
        seed=VALIDATION_COLLOCATION_SEED,
    )

    validation_collocation = torch.tensor(
        collocation_dataframe[["x", "y", "z", "t"]].values,
        dtype=torch.float32,
        device=device,
    )

    # Independent initial-condition points
    initial_dataframe = generate_collocation_points(
        n_points=N_VALIDATION_INITIAL,
        seed=VALIDATION_INITIAL_SEED,
    )

    validation_initial = torch.tensor(
        initial_dataframe[["x", "y", "z", "t"]].values,
        dtype=torch.float32,
        device=device,
    )

    # Enforce the initial time condition
    validation_initial[:, 3] = 0.0

    # Independent boundary points
    validation_boundaries = generate_boundary_points(
        n_points=N_VALIDATION_BOUNDARY,
        seed=VALIDATION_BOUNDARY_SEED,
    )

    required_boundaries = {
        "gas",
        "coolant",
        "root",
        "tip",
    }

    if set(validation_boundaries.keys()) != required_boundaries:
        raise ValueError(
            "Validation boundary generator must return "
            "gas, coolant, root and tip."
        )

    for name in validation_boundaries:

        coordinates, normals = validation_boundaries[name]

        validation_boundaries[name] = (
            coordinates.to(device),
            normals.to(device),
        )

    print(
        "Validation collocation points:",
        validation_collocation.shape,
    )

    print(
        "Validation initial points:",
        validation_initial.shape,
    )

    for name, (coordinates, normals) in validation_boundaries.items():

        print(
            f"Validation {name} boundary:",
            coordinates.shape,
            normals.shape,
        )

    return (
        validation_collocation,
        validation_initial,
        validation_boundaries,
    )


# --------------------------------------------------
# SUPERVISED VALIDATION
# --------------------------------------------------

def calculate_validation_loss(model, X_val, T_val):

    """
    Calculate supervised validation MSE.

    No parameter gradients are calculated for
    supervised validation observations.
    """

    model.eval()

    with torch.no_grad():

        predictions = model.predict_temperature(X_val)

        validation_loss = compute_data_loss(
            predictions,
            T_val,
        )

    return validation_loss.item()


# --------------------------------------------------
# PHYSICS-AWARE VALIDATION
# --------------------------------------------------

def calculate_physics_validation_losses(
    model,
    X_val,
    T_val,
    validation_collocation,
    validation_initial,
    validation_boundaries,
):
    """
    Calculate the complete validation objective:

        validation_total_loss =
            lambda_data * data_loss
            + lambda_physics * PDE_loss
            + lambda_initial * initial_loss
            + lambda_boundary * boundary_loss

    This function does not call backward() or update
    model parameters.

    Autograd remains enabled for coordinate derivatives
    required by the PDE and boundary-condition losses.
    """

    was_training = model.training

    try:

        model.eval()

        # ----------------------------------------------
        # 1. SUPERVISED VALIDATION LOSS
        # ----------------------------------------------

        validation_loss = calculate_validation_loss(
            model,
            X_val,
            T_val,
        )

        # ----------------------------------------------
        # 2. PDE VALIDATION LOSS
        # ----------------------------------------------

        with torch.enable_grad():

            validation_pde_loss = compute_batched_pde_loss(
                model,
                validation_collocation,
                batch_size=PDE_BATCH_SIZE,
                backward=False,
            )

            # ------------------------------------------
            # 3. INITIAL CONDITION VALIDATION LOSS
            # ------------------------------------------

            validation_initial_loss = (
                compute_initial_condition_loss(
                    model,
                    validation_initial,
                )
            )

            # ------------------------------------------
            # 4. BOUNDARY CONDITION VALIDATION LOSS
            # ------------------------------------------

            validation_boundary_losses = (
                compute_boundary_condition_loss(

                    model=model,

                    hot_gas_coordinates=(
                        validation_boundaries["gas"][0]
                    ),

                    hot_gas_normals=(
                        validation_boundaries["gas"][1]
                    ),

                    coolant_coordinates=(
                        validation_boundaries["coolant"][0]
                    ),

                    coolant_normals=(
                        validation_boundaries["coolant"][1]
                    ),

                    root_coordinates=(
                        validation_boundaries["root"][0]
                    ),

                    tip_coordinates=(
                        validation_boundaries["tip"][0]
                    ),

                    tip_normals=(
                        validation_boundaries["tip"][1]
                    ),

                    Bi_g=BI_G,
                    Bi_c=BI_C,

                    T_c_star=T_C_STAR,
                    T_root_star=T_ROOT_STAR,
                )
            )

            validation_boundary_loss = (
                validation_boundary_losses[
                    "boundary_condition_loss"
                ]
            )

        # ----------------------------------------------
        # 5. WEIGHTED TOTAL VALIDATION LOSS
        # ----------------------------------------------

        validation_total_loss = (

            LAMBDA_DATA * validation_loss

            + LAMBDA_PHYSICS * validation_pde_loss.item()

            + LAMBDA_INITIAL * validation_initial_loss.item()

            + LAMBDA_BOUNDARY * validation_boundary_loss.item()
        )

        validation_metrics = {

            "validation_loss": validation_loss,

            "validation_pde_loss": (
                validation_pde_loss.item()
            ),

            "validation_initial_loss": (
                validation_initial_loss.item()
            ),

            "validation_boundary_loss": (
                validation_boundary_loss.item()
            ),

            "validation_hot_gas_loss": (
                validation_boundary_losses[
                    "hot_gas_loss"
                ].item()
            ),

            "validation_coolant_loss": (
                validation_boundary_losses[
                    "coolant_loss"
                ].item()
            ),

            "validation_root_loss": (
                validation_boundary_losses[
                    "root_loss"
                ].item()
            ),

            "validation_tip_loss": (
                validation_boundary_losses[
                    "tip_loss"
                ].item()
            ),

            "validation_total_loss": (
                validation_total_loss
            ),
        }

        # ----------------------------------------------
        # 6. NUMERICAL VALIDATION
        # ----------------------------------------------

        for name, value in validation_metrics.items():

            if not np.isfinite(value):

                raise RuntimeError(
                    f"Non-finite {name}: {value}"
                )

        return validation_metrics

    finally:

        # Restore the model's original mode
        if was_training:
            model.train()
        else:
            model.eval()


# --------------------------------------------------
# CHECKPOINT METADATA
# --------------------------------------------------

def create_checkpoint_metadata(model, epochs_completed):

    return {

        "epochs_completed": epochs_completed,

        "model_config": {
            "input_features": 4,
            "hidden_layers": (64, 64, 64),
            "output_features": 1,
            "activation": "tanh",
            "initialized_from_week1": True,
        },

        "temperature_scaling": {
            "T_reference": model.temperature_reference,
            "T_hot_gas": (
                model.temperature_reference
                + model.temperature_scale
            ),
        },

        "training_parameters": {

            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "pde_batch_size": PDE_BATCH_SIZE,

            "gradient_clip_norm": GRADIENT_CLIP_NORM,

            "scheduler_factor": SCHEDULER_FACTOR,
            "scheduler_patience": SCHEDULER_PATIENCE,
            "scheduler_threshold": SCHEDULER_THRESHOLD,

            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,

            "lambda_data": LAMBDA_DATA,
            "lambda_physics": LAMBDA_PHYSICS,
            "lambda_initial": LAMBDA_INITIAL,
            "lambda_boundary": LAMBDA_BOUNDARY,

            "Bi_g": BI_G,
            "Bi_c": BI_C,

            "T_c_star": T_C_STAR,
            "T_root_star": T_ROOT_STAR,

            "volumetric_heat_source": VOLUMETRIC_HEAT_SOURCE,
        },

        "physics_validation": {

            "enabled": True,

            "collocation_points": N_VALIDATION_COLLOCATION,
            "initial_points": N_VALIDATION_INITIAL,
            "boundary_points": N_VALIDATION_BOUNDARY,

            "collocation_seed": VALIDATION_COLLOCATION_SEED,
            "initial_seed": VALIDATION_INITIAL_SEED,
            "boundary_seed": VALIDATION_BOUNDARY_SEED,

            "selection_metric": "validation_total_loss",
        },

        "adaptive_sampling": {
            "enabled": ADAPTIVE_SAMPLING_ENABLED,
            "resampling_interval": ADAPTIVE_RESAMPLING_INTERVAL,
            "new_points": ADAPTIVE_NEW_POINTS,
            "candidate_points": ADAPTIVE_CANDIDATES,
            "top_fraction": ADAPTIVE_TOP_FRACTION,
            "residual_batch_size": ADAPTIVE_RESIDUAL_BATCH_SIZE,
        },
    }


# --------------------------------------------------
# TRAINING FUNCTION
# --------------------------------------------------

def train_pinn(output_dir=None):

    """
    Train the integrated AeroTwin PINN.

    The output directory can be overridden to preserve
    previous training experiments.
    """

    set_seed()

    # Use a separate directory for this experiment
    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else OUTPUT_DIR
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nAEROTWIN PINN TRAINING")
    print("----------------------")

    print("Device:", device)
    print("Output directory:", output_dir)
    print("Maximum epochs:", EPOCHS)
    print("Initial learning rate:", LEARNING_RATE)
    print("PDE batch size:", PDE_BATCH_SIZE)

    print("\nCombined loss weights:")
    print("Data:", LAMBDA_DATA)
    print("Physics:", LAMBDA_PHYSICS)
    print("Initial condition:", LAMBDA_INITIAL)
    print("Boundary condition:", LAMBDA_BOUNDARY)

    print("\nPhysical parameters:")
    print("Hot-gas Biot number:", BI_G)
    print("Coolant Biot number:", BI_C)
    print("Coolant dimensionless temperature:", T_C_STAR)
    print("Root dimensionless temperature:", T_ROOT_STAR)
    print("Volumetric heat source:", VOLUMETRIC_HEAT_SOURCE)

    # --------------------------------------------------
    # 1. LOAD PRETRAINED MODEL
    # --------------------------------------------------

    model = PretrainedPINNTemperatureModel().to(device)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nTrainable parameters:", trainable_parameters)

    # --------------------------------------------------
    # 2. PREPARE SUPERVISED OBSERVATIONS
    # --------------------------------------------------

    print("\nPreparing supervised observations...")

    observations = prepare_pinn_observations()

    X_train = observations["X_train_raw"].to(device)
    T_train = observations["T_train_star"].to(device)

    X_val = observations["X_val_raw"].to(device)
    T_val = observations["T_val_star"].to(device)

    print("Training observations:", X_train.shape)
    print("Validation observations:", X_val.shape)

    # --------------------------------------------------
    # 3. PREPARE TRAINING PHYSICS POINTS
    # --------------------------------------------------

    (
        collocation_coordinates,
        initial_coordinates,
        boundaries,
    ) = prepare_training_data(device)

    # --------------------------------------------------
    # 4. PREPARE FIXED PHYSICS VALIDATION POINTS
    # --------------------------------------------------

    (
        validation_collocation,
        validation_initial,
        validation_boundaries,
    ) = prepare_physics_validation_data(device)

    # --------------------------------------------------
    # 5. OPTIMIZER
    # --------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # --------------------------------------------------
    # 6. LEARNING RATE SCHEDULER
    # --------------------------------------------------

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        threshold=SCHEDULER_THRESHOLD,
        threshold_mode="abs",
    )

    history = []
    adaptive_sampling_history = []

    # Best training combined loss (recorded separately)
    best_training_loss = float("inf")
    best_training_epoch = 0

    # Best physics-aware validation checkpoint
    best_pinn_validation_total_loss = float("inf")
    best_pinn_validation_epoch = 0
    best_pinn_state = None

    # Best supervised validation checkpoint
    best_validation_loss = float("inf")
    best_validation_epoch = 0
    best_validation_state = None

    # Early stopping monitors physics-aware validation
    early_stopping_best = float("inf")
    epochs_without_improvement = 0

    epochs_completed = 0

    # --------------------------------------------------
    # 7. TRAINING LOOP
    # --------------------------------------------------

    print("\nStarting integrated PINN training...\n")

    for epoch in range(1, EPOCHS + 1):

        model.train()

        optimizer.zero_grad()

        current_learning_rate = (
            optimizer.param_groups[0]["lr"]
        )

        # ----------------------------------------------
        # A. BATCHED PDE LOSS AND GRADIENT ACCUMULATION
        # ----------------------------------------------

        physics_loss = compute_batched_pde_loss(
            model,
            collocation_coordinates,
            batch_size=PDE_BATCH_SIZE,
            backward=(LAMBDA_PHYSICS != 0.0),
        )

        # The helper accumulates unweighted PDE gradients.
        # Apply the configured physics weight to them.
        if LAMBDA_PHYSICS != 0.0 and LAMBDA_PHYSICS != 1.0:

            for parameter in model.parameters():

                if parameter.grad is not None:
                    parameter.grad.mul_(LAMBDA_PHYSICS)

        # ----------------------------------------------
        # B. SUPERVISED DATA LOSS
        # ----------------------------------------------

        predicted_training_temperature = (
            model.predict_temperature(X_train)
        )

        data_loss = compute_data_loss(
            predicted_training_temperature,
            T_train,
        )

        # ----------------------------------------------
        # C. INITIAL CONDITION LOSS
        # ----------------------------------------------

        initial_loss = compute_initial_condition_loss(
            model,
            initial_coordinates,
        )

        # ----------------------------------------------
        # D. BOUNDARY CONDITION LOSSES
        # ----------------------------------------------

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

        # ----------------------------------------------
        # E. WEIGHTED COMBINED TRAINING LOSS
        # ----------------------------------------------

        losses = compute_combined_loss(

            data_loss=data_loss,
            physics_loss=physics_loss,

            initial_condition_loss=initial_loss,
            boundary_condition_loss=boundary_loss,

            lambda_data=LAMBDA_DATA,
            lambda_physics=LAMBDA_PHYSICS,
            lambda_initial=LAMBDA_INITIAL,
            lambda_boundary=LAMBDA_BOUNDARY,
        )

        total_loss = losses["total_loss"]

        # ----------------------------------------------
        # F. NUMERICAL STABILITY CHECKS
        # ----------------------------------------------

        for name, loss in losses.items():

            if not torch.isfinite(loss).all():

                raise RuntimeError(
                    f"Non-finite {name} at epoch {epoch}."
                )

        current_loss = total_loss.item()

        # ----------------------------------------------
        # G. PHYSICS-AWARE VALIDATION
        # ----------------------------------------------

        validation_metrics = calculate_physics_validation_losses(

            model=model,

            X_val=X_val,
            T_val=T_val,

            validation_collocation=validation_collocation,
            validation_initial=validation_initial,
            validation_boundaries=validation_boundaries,
        )

        validation_loss = validation_metrics[
            "validation_loss"
        ]

        validation_total_loss = validation_metrics[
            "validation_total_loss"
        ]

        # ----------------------------------------------
        # H. SAVE BEST TRAINING LOSS VALUE
        # ----------------------------------------------

        if current_loss < best_training_loss:

            best_training_loss = current_loss
            best_training_epoch = epoch

        # ----------------------------------------------
        # I. SAVE BEST PHYSICS-AWARE PINN CHECKPOINT
        # ----------------------------------------------

        if (
            validation_total_loss
            < best_pinn_validation_total_loss
        ):

            best_pinn_validation_total_loss = (
                validation_total_loss
            )

            best_pinn_validation_epoch = epoch

            best_pinn_state = copy.deepcopy(
                model.state_dict()
            )

        # ----------------------------------------------
        # J. SAVE BEST SUPERVISED VALIDATION CHECKPOINT
        # ----------------------------------------------

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss
            best_validation_epoch = epoch

            best_validation_state = copy.deepcopy(
                model.state_dict()
            )

        # ----------------------------------------------
        # K. BACKPROPAGATION AND OPTIMIZATION
        # ----------------------------------------------

        # PDE gradients have already been accumulated
        # through batch-wise backward propagation.

        # Backpropagate the remaining weighted losses.
        if total_loss.requires_grad:

            total_loss.backward()

        # Clip all accumulated gradients together.
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP_NORM,
        )

        if not torch.isfinite(gradient_norm):

            raise RuntimeError(
                f"Non-finite gradient norm at epoch {epoch}."
            )

        # Perform one optimizer update per epoch.
        optimizer.step()

        # ----------------------------------------------
        # L. ADAPTIVE RESIDUAL-GUIDED COLLOCATION
        # ----------------------------------------------

        if (
            ADAPTIVE_SAMPLING_ENABLED
            and ADAPTIVE_RESAMPLING_INTERVAL > 0
            and epoch % ADAPTIVE_RESAMPLING_INTERVAL == 0
            and epoch < EPOCHS
        ):

            collocation_coordinates, sampling_statistics = (
                adaptive_resample_collocation_points(
                    model=model,
                    existing_coordinates=collocation_coordinates,
                    n_new_points=ADAPTIVE_NEW_POINTS,
                    n_candidates=ADAPTIVE_CANDIDATES,
                    top_fraction=ADAPTIVE_TOP_FRACTION,
                    batch_size=ADAPTIVE_RESIDUAL_BATCH_SIZE,
                    seed=RANDOM_SEED + epoch,
                )
            )

            sampling_statistics["epoch"] = epoch

            adaptive_sampling_history.append(
                sampling_statistics
            )

            print(
                f"Adaptive sampling at epoch {epoch}: "
                f"added "
                f"{sampling_statistics['added_unique_points']} points | "
                f"mean residual "
                f"{sampling_statistics['mean_candidate_residual']:.6g} | "
                f"max residual "
                f"{sampling_statistics['max_candidate_residual']:.6g}"
            )

        # ----------------------------------------------
        # M. LEARNING RATE SCHEDULER
        # ----------------------------------------------

        # Monitor the complete physics-aware validation objective.
        scheduler.step(validation_total_loss)

        # ----------------------------------------------
        # N. EARLY STOPPING
        # ----------------------------------------------

        if (
            validation_total_loss
            < early_stopping_best - EARLY_STOPPING_MIN_DELTA
        ):

            early_stopping_best = validation_total_loss
            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        # ----------------------------------------------
        # O. RECORD TRAINING AND VALIDATION HISTORY
        # ----------------------------------------------

        record = {

            "epoch": epoch,

            "total_loss": current_loss,

            "data_loss": data_loss.item(),
            "validation_loss": validation_loss,

            "physics_loss": physics_loss.item(),
            "initial_loss": initial_loss.item(),
            "boundary_loss": boundary_loss.item(),

            "validation_pde_loss": (
                validation_metrics["validation_pde_loss"]
            ),

            "validation_initial_loss": (
                validation_metrics["validation_initial_loss"]
            ),

            "validation_boundary_loss": (
                validation_metrics["validation_boundary_loss"]
            ),

            "validation_total_loss": validation_total_loss,

            "validation_hot_gas_loss": (
                validation_metrics["validation_hot_gas_loss"]
            ),

            "validation_coolant_loss": (
                validation_metrics["validation_coolant_loss"]
            ),

            "validation_root_loss": (
                validation_metrics["validation_root_loss"]
            ),

            "validation_tip_loss": (
                validation_metrics["validation_tip_loss"]
            ),

            "hot_gas_loss": (
                boundary_losses["hot_gas_loss"].item()
            ),

            "coolant_loss": (
                boundary_losses["coolant_loss"].item()
            ),

            "root_loss": (
                boundary_losses["root_loss"].item()
            ),

            "tip_loss": (
                boundary_losses["tip_loss"].item()
            ),

            "weighted_data_loss": (
                LAMBDA_DATA * data_loss.item()
            ),

            "weighted_physics_loss": (
                LAMBDA_PHYSICS * physics_loss.item()
            ),

            "weighted_initial_loss": (
                LAMBDA_INITIAL * initial_loss.item()
            ),

            "weighted_boundary_loss": (
                LAMBDA_BOUNDARY * boundary_loss.item()
            ),

            "weighted_validation_data_loss": (
                LAMBDA_DATA * validation_loss
            ),

            "weighted_validation_pde_loss": (
                LAMBDA_PHYSICS
                * validation_metrics["validation_pde_loss"]
            ),

            "weighted_validation_initial_loss": (
                LAMBDA_INITIAL
                * validation_metrics["validation_initial_loss"]
            ),

            "weighted_validation_boundary_loss": (
                LAMBDA_BOUNDARY
                * validation_metrics["validation_boundary_loss"]
            ),

            "gradient_norm": gradient_norm.item(),

            "learning_rate": current_learning_rate,
        }

        history.append(record)

        epochs_completed = epoch

        if epoch == 1 or epoch % 50 == 0:

            print(
                f"Epoch [{epoch}/{EPOCHS}] "
                f"Train: {current_loss:.8f} | "
                f"Val Data: {validation_loss:.8f} | "
                f"Val Total: {validation_total_loss:.8f} | "
                f"Val PDE: "
                f"{validation_metrics['validation_pde_loss']:.8f} | "
                f"Val IC: "
                f"{validation_metrics['validation_initial_loss']:.8f} | "
                f"Val BC: "
                f"{validation_metrics['validation_boundary_loss']:.8f} | "
                f"Grad: {gradient_norm.item():.6g} | "
                f"LR: {current_learning_rate:.6g}"
            )

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print(
                "\nEarly stopping triggered at epoch",
                epoch,
            )

            break

    # --------------------------------------------------
    # 8. VALIDATE CHECKPOINT AVAILABILITY
    # --------------------------------------------------

    if best_pinn_state is None:

        raise RuntimeError(
            "Training did not produce a valid physics-aware PINN checkpoint."
        )

    if best_validation_state is None:

        raise RuntimeError(
            "Training did not produce a supervised validation checkpoint."
        )

    # --------------------------------------------------
    # 9. CHECKPOINT METADATA
    # --------------------------------------------------

    checkpoint_metadata = create_checkpoint_metadata(
        model,
        epochs_completed,
    )

    # --------------------------------------------------
    # 10. SAVE BEST PHYSICS-AWARE PINN CHECKPOINT
    # --------------------------------------------------

    checkpoint_path = (
        output_dir / "best_pinn_model.pth"
    )

    pinn_checkpoint = {

        **checkpoint_metadata,

        "model_state_dict": best_pinn_state,

        "best_epoch": best_pinn_validation_epoch,

        "best_validation_total_loss": (
            best_pinn_validation_total_loss
        ),

        "best_selection_metric": "validation_total_loss",

        "best_training_epoch": best_training_epoch,
        "best_training_loss": best_training_loss,

        "best_validation_epoch": best_validation_epoch,
        "best_validation_loss": best_validation_loss,
    }

    torch.save(
        pinn_checkpoint,
        checkpoint_path,
    )

    # --------------------------------------------------
    # 11. SAVE BEST SUPERVISED VALIDATION CHECKPOINT
    # --------------------------------------------------

    validation_checkpoint_path = (
        output_dir / "best_validation_model.pth"
    )

    validation_checkpoint = {

        **checkpoint_metadata,

        "model_state_dict": best_validation_state,

        "best_epoch": best_validation_epoch,
        "best_loss": best_validation_loss,

        "best_selection_metric": "validation_data_loss",

        "best_validation_epoch": best_validation_epoch,
        "best_validation_loss": best_validation_loss,
    }

    torch.save(
        validation_checkpoint,
        validation_checkpoint_path,
    )

    # --------------------------------------------------
    # 12. RE-EVALUATE BEST PINN CHECKPOINT
    # --------------------------------------------------

    model.load_state_dict(best_pinn_state)

    best_pinn_validation_metrics = (
        calculate_physics_validation_losses(

            model=model,

            X_val=X_val,
            T_val=T_val,

            validation_collocation=validation_collocation,
            validation_initial=validation_initial,
            validation_boundaries=validation_boundaries,
        )
    )

    # --------------------------------------------------
    # 13. SAVE TRAINING HISTORY
    # --------------------------------------------------

    history_dataframe = pd.DataFrame(history)

    history_path = (
        output_dir / "training_history.csv"
    )

    history_dataframe.to_csv(
        history_path,
        index=False,
    )

    adaptive_history_path = (
        output_dir / "adaptive_sampling_history.csv"
    )

    adaptive_history_dataframe = pd.DataFrame(
        adaptive_sampling_history,
        columns=[
            "epoch",
            "candidate_count",
            "existing_point_count",
            "requested_new_points",
            "added_unique_points",
            "high_residual_pool_size",
            "mean_candidate_residual",
            "max_candidate_residual",
            "mean_selected_residual",
            "selection_threshold",
        ],
    )

    adaptive_history_dataframe.to_csv(
        adaptive_history_path,
        index=False,
    )

    # --------------------------------------------------
    # 14. PLOT TRAINING AND VALIDATION LOSSES
    # --------------------------------------------------

    plt.figure(figsize=(12, 7))

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["total_loss"],
        label="Training Total Loss",
    )

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["data_loss"],
        label="Training Data Loss",
    )

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["validation_loss"],
        label="Validation Data Loss",
    )

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["validation_total_loss"],
        label="Physics-Aware Validation Total Loss",
    )

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["physics_loss"],
        label="Training PDE Loss",
    )

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["validation_pde_loss"],
        label="Validation PDE Loss",
    )

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["initial_loss"],
        label="Training Initial Condition Loss",
    )

    plt.plot(
        history_dataframe["epoch"],
        history_dataframe["boundary_loss"],
        label="Training Boundary Condition Loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title(
        "AeroTwin PINN Training and Physics-Aware Validation"
    )

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plot_path = (
        output_dir / "training_loss.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
    )

    plt.close()

    # --------------------------------------------------
    # 15. TRAINING SUMMARY
    # --------------------------------------------------

    print("\nPINN TRAINING COMPLETED")
    print("-----------------------")

    print("Epochs completed:", epochs_completed)

    print("\nBest physics-aware PINN checkpoint:")

    print(
        "Best PINN epoch:",
        best_pinn_validation_epoch,
    )

    print(
        "Best validation total loss:",
        best_pinn_validation_total_loss,
    )

    print(
        "Re-evaluated validation total loss:",
        best_pinn_validation_metrics["validation_total_loss"],
    )

    print("\nBest supervised validation checkpoint:")

    print(
        "Best supervised validation epoch:",
        best_validation_epoch,
    )

    print(
        "Best supervised validation loss:",
        best_validation_loss,
    )

    print("\nBest training combined loss:")

    print("Best training epoch:", best_training_epoch)
    print("Best training loss:", best_training_loss)

    print("\nGenerated files:")

    print("PINN checkpoint:", checkpoint_path)
    print("Validation checkpoint:", validation_checkpoint_path)
    print("History:", history_path)
    print("Adaptive sampling history:", adaptive_history_path)
    print("Training plot:", plot_path)

    return model, history_dataframe


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    train_pinn()