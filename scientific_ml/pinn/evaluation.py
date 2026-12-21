
import torch
import pandas as pd

from scientific_ml.pinn.config import (
    OUTPUT_DIR,
    RANDOM_SEED,
    BI_G,
    BI_C,
    T_C_STAR,
    T_ROOT_STAR,
)

from scientific_ml.pinn.pretrained_model import (
    PretrainedPINNTemperatureModel,
)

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


# --------------------------------------------------
# EVALUATION CONFIGURATION
# --------------------------------------------------

N_EVALUATION_POINTS = 1000
N_BOUNDARY_POINTS = 200
N_INITIAL_POINTS = 200

DAY4_OUTPUT_DIR = OUTPUT_DIR / "day4_full_training"


# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_pinn():

    print("\nAEROTWIN PINN EVALUATION")
    print("------------------------")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # --------------------------------------------------
    # 1. LOAD TRAINED PINN CHECKPOINT
    # --------------------------------------------------

    checkpoint_path = (
        DAY4_OUTPUT_DIR / "best_pinn_model.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"PINN checkpoint not found: {checkpoint_path}"
        )

    # Initialize the same architecture used during training.
    # Loading the Day 4 checkpoint below replaces its initial weights.
    model = PretrainedPINNTemperatureModel().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain model_state_dict."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\nCheckpoint loaded successfully.")

    print(
        "Checkpoint selection metric:",
        checkpoint.get("best_selection_metric"),
    )

    print(
        "Best training epoch:",
        checkpoint.get("best_epoch"),
    )

    print(
        "Best training loss:",
        checkpoint.get("best_loss"),
    )

    # --------------------------------------------------
    # 2. GENERATE INDEPENDENT EVALUATION POINTS
    # --------------------------------------------------

    print("\nGenerating independent evaluation points...")

    dataframe = generate_collocation_points(
        n_points=N_EVALUATION_POINTS,
        seed=RANDOM_SEED + 100,
    )

    coordinates = torch.tensor(
        dataframe[["x", "y", "z", "t"]].values,
        dtype=torch.float32,
        device=device,
    )

    # --------------------------------------------------
    # 3. GENERATE INITIAL-CONDITION POINTS
    # --------------------------------------------------

    initial_coordinates = coordinates[
        :N_INITIAL_POINTS
    ].clone()

    initial_coordinates[:, 3] = 0.0

    # --------------------------------------------------
    # 4. GENERATE BOUNDARY POINTS
    # --------------------------------------------------

    print("Generating boundary points...")

    boundaries = generate_boundary_points(
        n_points=N_BOUNDARY_POINTS,
        seed=RANDOM_SEED + 100,
    )

    for name in boundaries:

        boundary_coordinates, normals = boundaries[name]

        boundaries[name] = (
            boundary_coordinates.to(device),
            normals.to(device),
        )

    # --------------------------------------------------
    # 5. EVALUATE PDE RESIDUAL
    # --------------------------------------------------

    print("\nCalculating PDE loss...")

    physics_loss = compute_pde_loss(
        model,
        coordinates,
    )

    # --------------------------------------------------
    # 6. EVALUATE INITIAL CONDITION
    # --------------------------------------------------

    print("Calculating initial-condition loss...")

    initial_loss = compute_initial_condition_loss(
        model,
        initial_coordinates,
    )

    # --------------------------------------------------
    # 7. EVALUATE BOUNDARY CONDITIONS
    # --------------------------------------------------

    print("Calculating boundary-condition losses...")

    boundary_results = compute_boundary_condition_loss(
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

    # --------------------------------------------------
    # 8. COLLECT EVALUATION RESULTS
    # --------------------------------------------------

    results = {

        "evaluation_points": N_EVALUATION_POINTS,

        "boundary_points_per_face": N_BOUNDARY_POINTS,

        "initial_points": N_INITIAL_POINTS,

        "checkpoint_epoch": checkpoint.get("best_epoch"),

        "checkpoint_training_loss": checkpoint.get("best_loss"),

        "pde_loss": physics_loss.item(),

        "initial_condition_loss": initial_loss.item(),

        "boundary_condition_loss": (
            boundary_results["boundary_condition_loss"].item()
        ),

        "hot_gas_loss": (
            boundary_results["hot_gas_loss"].item()
        ),

        "coolant_loss": (
            boundary_results["coolant_loss"].item()
        ),

        "root_loss": (
            boundary_results["root_loss"].item()
        ),

        "tip_loss": (
            boundary_results["tip_loss"].item()
        ),
    }

    # --------------------------------------------------
    # 9. NUMERICAL VALIDATION
    # --------------------------------------------------

    for name, value in results.items():

        if isinstance(value, (int, float)):

            if not torch.isfinite(
                torch.tensor(float(value))
            ).item():

                raise RuntimeError(
                    f"Non-finite evaluation result: {name}"
                )

    # --------------------------------------------------
    # 10. SAVE EVALUATION RESULTS
    # --------------------------------------------------

    DAY4_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_path = (
        DAY4_OUTPUT_DIR / "evaluation_results.csv"
    )

    pd.DataFrame([results]).to_csv(
        results_path,
        index=False,
    )

    # --------------------------------------------------
    # 11. DISPLAY RESULTS
    # --------------------------------------------------

    print("\nEVALUATION RESULTS")
    print("------------------")

    for name, value in results.items():
        print(f"{name}: {value}")

    print("\nEvaluation completed successfully.")

    print("Results saved to:", results_path)

    return results


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    evaluate_pinn()
