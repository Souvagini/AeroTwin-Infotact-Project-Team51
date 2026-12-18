
import torch
import pandas as pd

from scientific_ml.pinn.config import OUTPUT_DIR, RANDOM_SEED
from scientific_ml.pinn.model import PINNTemperatureModel
from scientific_ml.pinn.collocation import generate_collocation_points
from scientific_ml.pinn.boundary_points import generate_boundary_points
from scientific_ml.pinn.physics_loss import compute_pde_loss
from scientific_ml.pinn.initial_condition import compute_initial_condition_loss
from scientific_ml.pinn.boundary_loss import compute_boundary_condition_loss


# Evaluation parameters
N_EVALUATION_POINTS = 1000
N_BOUNDARY_POINTS = 200

BI_G = 1.0
BI_C = 0.5
T_C_STAR = 0.2
T_ROOT_STAR = 0.3


def evaluate_pinn():

    print("\nAEROTWIN PINN EVALUATION")
    print("------------------------")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load trained model
    checkpoint_path = OUTPUT_DIR / "best_pinn_model.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = PINNTemperatureModel().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint loaded successfully.")
    print("Training best epoch:", checkpoint["best_epoch"])
    print("Best training loss:", checkpoint["best_loss"])

    # Generate fresh evaluation points
    print("\nGenerating independent evaluation points...")

    dataframe = generate_collocation_points(
        n_points=N_EVALUATION_POINTS,
        seed=RANDOM_SEED + 100
    )

    coordinates = torch.tensor(
        dataframe[["x", "y", "z", "t"]].values,
        dtype=torch.float32,
        device=device
    )

    initial_coordinates = coordinates[:200].clone()
    initial_coordinates[:, 3] = 0.0

    boundaries = generate_boundary_points(
        n_points=N_BOUNDARY_POINTS,
        seed=RANDOM_SEED + 100
    )

    for name in boundaries:
        boundary_coordinates, normals = boundaries[name]

        boundaries[name] = (
            boundary_coordinates.to(device),
            normals.to(device)
        )

    # Evaluate PDE residual
    print("\nCalculating PDE loss...")

    physics_loss = compute_pde_loss(
        model,
        coordinates
    )

    # Evaluate initial condition
    initial_loss = compute_initial_condition_loss(
        model,
        initial_coordinates
    )

    # Evaluate boundary conditions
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
        T_root_star=T_ROOT_STAR
    )

    # Collect results
    results = {
        "evaluation_points": N_EVALUATION_POINTS,
        "pde_loss": physics_loss.item(),
        "initial_condition_loss": initial_loss.item(),
        "boundary_condition_loss": boundary_results[
            "boundary_condition_loss"
        ].item(),
        "hot_gas_loss": boundary_results["hot_gas_loss"].item(),
        "coolant_loss": boundary_results["coolant_loss"].item(),
        "root_loss": boundary_results["root_loss"].item(),
        "tip_loss": boundary_results["tip_loss"].item()
    }

    # Save evaluation results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_path = OUTPUT_DIR / "evaluation_results.csv"

    pd.DataFrame([results]).to_csv(
        results_path,
        index=False
    )

    # Display results
    print("\nEVALUATION RESULTS")
    print("------------------")

    for name, value in results.items():
        print(f"{name}: {value}")

    print("\nEvaluation completed successfully.")
    print("Results saved to:", results_path)

    return results


if __name__ == "__main__":
    evaluate_pinn()
