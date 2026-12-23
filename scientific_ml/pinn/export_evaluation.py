from pathlib import Path
import pandas as pd
import torch

from .config import OUTPUT_DIR
from .pretrained_model import PretrainedPINNTemperatureModel
from .physics_loss import compute_pde_residual
from .residual_statistics import calculate_residual_statistics


DAY4_DIR = OUTPUT_DIR / "day4_full_training"
EVALUATION_OUTPUT_DIR = OUTPUT_DIR / "model_evaluation"

CHECKPOINT = DAY4_DIR / "best_pinn_model.pth"


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def main():
    EVALUATION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = {
        "evaluation": DAY4_DIR / "evaluation_results.csv",
        "comparison": DAY4_DIR / "model_comparison_results.csv",
        "predictions": DAY4_DIR / "model_prediction_comparison.csv",
        "history": DAY4_DIR / "training_history.csv",
    }

    for path in [CHECKPOINT, *files.values()]:
        require_file(path)

    print("\nAEROTWIN PINN MODEL EVALUATION")
    print("================================")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load the trained PINN without retraining.
    model = PretrainedPINNTemperatureModel().to(device)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Trained PINN checkpoint loaded.")

    # Calculate pointwise PDE residual statistics.
    torch.manual_seed(142)

    coordinates = torch.rand(
        1000,
        4,
        dtype=torch.float32,
        device=device,
        requires_grad=True,
    )

    residuals = compute_pde_residual(model, coordinates)
    residual_metrics = calculate_residual_statistics(residuals)

    pd.DataFrame([residual_metrics]).to_csv(
        EVALUATION_OUTPUT_DIR / "pde_residual_statistics.csv",
        index=False,
    )

    print("PDE residual statistics exported.")

    # Export existing evaluation and comparison results.
    output_names = {
        "evaluation": "pinn_evaluation_metrics.csv",
        "comparison": "model_comparison_results.csv",
        "predictions": "model_prediction_comparison.csv",
        "history": "training_history.csv",
    }

    dataframes = {}

    for key, source in files.items():
        dataframe = pd.read_csv(source)
        dataframes[key] = dataframe
        dataframe.to_csv(
            EVALUATION_OUTPUT_DIR / output_names[key],
            index=False,
        )

    print("Evaluation metrics and model comparisons exported.")

    # Create a readable summary.
    evaluation = dataframes["evaluation"]
    comparison = dataframes["comparison"]

    summary = [
        "AEROTWIN - PINN MODEL EVALUATION SUMMARY",
        "=========================================",
        "",
        "1. PINN EVALUATION METRICS",
        "--------------------------",
    ]

    for column in evaluation.columns:
        summary.append(f"{column}: {evaluation.iloc[0][column]}")

    summary.extend([
        "",
        "2. PDE RESIDUAL STATISTICS",
        "--------------------------",
    ])

    for key, value in residual_metrics.items():
        summary.append(f"{key}: {value}")

    summary.extend([
        "",
        "3. MODEL COMPARISON",
        "-------------------",
    ])

    for _, row in comparison.iterrows():
        summary.extend([
            f"Model: {row['model']}",
            f"Checkpoint epoch: {row.get('checkpoint_epoch', 'N/A')}",
            f"MAE (K): {row['MAE_K']}",
            f"RMSE (K): {row['RMSE_K']}",
            f"R2: {row['R2']}",
            "",
        ])

    summary.extend([
        "4. EVALUATION OBSERVATIONS",
        "--------------------------",
        "The Week 1 pretrained model provides the supervised baseline.",
        "The validation-selected PINN has prediction metrics close to the supervised baseline.",
        "The combined PINN has substantially higher prediction error on the validation observations.",
        "The combined PINN should not be reported as an improvement over the baseline.",
        "",
        "5. GENERATED OUTPUTS",
        "---------------------",
        "pinn_evaluation_metrics.csv",
        "pde_residual_statistics.csv",
        "model_comparison_results.csv",
        "model_prediction_comparison.csv",
        "training_history.csv",
        "evaluation_summary.txt",
        "",
        "PDE residual statistics were calculated using 1000 newly sampled dimensionless coordinates.",
        "They are distinct from the independent temperature prediction metrics.",
    ])

    summary_path = EVALUATION_OUTPUT_DIR / "evaluation_summary.txt"
    summary_path.write_text("\n".join(summary), encoding="utf-8")

    print("\nMODEL EVALUATION EXPORT COMPLETED")
    print("=================================")

    for path in sorted(EVALUATION_OUTPUT_DIR.iterdir()):
        if path.is_file():
            print(f"{path.name} | {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()

