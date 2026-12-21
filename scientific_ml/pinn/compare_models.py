
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scientific_ml.pinn.config import (
    OUTPUT_DIR,
    T_REFERENCE,
    TEMPERATURE_SCALE,
)

from scientific_ml.pinn.pretrained_model import (
    PretrainedPINNTemperatureModel,
)

from scientific_ml.pinn.supervised_data import (
    prepare_pinn_observations,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DAY4_OUTPUT_DIR = OUTPUT_DIR / "day4_full_training"

WEEK1_CHECKPOINT = (
    Path(__file__).resolve().parents[2]
    / "scientific_ml"
    / "models"
    / "best_temperature_model.pth"
)

CHECKPOINTS = {
    "Day 4 Best Combined PINN": (
        DAY4_OUTPUT_DIR / "best_pinn_model.pth"
    ),
    "Day 4 Best Validation PINN": (
        DAY4_OUTPUT_DIR / "best_validation_model.pth"
    ),
}


# --------------------------------------------------
# METRIC CALCULATION
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)

    if actual.shape != predicted.shape:
        raise ValueError(
            "Actual and predicted arrays must have equal shapes."
        )

    if not np.isfinite(actual).all():
        raise ValueError("Actual temperatures contain non-finite values.")

    if not np.isfinite(predicted).all():
        raise ValueError("Predictions contain non-finite values.")

    errors = predicted - actual

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    rmse = np.sqrt(mse)

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)

    r2 = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else float("nan")
    )

    return {
        "MAE_K": float(mae),
        "MSE_K2": float(mse),
        "RMSE_K": float(rmse),
        "R2": float(r2),
    }


# --------------------------------------------------
# MODEL PREDICTION
# --------------------------------------------------

def predict_temperature_kelvin(model, coordinates, device):

    model.eval()

    with torch.no_grad():

        predicted_temperature_star = (
            model.predict_temperature(coordinates)
        )

        predicted_temperature_kelvin = (
            predicted_temperature_star * TEMPERATURE_SCALE
            + T_REFERENCE
        )

    predictions = (
        predicted_temperature_kelvin
        .cpu()
        .numpy()
        .reshape(-1)
    )

    if not np.isfinite(predictions).all():
        raise RuntimeError(
            "Model generated non-finite temperature predictions."
        )

    return predictions


# --------------------------------------------------
# LOAD PINN CHECKPOINT
# --------------------------------------------------

def load_pinn_checkpoint(checkpoint_path, device):

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = PretrainedPINNTemperatureModel().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Invalid checkpoint: {checkpoint_path}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


# --------------------------------------------------
# MAIN COMPARISON
# --------------------------------------------------

def compare_models():

    print("\nAEROTWIN MODEL COMPARISON")
    print("=========================")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # --------------------------------------------------
    # 1. PREPARE THE ORIGINAL WEEK 1 VALIDATION DATA
    # --------------------------------------------------

    print("\nPreparing original Week 1 validation observations...")

    observations = prepare_pinn_observations()

    X_val = observations["X_val_raw"].to(device)

    actual_temperature = (
        observations["T_val_kelvin"]
        .cpu()
        .numpy()
        .reshape(-1)
    )

    print("Validation samples:", len(actual_temperature))

    # --------------------------------------------------
    # 2. LOAD WEEK 1 BASELINE MODEL
    # --------------------------------------------------

    print("\nEvaluating Week 1 pretrained baseline...")

    if not WEEK1_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Week 1 checkpoint not found: {WEEK1_CHECKPOINT}"
        )

    week1_model = PretrainedPINNTemperatureModel().to(device)

    week1_predictions = predict_temperature_kelvin(
        week1_model,
        X_val,
        device,
    )

    week1_metrics = calculate_metrics(
        actual_temperature,
        week1_predictions,
    )

    # --------------------------------------------------
    # 3. EVALUATE DAY 4 CHECKPOINTS
    # --------------------------------------------------

    results = []

    results.append({
        "model": "Week 1 Pretrained Model",
        "checkpoint": str(WEEK1_CHECKPOINT),
        "checkpoint_epoch": None,
        **week1_metrics,
        "validation_samples": len(actual_temperature),
    })

    prediction_comparison = pd.DataFrame({
        "actual_temperature_K": actual_temperature,
        "week1_prediction_K": week1_predictions,
    })

    for model_name, checkpoint_path in CHECKPOINTS.items():

        print(f"\nEvaluating {model_name}...")

        model, checkpoint = load_pinn_checkpoint(
            checkpoint_path,
            device,
        )

        predictions = predict_temperature_kelvin(
            model,
            X_val,
            device,
        )

        metrics = calculate_metrics(
            actual_temperature,
            predictions,
        )

        results.append({
            "model": model_name,
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": checkpoint.get("best_epoch"),
            **metrics,
            "validation_samples": len(actual_temperature),
        })

        column_name = (
            "day4_combined_pinn_prediction_K"
            if model_name == "Day 4 Best Combined PINN"
            else "day4_validation_pinn_prediction_K"
        )

        prediction_comparison[column_name] = predictions

        print("Checkpoint epoch:", checkpoint.get("best_epoch"))

        for metric, value in metrics.items():
            print(f"{metric}: {value:.8f}")

    # --------------------------------------------------
    # 4. SAVE COMPARISON RESULTS
    # --------------------------------------------------

    DAY4_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_dataframe = pd.DataFrame(results)

    metrics_path = (
        DAY4_OUTPUT_DIR / "model_comparison_results.csv"
    )

    predictions_path = (
        DAY4_OUTPUT_DIR / "model_prediction_comparison.csv"
    )

    results_dataframe.to_csv(
        metrics_path,
        index=False,
    )

    prediction_comparison.to_csv(
        predictions_path,
        index=False,
    )

    # --------------------------------------------------
    # 5. DISPLAY COMPARISON
    # --------------------------------------------------

    print("\nMODEL COMPARISON RESULTS")
    print("========================")

    print(
        results_dataframe[
            [
                "model",
                "checkpoint_epoch",
                "MAE_K",
                "RMSE_K",
                "R2",
            ]
        ].to_string(index=False)
    )

    print("\nGenerated files:")
    print("Metrics:", metrics_path)
    print("Predictions:", predictions_path)

    print("\nModel comparison completed successfully.")

    return results_dataframe


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    compare_models()
