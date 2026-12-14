"""
Evaluate FD001-trained models on unseen FD004 test data.

Purpose:
    Cross-condition generalization:
    Train on FD001 -> Test on FD004

IMPORTANT:
    - No retraining is performed.
    - FD004 is completely unseen during model training.
    - FD001-trained scaler is already used during preprocessing.
"""

from pathlib import Path

import numpy as np
import tensorflow as tf

from src.models.pi_lstm import PhysicsInformedLSTM


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"

SEQUENCES_FILE = RESULTS_DIR / "sequences_FD004_test.npz"


# ============================================================
# Models
# ============================================================

MODELS = {
    "Baseline": RESULTS_DIR / "pi_lstm_FD001_baseline.keras",
    "Exp4": RESULTS_DIR / "pi_lstm_FD001_exp4.keras",
    "Exp5": RESULTS_DIR / "pi_lstm_FD001_exp5.keras",
    "Exp8": RESULTS_DIR / "pi_lstm_FD001_exp8.keras",
}


# ============================================================
# NASA C-MAPSS Score
# ============================================================

def nasa_score(y_true, y_pred):

    errors = y_pred - y_true

    scores = np.where(
        errors < 0,
        np.exp(-errors / 13.0) - 1.0,
        np.exp(errors / 10.0) - 1.0,
    )

    return np.sum(scores)


# ============================================================
# Metrics
# ============================================================

def calculate_metrics(y_true, y_pred):

    errors = y_pred - y_true

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    mae = np.mean(
        np.abs(errors)
    )

    score = nasa_score(
        y_true,
        y_pred,
    )

    return rmse, mae, score


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 75)
    print("FD001 -> FD004 CROSS-CONDITION GENERALIZATION")
    print("=" * 75)

    # --------------------------------------------------------
    # Check sequence file
    # --------------------------------------------------------

    if not SEQUENCES_FILE.exists():

        raise FileNotFoundError(
            f"FD004 sequence file not found:\n"
            f"{SEQUENCES_FILE}"
        )

    # --------------------------------------------------------
    # Load FD004 test data
    # --------------------------------------------------------

    print("\n[1/3] Loading FD004 test sequences...")

    data = np.load(SEQUENCES_FILE)

    X_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.float32)

    engine_ids = data["test_engine_ids"]
    end_cycles = data["test_end_cycles"]

    print(f"X_test shape : {X_test.shape}")
    print(f"y_test shape : {y_test.shape}")
    print(f"Engines      : {len(engine_ids)}")

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    if not np.isfinite(X_test).all():

        raise ValueError(
            "X_test contains NaN or infinite values."
        )

    if not np.isfinite(y_test).all():

        raise ValueError(
            "y_test contains NaN or infinite values."
        )

    if X_test.shape[1:] != (30, 14):

        raise ValueError(
            f"Unexpected X_test shape: {X_test.shape}"
        )

    # --------------------------------------------------------
    # Evaluate models
    # --------------------------------------------------------

    print("\n[2/3] Evaluating FD001-trained models on FD004...")

    results = []

    predictions = {}

    for model_name, model_path in MODELS.items():

        print("\n" + "-" * 75)
        print(f"Model: {model_name}")
        print(f"File : {model_path.name}")
        print("-" * 75)

        if not model_path.exists():

            print(
                f"WARNING: Model file not found: {model_path}"
            )

            continue

        # ----------------------------------------------------
        # Load FD001-trained model
        # ----------------------------------------------------

        model = tf.keras.models.load_model(
            model_path,
            custom_objects={
                "PhysicsInformedLSTM": PhysicsInformedLSTM
            },
            compile=False,
        )

        # ----------------------------------------------------
        # Predict FD004
        # ----------------------------------------------------

        y_pred = model.predict(
            X_test,
            verbose=0,
        ).reshape(-1)

        # ----------------------------------------------------
        # Calculate metrics
        # ----------------------------------------------------

        rmse, mae, score = calculate_metrics(
            y_test,
            y_pred,
        )

        predictions[model_name] = y_pred

        results.append(
            {
                "Model": model_name,
                "RMSE": rmse,
                "MAE": mae,
                "NASA_Score": score,
            }
        )

        print(f"RMSE       : {rmse:.4f}")
        print(f"MAE        : {mae:.4f}")
        print(f"NASA Score : {score:.4f}")

        # ----------------------------------------------------
        # Prediction range
        # ----------------------------------------------------

        print(
            f"Prediction range: "
            f"{y_pred.min():.2f} -> {y_pred.max():.2f}"
        )

    # --------------------------------------------------------
    # Results table
    # --------------------------------------------------------

    print("\n[3/3] Final FD004 results")

    print("\n" + "=" * 75)

    print(
        f"{'Model':<12}"
        f"{'RMSE':>12}"
        f"{'MAE':>12}"
        f"{'NASA Score':>16}"
    )

    print("-" * 75)

    for result in results:

        print(
            f"{result['Model']:<12}"
            f"{result['RMSE']:>12.4f}"
            f"{result['MAE']:>12.4f}"
            f"{result['NASA_Score']:>16.4f}"
        )

    print("=" * 75)

    # --------------------------------------------------------
    # Best models
    # --------------------------------------------------------

    if results:

        best_rmse = min(
            results,
            key=lambda x: x["RMSE"]
        )

        best_mae = min(
            results,
            key=lambda x: x["MAE"]
        )

        best_nasa = min(
            results,
            key=lambda x: x["NASA_Score"]
        )

        print("\nBest RMSE:")
        print(
            f"  {best_rmse['Model']} "
            f"({best_rmse['RMSE']:.4f})"
        )

        print("\nBest MAE:")
        print(
            f"  {best_mae['Model']} "
            f"({best_mae['MAE']:.4f})"
        )

        print("\nBest NASA Score:")
        print(
            f"  {best_nasa['Model']} "
            f"({best_nasa['NASA_Score']:.4f})"
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results_array = np.array(
        [
            [
                result["RMSE"],
                result["MAE"],
                result["NASA_Score"],
            ]
            for result in results
        ],
        dtype=np.float32,
    )

    model_names = np.array(
        [
            result["Model"]
            for result in results
        ]
    )

    output_file = RESULTS_DIR / "FD001_to_FD004_results.npz"

    np.savez_compressed(
        output_file,
        model_names=model_names,
        metrics=results_array,
        y_true=y_test,
        engine_ids=engine_ids,
        end_cycles=end_cycles,
        **{
            f"pred_{name}": pred
            for name, pred in predictions.items()
        },
    )

    print("\nResults saved to:")
    print(f"  {output_file}")

    print("\nFD001 -> FD004 evaluation complete.")


if __name__ == "__main__":
    main()