import sys
from pathlib import Path

from networkx import add_cycle
import numpy as np
import tensorflow as tf


# ================================================================
# PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"

SEQUENCE_FILE = RESULTS_DIR / "sequences_FD001.npz"
MODEL_FILE = RESULTS_DIR / "pi_lstm_FD001.keras"


# ================================================================
# IMPORT MODEL
# ================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pi_lstm import PhysicsInformedLSTM
# ================================================================
# CONFIGURATION
# ================================================================

WINDOW_SIZE = 30
NUM_SENSORS = 14


# ================================================================
# METRICS
# ================================================================

def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    # ------------------------------------------------------------
    # RMSE
    # ------------------------------------------------------------

    rmse = np.sqrt(
        np.mean(
            (y_true - y_pred) ** 2
        )
    )

    # ------------------------------------------------------------
    # MAE
    # ------------------------------------------------------------

    mae = np.mean(
        np.abs(
            y_true - y_pred
        )
    )

    # ------------------------------------------------------------
    # R2
    # ------------------------------------------------------------

    ss_res = np.sum(
        (y_true - y_pred) ** 2
    )

    ss_tot = np.sum(
        (y_true - np.mean(y_true)) ** 2
    )

    r2 = 1.0 - (
        ss_res / ss_tot
    )

    return rmse, mae, r2


# ================================================================
# PHYSICS METRIC
# ================================================================

def calculate_monotonicity(
    predictions,
    engine_ids,
    end_cycles
):
    """
    Measures predicted RUL monotonicity.

    A violation occurs when predicted RUL
    increases as engine cycle increases.
    """

    predictions = np.asarray(predictions).reshape(-1)
    engine_ids = np.asarray(engine_ids).reshape(-1)
    end_cycles = np.asarray(end_cycles).reshape(-1)

    total_pairs = 0
    violations = 0

    for engine_id in np.unique(engine_ids):

        mask = engine_ids == engine_id

        engine_predictions = predictions[mask]
        engine_cycles = end_cycles[mask]

        order = np.argsort(engine_cycles)

        engine_predictions = engine_predictions[order]
        engine_cycles = engine_cycles[order]

        if len(engine_predictions) < 2:
            continue

        for i in range(len(engine_predictions) - 1):

            if engine_cycles[i + 1] != engine_cycles[i] + 1:
                continue

            previous = engine_predictions[i]
            current = engine_predictions[i + 1]

            if current > previous:
                violations += 1

            total_pairs += 1

    if total_pairs == 0:
        return 0.0, 0

    violation_rate = violations / total_pairs

    return violation_rate, violations


    rate_errors = []
def calculate_degradation_rate_error(
    predictions,
    engine_ids,
    end_cycles
):
    """
    Measures how closely predicted RUL decreases
    by approximately 1 cycle for consecutive cycles.

    Ideal:
        RUL(t+1) - RUL(t) = -1
    """

    predictions = np.asarray(predictions).reshape(-1)
    engine_ids = np.asarray(engine_ids).reshape(-1)
    end_cycles = np.asarray(end_cycles).reshape(-1)

    rate_errors = []

    for engine_id in np.unique(engine_ids):

        mask = engine_ids == engine_id

        engine_predictions = predictions[mask]
        engine_cycles = end_cycles[mask]

        order = np.argsort(engine_cycles)

        engine_predictions = engine_predictions[order]
        engine_cycles = engine_cycles[order]

        for i in range(len(engine_predictions) - 1):

            if engine_cycles[i + 1] != engine_cycles[i] + 1:
                continue

            current_prediction = engine_predictions[i]
            next_prediction = engine_predictions[i + 1]

            rate_error = abs(
                (next_prediction - current_prediction) + 1.0
            )

            rate_errors.append(rate_error)

    if len(rate_errors) == 0:
        return 0.0

    return float(np.mean(rate_errors))
# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 70)
    print("PHYSICS-INFORMED LSTM - FD001 EVALUATION")
    print("=" * 70)

    # ============================================================
    # CHECK FILES
    # ============================================================

    if not SEQUENCE_FILE.exists():

        raise FileNotFoundError(
            f"Sequence file not found:\n{SEQUENCE_FILE}"
        )

    if not MODEL_FILE.exists():

        raise FileNotFoundError(
            f"Model file not found:\n{MODEL_FILE}"
        )

    # ============================================================
    # LOAD DATA
    # ============================================================

    print("\nLoading test data...")

    data = np.load(
        SEQUENCE_FILE,
        allow_pickle=True
    )

    X_test = data[
        "X_test"
    ].astype(
        np.float32
    )

    y_test = data[
        "y_test"
    ].astype(
        np.float32
    )

    print(
        f"X_test : {X_test.shape}"
    )

    print(
        f"y_test : {y_test.shape}"
    )

    # ============================================================
    # LOAD PHYSICS METADATA
    # ============================================================

    engine_ids = data[
        "test_engine_ids"
    ]

    end_cycles = data[
        "test_end_cycles"
    ]

    print(
        f"Test engine IDs : {engine_ids.shape}"
    )

    print(
        f"Test end cycles : {end_cycles.shape}"
    )

    # ============================================================
    # LOAD MODEL
    # ============================================================

    print("\nLoading trained PI-LSTM...")

    model = tf.keras.models.load_model(
        MODEL_FILE,
        custom_objects={
            "PhysicsInformedLSTM":
                PhysicsInformedLSTM
        }
    )

    print("✓ Model loaded successfully")

    # ============================================================
    # PREDICTION
    # ============================================================

    print("\nGenerating predictions...")

    predictions = model.predict(
        X_test,
        batch_size=64,
        verbose=1
    )

    predictions = predictions.reshape(
        -1
    )

    print(
        f"Prediction shape : {predictions.shape}"
    )

    # ============================================================
    # METRICS
    # ============================================================

    rmse, mae, r2 = calculate_metrics(
        y_test,
        predictions
    )

    # ============================================================
    # PHYSICS EVALUATION
    # ============================================================

    violation_rate, violations = (
        calculate_monotonicity(
            predictions,
            engine_ids,
            end_cycles
        )
    )

    rate_error = calculate_degradation_rate_error(
        predictions,
        engine_ids,
        end_cycles
    )

    # ============================================================
    # RESULTS
    # ============================================================
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    print(
        f"\nRMSE : {rmse:.4f}"
    )

    print(
        f"MAE  : {mae:.4f}"
    )

    print(
        f"R²   : {r2:.4f}"
    )

    print("\nPhysics consistency")
    print("-" * 70)

    print(
    f"Mean degradation-rate error : "
    f"{rate_error:.4f}"
)

    print(
        f"Monotonicity violations : {violations}"
    )

    print(
        f"Violation rate           : "
        f"{violation_rate * 100:.2f}%"
    )

    # ============================================================
    # SAMPLE PREDICTIONS
    # ============================================================

    print("\nSample predictions")
    print("-" * 70)

    number_of_samples = min(
        20,
        len(y_test)
    )

    print(
        f"{'Index':<8}"
        f"{'True RUL':<15}"
        f"{'Predicted RUL':<18}"
        f"{'Error':<15}"
    )

    print("-" * 70)

    for i in range(
        number_of_samples
    ):

        error = (
            predictions[i]
            - y_test[i]
        )

        print(
            f"{i:<8}"
            f"{y_test[i]:<15.2f}"
            f"{predictions[i]:<18.2f}"
            f"{error:<15.2f}"
        )

    # ============================================================
    # SAVE PREDICTIONS
    # ============================================================

    prediction_file = (
        RESULTS_DIR
        / "predictions_FD001.npz"
    )

    np.savez(
        prediction_file,
        y_true=y_test,
        y_pred=predictions,
        engine_ids=engine_ids,
        end_cycles=end_cycles
    )

    print("\n✓ Predictions saved:")
    print(prediction_file)

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":
    main()