import sys
from pathlib import Path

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

sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pi_lstm import PhysicsInformedLSTM


# ================================================================
# CONFIGURATION
# ================================================================

BATCH_SIZE = 64


# ================================================================
# MONOTONICITY
# ================================================================

def calculate_monotonicity(
    predictions,
    engine_ids,
    end_cycles
):

    predictions = np.asarray(
        predictions
    ).reshape(-1)

    engine_ids = np.asarray(
        engine_ids
    ).reshape(-1)

    end_cycles = np.asarray(
        end_cycles
    ).reshape(-1)

    total_pairs = 0
    violations = 0

    for engine_id in np.unique(engine_ids):

        mask = (
            engine_ids == engine_id
        )

        engine_predictions = (
            predictions[mask]
        )

        engine_cycles = (
            end_cycles[mask]
        )

        order = np.argsort(
            engine_cycles
        )

        engine_predictions = (
            engine_predictions[order]
        )

        engine_cycles = (
            engine_cycles[order]
        )

        for i in range(
            len(engine_predictions) - 1
        ):

            current_cycle = (
                engine_cycles[i]
            )

            next_cycle = (
                engine_cycles[i + 1]
            )

            if next_cycle != current_cycle + 1:
                continue

            previous_prediction = (
                engine_predictions[i]
            )

            current_prediction = (
                engine_predictions[i + 1]
            )

            if current_prediction > previous_prediction:
                violations += 1

            total_pairs += 1

    if total_pairs == 0:
        return 0.0, 0, 0

    violation_rate = (
        violations / total_pairs
    )

    return (
        violation_rate,
        violations,
        total_pairs
    )


# ================================================================
# DEGRADATION RATE ERROR
# ================================================================

def calculate_degradation_rate_error(
    predictions,
    engine_ids,
    end_cycles
):

    predictions = np.asarray(
        predictions
    ).reshape(-1)

    engine_ids = np.asarray(
        engine_ids
    ).reshape(-1)

    end_cycles = np.asarray(
        end_cycles
    ).reshape(-1)

    rate_errors = []

    for engine_id in np.unique(engine_ids):

        mask = (
            engine_ids == engine_id
        )

        engine_predictions = (
            predictions[mask]
        )

        engine_cycles = (
            end_cycles[mask]
        )

        order = np.argsort(
            engine_cycles
        )

        engine_predictions = (
            engine_predictions[order]
        )

        engine_cycles = (
            engine_cycles[order]
        )

        for i in range(
            len(engine_predictions) - 1
        ):

            current_cycle = (
                engine_cycles[i]
            )

            next_cycle = (
                engine_cycles[i + 1]
            )

            if next_cycle != current_cycle + 1:
                continue

            current_prediction = (
                engine_predictions[i]
            )

            next_prediction = (
                engine_predictions[i + 1]
            )

            rate_error = abs(
                (
                    next_prediction
                    - current_prediction
                )
                + 1.0
            )

            rate_errors.append(
                rate_error
            )

    if len(rate_errors) == 0:
        return 0.0, 0

    return (
        float(np.mean(rate_errors)),
        len(rate_errors)
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 70)
    print(
        "PI-LSTM TRAJECTORY EVALUATION - FD001"
    )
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
    # LOAD SEQUENCES
    # ============================================================

    print("\nLoading validation sequences...")

    data = np.load(
        SEQUENCE_FILE,
        allow_pickle=True
    )

    X_val = data[
        "X_val"
    ].astype(
        np.float32
    )

    y_val = data[
        "y_val"
    ].astype(
        np.float32
    )

    engine_ids = data[
        "val_engine_ids"
    ].astype(
        np.int32
    )

    end_cycles = data[
        "val_end_cycles"
    ].astype(
        np.int32
    )


    print(
        f"X_val shape       : {X_val.shape}"
    )

    print(
        f"y_val shape       : {y_val.shape}"
    )

    print(
        f"Engine IDs shape  : {engine_ids.shape}"
    )

    print(
        f"End cycles shape  : {end_cycles.shape}"
    )

    print(
        f"Validation engines: "
        f"{len(np.unique(engine_ids))}"
    )


    # ============================================================
    # CHECK CONSECUTIVE PAIRS
    # ============================================================

    violation_check_pairs = 0

    for engine_id in np.unique(engine_ids):

        mask = engine_ids == engine_id

        cycles = np.sort(
            end_cycles[mask]
        )

        if len(cycles) < 2:
            continue

        violation_check_pairs += np.sum(
            np.diff(cycles) == 1
        )

    print(
        f"Consecutive cycle pairs: "
        f"{violation_check_pairs}"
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

    print(
        "Model loaded successfully."
    )


    # ============================================================
    # PREDICTIONS
    # ============================================================

    print("\nGenerating validation predictions...")

    predictions = model.predict(
        X_val,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    predictions = predictions.reshape(
        -1
    )

    print(
        f"Prediction shape: "
        f"{predictions.shape}"
    )


    # ============================================================
    # BASIC METRICS
    # ============================================================

    rmse = np.sqrt(
        np.mean(
            (
                y_val
                - predictions
            ) ** 2
        )
    )

    mae = np.mean(
        np.abs(
            y_val
            - predictions
        )
    )


    # ============================================================
    # PHYSICS METRICS
    # ============================================================

    (
        violation_rate,
        violations,
        total_pairs
    ) = calculate_monotonicity(
        predictions,
        engine_ids,
        end_cycles
    )

    (
        rate_error,
        rate_pairs
    ) = calculate_degradation_rate_error(
        predictions,
        engine_ids,
        end_cycles
    )


    # ============================================================
    # RESULTS
    # ============================================================

    print("\n" + "=" * 70)
    print(
        "TRAJECTORY EVALUATION RESULTS"
    )
    print("=" * 70)

    print(
        f"\nValidation RMSE : "
        f"{rmse:.4f}"
    )

    print(
        f"Validation MAE  : "
        f"{mae:.4f}"
    )

    print("\nPhysics consistency")
    print("-" * 70)

    print(
        f"Consecutive pairs       : "
        f"{total_pairs}"
    )

    print(
        f"Monotonicity violations : "
        f"{violations}"
    )

    print(
        f"Violation rate          : "
        f"{violation_rate * 100:.2f}%"
    )

    print(
        f"Rate-error pairs        : "
        f"{rate_pairs}"
    )

    print(
        f"Mean degradation error  : "
        f"{rate_error:.4f}"
    )


    # ============================================================
    # ENGINE SUMMARY
    # ============================================================

    print("\n" + "=" * 70)
    print(
        "ENGINE TRAJECTORY SUMMARY"
    )
    print("=" * 70)

    print(
        f"{'Engine':<10}"
        f"{'Samples':<12}"
        f"{'First Cycle':<15}"
        f"{'Last Cycle':<15}"
    )

    print("-" * 70)

    for engine_id in np.unique(engine_ids):

        mask = engine_ids == engine_id

        cycles = end_cycles[mask]

        print(
            f"{engine_id:<10}"
            f"{len(cycles):<12}"
            f"{cycles.min():<15}"
            f"{cycles.max():<15}"
        )


    # ============================================================
    # SAVE TRAJECTORY PREDICTIONS
    # ============================================================

    output_file = (
        RESULTS_DIR
        / "trajectory_predictions_FD001.npz"
    )

    np.savez_compressed(
        output_file,

        y_true=y_val,

        y_pred=predictions,

        engine_ids=engine_ids,

        end_cycles=end_cycles
    )

    print(
        "\nTrajectory predictions saved:"
    )

    print(
        output_file
    )

    print("\n" + "=" * 70)
    print(
        "TRAJECTORY EVALUATION COMPLETE"
    )
    print("=" * 70)


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":

    main()