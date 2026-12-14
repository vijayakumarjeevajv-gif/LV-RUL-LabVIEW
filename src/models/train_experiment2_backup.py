"""
Physics-Informed LSTM Training
------------------------------
C-MAPSS FD001

Physics constraint:
    RUL(t+1) <= RUL(t)

IMPORTANT:
    Physics loss is applied ONLY when two adjacent
    sequences belong to the SAME ENGINE and their
    end-cycle positions are consecutive.

This prevents physics loss from incorrectly comparing
different engines.
"""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


# ================================================================
# PATHS
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"

SEQUENCE_FILE = (
    RESULTS_DIR / "sequences_FD001.npz"
)

MODEL_FILE = (
    RESULTS_DIR / "pi_lstm_FD001.keras"
)

HISTORY_FILE = (
    RESULTS_DIR / "training_history_FD001.npz"
)


# ================================================================
# IMPORT MODEL
# ================================================================

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

from src.models.pi_lstm import PhysicsInformedLSTM


# ================================================================
# CONFIGURATION
# ================================================================

WINDOW_SIZE = 30
NUM_SENSORS = 14

LSTM_UNITS = 128
DROPOUT = 0.2

BATCH_SIZE = 64
EPOCHS = 50

LEARNING_RATE = 0.001

PHYSICS_WEIGHT = 1.0

PATIENCE = 8

RANDOM_SEED = 42


# ================================================================
# REPRODUCIBILITY
# ================================================================

np.random.seed(
    RANDOM_SEED
)

tf.random.set_seed(
    RANDOM_SEED
)


# ================================================================
# LOAD DATA
# ================================================================

def load_data():

    print("\n" + "=" * 70)
    print("LOADING SEQUENCE DATA")
    print("=" * 70)

    if not SEQUENCE_FILE.exists():

        raise FileNotFoundError(
            f"\nSequence file not found:\n"
            f"{SEQUENCE_FILE}\n"
        )

    data = np.load(
        SEQUENCE_FILE,
        allow_pickle=True
    )

    # ------------------------------------------------------------
    # Sensor sequences
    # ------------------------------------------------------------

    X_train = data[
        "X_train"
    ].astype(
        np.float32
    )

    y_train = data[
        "y_train"
    ].astype(
        np.float32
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

    # ------------------------------------------------------------
    # IMPORTANT PHYSICS METADATA
    # ------------------------------------------------------------

    train_engine_ids = data[
        "train_engine_ids"
    ]

    train_end_cycles = data[
        "train_end_cycles"
    ]

    val_engine_ids = data[
        "val_engine_ids"
    ]

    val_end_cycles = data[
        "val_end_cycles"
    ]

    test_engine_ids = data[
        "test_engine_ids"
    ]

    print(
        f"\nLoading:\n"
        f"{SEQUENCE_FILE}"
    )

    print("\nDataset shapes")
    print("-" * 70)

    print(
        f"X_train : {X_train.shape}"
    )

    print(
        f"y_train : {y_train.shape}"
    )

    print(
        f"X_val   : {X_val.shape}"
    )

    print(
        f"y_val   : {y_val.shape}"
    )

    print(
        f"X_test  : {X_test.shape}"
    )

    print(
        f"y_test  : {y_test.shape}"
    )

    print("\nPhysics metadata")
    print("-" * 70)

    print(
        f"Train engine IDs : "
        f"{train_engine_ids.shape}"
    )

    print(
        f"Train end cycles : "
        f"{train_end_cycles.shape}"
    )

    print(
        f"Val engine IDs   : "
        f"{val_engine_ids.shape}"
    )

    print(
        f"Val end cycles   : "
        f"{val_end_cycles.shape}"
    )

    return (
        X_train,
        y_train,
        train_engine_ids,
        train_end_cycles,

        X_val,
        y_val,
        val_engine_ids,
        val_end_cycles,

        X_test,
        y_test,
        test_engine_ids
    )


# ================================================================
# VALIDATE DATA
# ================================================================

def validate_data(
    X_train,
    y_train,
    train_engine_ids,
    train_end_cycles,

    X_val,
    y_val,
    val_engine_ids,
    val_end_cycles,

    X_test,
    y_test
):

    print("\n" + "=" * 70)
    print("DATA VALIDATION")
    print("=" * 70)

    arrays = {

        "X_train": X_train,
        "y_train": y_train,

        "X_val": X_val,
        "y_val": y_val,

        "X_test": X_test,
        "y_test": y_test
    }

    # ------------------------------------------------------------
    # NaN
    # ------------------------------------------------------------

    print(
        "\nChecking NaN values..."
    )

    for name, array in arrays.items():

        if np.isnan(array).any():

            raise ValueError(
                f"NaN values detected in {name}"
            )

    print(
        "✓ No NaN values detected"
    )

    # ------------------------------------------------------------
    # Infinity
    # ------------------------------------------------------------

    print(
        "\nChecking infinite values..."
    )

    for name, array in arrays.items():

        if np.isinf(array).any():

            raise ValueError(
                f"Infinite values detected in {name}"
            )

    print(
        "✓ No infinite values detected"
    )

    # ------------------------------------------------------------
    # Metadata length
    # ------------------------------------------------------------

    print(
        "\nChecking physics metadata..."
    )

    if len(train_engine_ids) != len(X_train):

        raise ValueError(
            "Training engine metadata length "
            "does not match X_train."
        )

    if len(train_end_cycles) != len(X_train):

        raise ValueError(
            "Training cycle metadata length "
            "does not match X_train."
        )

    if len(val_engine_ids) != len(X_val):

        raise ValueError(
            "Validation engine metadata length "
            "does not match X_val."
        )

    if len(val_end_cycles) != len(X_val):

        raise ValueError(
            "Validation cycle metadata length "
            "does not match X_val."
        )

    print(
        "✓ Physics metadata matches sequences"
    )

    # ------------------------------------------------------------
    # RUL ranges
    # ------------------------------------------------------------

    print("\nRUL ranges")
    print("-" * 70)

    print(
        f"Training RUL   : "
        f"{y_train.min():.2f} -> "
        f"{y_train.max():.2f}"
    )

    print(
        f"Validation RUL : "
        f"{y_val.min():.2f} -> "
        f"{y_val.max():.2f}"
    )

    print(
        f"Test RUL       : "
        f"{y_test.min():.2f} -> "
        f"{y_test.max():.2f}"
    )


# ================================================================
# CREATE ORDERED BATCHES
# ================================================================

def create_ordered_batches(
    X,
    y,
    engine_ids,
    end_cycles,
    batch_size
):

    batches = []

    start = 0

    while start < len(X):

        end = min(
            start + batch_size,
            len(X)
        )

        batches.append(
            (
                X[start:end],
                y[start:end],
                engine_ids[start:end],
                end_cycles[start:end]
            )
        )

        start = end

    return batches


# ================================================================
# PHYSICS LOSS
# ================================================================

def calculate_physics_loss(
    predictions,
    engine_ids,
    end_cycles,
    y_batch
):

    # ------------------------------------------------------------
    # PREPARE DATA
    # ------------------------------------------------------------

    predictions = tf.reshape(
        predictions,
        [-1]
    )

    engine_ids = tf.reshape(
        engine_ids,
        [-1]
    )

    end_cycles = tf.reshape(
        end_cycles,
        [-1]
    )

    y_batch = tf.reshape(
        y_batch,
        [-1]
    )

    # ------------------------------------------------------------
    # NEED AT LEAST TWO OBSERVATIONS
    # ------------------------------------------------------------

    if predictions.shape[0] is not None:

        if predictions.shape[0] < 2:

            return tf.constant(
                0.0,
                dtype=tf.float32
            )

    # ------------------------------------------------------------
    # CONSECUTIVE OBSERVATIONS
    # ------------------------------------------------------------

    previous_prediction = predictions[:-1]
    current_prediction = predictions[1:]

    previous_target = y_batch[:-1]
    current_target = y_batch[1:]

    # ------------------------------------------------------------
    # SAME ENGINE
    # ------------------------------------------------------------

    same_engine = tf.equal(
        engine_ids[:-1],
        engine_ids[1:]
    )

    # ------------------------------------------------------------
    # CONSECUTIVE CYCLES
    # ------------------------------------------------------------

    consecutive_cycle = tf.equal(
        end_cycles[1:],
        end_cycles[:-1] + 1
    )

    # ------------------------------------------------------------
    # VALID PHYSICAL PAIRS
    # ------------------------------------------------------------

    valid_pair = tf.logical_and(
        same_engine,
        consecutive_cycle
    )

    valid_pair = tf.reshape(
        valid_pair,
        [-1]
    )

    # ------------------------------------------------------------
    # 1. MONOTONICITY CONSTRAINT
    #
    # RUL must not increase as the engine degrades.
    # ------------------------------------------------------------

    prediction_change = (
        current_prediction
        - previous_prediction
    )

    monotonic_violation = tf.nn.relu(
        prediction_change
    )

    valid_monotonic = tf.boolean_mask(
        monotonic_violation,
        valid_pair
    )

    # ------------------------------------------------------------
    # 2. TEMPORAL DEGRADATION-RATE CONSTRAINT
    #
    # If the target is at the 125-cycle cap, the expected
    # change is approximately 0.
    #
    # Once the target is below the cap, the expected RUL
    # change is approximately -1 cycle per cycle.
    # ------------------------------------------------------------

    expected_change = current_target - previous_target
    rate_error = tf.abs(
        prediction_change
        - expected_change
    )

    valid_rate_error = tf.boolean_mask(
        rate_error,
        valid_pair
    )

    # ------------------------------------------------------------
    # 3. SMOOTHNESS CONSTRAINT
    #
    # Penalize unusually large prediction jumps.
    # ------------------------------------------------------------

    valid_change = tf.boolean_mask(
        prediction_change,
        valid_pair
    )

    excessive_change = tf.nn.relu(
        tf.abs(valid_change) - 1.5
    )

    smoothness_loss = tf.reduce_mean(
        tf.square(
            excessive_change
        )
    )

    # ------------------------------------------------------------
    # NO VALID PAIRS
    # ------------------------------------------------------------

    def no_pairs():

        return tf.constant(
            0.0,
            dtype=tf.float32
        )

    # ------------------------------------------------------------
    # CALCULATE PHYSICS LOSS
    # ------------------------------------------------------------

    def calculate_loss():

        monotonic_loss = tf.reduce_mean(
            valid_monotonic
        )

        rate_loss = tf.reduce_mean(
            valid_rate_error
        )

        return (
            monotonic_loss
            + 0.5 * rate_loss
            + 0.25 * smoothness_loss
        )

    # ------------------------------------------------------------
    # RETURN
    # ------------------------------------------------------------

    return tf.cond(
        tf.size(valid_monotonic) > 0,
        calculate_loss,
        no_pairs
    )

# ================================================================
# TRAINING STEP
# ================================================================

@tf.function
def train_step(
    model,
    optimizer,
    X_batch,
    y_batch,
    engine_ids,
    end_cycles
):

    with tf.GradientTape() as tape:

        predictions = model(
            X_batch,
            training=True
        )

        predictions = tf.reshape(
            predictions,
            [-1]
        )

        y_batch = tf.reshape(
            y_batch,
            [-1]
        )

        # --------------------------------------------------------
        # DATA LOSS
        # --------------------------------------------------------

        mse_loss = tf.reduce_mean(
            tf.square(
                y_batch - predictions
            )
        )

        # --------------------------------------------------------
        # PHYSICS LOSS
        # --------------------------------------------------------

        physics_loss = calculate_physics_loss(
           predictions,
           engine_ids,
           end_cycles,
           y_batch
)
        # --------------------------------------------------------
        # TOTAL LOSS
        # --------------------------------------------------------

        total_loss = (
            mse_loss
            + PHYSICS_WEIGHT
            * physics_loss
        )

    gradients = tape.gradient(
        total_loss,
        model.trainable_variables
    )

    optimizer.apply_gradients(
        zip(
            gradients,
            model.trainable_variables
        )
    )

    return (
        total_loss,
        mse_loss,
        physics_loss
    )


# ================================================================
# VALIDATION STEP
# ================================================================

@tf.function
def validation_step(
    model,
    X_batch,
    y_batch,
    engine_ids,
    end_cycles
):

    predictions = model(
        X_batch,
        training=False
    )

    predictions = tf.reshape(
        predictions,
        [-1]
    )

    y_batch = tf.reshape(
        y_batch,
        [-1]
    )

    # ------------------------------------------------------------
    # MSE
    # ------------------------------------------------------------

    mse_loss = tf.reduce_mean(
        tf.square(
            y_batch - predictions
        )
    )

    # ------------------------------------------------------------
    # Physics
    # ------------------------------------------------------------
    
    physics_loss = calculate_physics_loss(
            predictions,
            engine_ids,
            end_cycles,
            y_batch
    )
    # ------------------------------------------------------------
    # Total
    # ------------------------------------------------------------

    total_loss = (
        mse_loss
        + PHYSICS_WEIGHT
        * physics_loss
    )

    return (
        total_loss,
        mse_loss,
        physics_loss
    )


# ================================================================
# RUN ONE EPOCH
# ================================================================

def run_epoch(
    model,
    optimizer,
    X,
    y,
    engine_ids,
    end_cycles,
    training=True
):

    batches = create_ordered_batches(
        X,
        y,
        engine_ids,
        end_cycles,
        BATCH_SIZE
    )

    total_losses = []
    mse_losses = []
    physics_losses = []

    for (
        X_batch,
        y_batch,
        engine_batch,
        cycle_batch
    ) in batches:

        X_batch = tf.convert_to_tensor(
            X_batch,
            dtype=tf.float32
        )

        y_batch = tf.convert_to_tensor(
            y_batch,
            dtype=tf.float32
        )

        engine_batch = tf.convert_to_tensor(
            engine_batch,
            dtype=tf.int32
        )

        cycle_batch = tf.convert_to_tensor(
            cycle_batch,
            dtype=tf.int32
        )

        if training:

            (
                total_loss,
                mse_loss,
                physics_loss
            ) = train_step(
                model,
                optimizer,
                X_batch,
                y_batch,
                engine_batch,
                cycle_batch
            )

        else:

            (
                total_loss,
                mse_loss,
                physics_loss
            ) = validation_step(
                model,
                X_batch,
                y_batch,
                engine_batch,
                cycle_batch
            )

        total_losses.append(
            float(
                total_loss.numpy()
            )
        )

        mse_losses.append(
            float(
                mse_loss.numpy()
            )
        )

        physics_losses.append(
            float(
                physics_loss.numpy()
            )
        )

    return (
        float(np.mean(total_losses)),
        float(np.mean(mse_losses)),
        float(np.mean(physics_losses))
    )


# ================================================================
# MAIN
# ================================================================

def main():

    print("=" * 70)
    print(
        "PHYSICS-INFORMED LSTM TRAINING"
    )
    print("=" * 70)

    # ------------------------------------------------------------
    # CONFIGURATION
    # ------------------------------------------------------------

    print("\nConfiguration")
    print("-" * 70)

    print(
        f"Window size       : {WINDOW_SIZE}"
    )

    print(
        f"Number of sensors : {NUM_SENSORS}"
    )

    print(
        f"LSTM units        : {LSTM_UNITS}"
    )

    print(
        f"Dropout           : {DROPOUT}"
    )

    print(
        f"Batch size        : {BATCH_SIZE}"
    )

    print(
        f"Epochs            : {EPOCHS}"
    )

    print(
        f"Learning rate     : {LEARNING_RATE}"
    )

    print(
        f"Physics weight    : {PHYSICS_WEIGHT}"
    )

    # ------------------------------------------------------------
    # LOAD DATA
    # ------------------------------------------------------------

    (
        X_train,
        y_train,
        train_engine_ids,
        train_end_cycles,

        X_val,
        y_val,
        val_engine_ids,
        val_end_cycles,

        X_test,
        y_test,
        test_engine_ids

    ) = load_data()

    # ------------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------------

    validate_data(
        X_train,
        y_train,
        train_engine_ids,
        train_end_cycles,

        X_val,
        y_val,
        val_engine_ids,
        val_end_cycles,

        X_test,
        y_test
    )

    # ------------------------------------------------------------
    # MODEL
    # ------------------------------------------------------------

    print("\n" + "=" * 70)
    print("BUILDING PI-LSTM")
    print("=" * 70)

    model = PhysicsInformedLSTM(
        num_sensors=NUM_SENSORS,
        lstm_units=LSTM_UNITS,
        dropout=DROPOUT,
        name="PI_LSTM"
    )

    dummy_input = tf.zeros(
        (
            1,
            WINDOW_SIZE,
            NUM_SENSORS
        ),
        dtype=tf.float32
    )

    model(
        dummy_input,
        training=False
    )

    print(
        "\nModel created successfully."
    )

    model.summary()

    # ------------------------------------------------------------
    # OPTIMIZER
    # ------------------------------------------------------------

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    # ------------------------------------------------------------
    # TRAINING
    # ------------------------------------------------------------

    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)

    history = {
        "loss": [],
        "mse": [],
        "physics_loss": [],
        "val_loss": [],
        "val_mse": [],
        "val_physics_loss": []
    }

    best_val_loss = float(
        "inf"
    )

    epochs_without_improvement = 0

    # ------------------------------------------------------------
    # EPOCH LOOP
    # ------------------------------------------------------------

    for epoch in range(EPOCHS):

        print(
            f"\nEpoch "
            f"{epoch + 1:02d}/{EPOCHS}"
        )

        # --------------------------------------------------------
        # TRAIN
        # --------------------------------------------------------

        (
            train_loss,
            train_mse,
            train_physics

        ) = run_epoch(
            model,
            optimizer,

            X_train,
            y_train,

            train_engine_ids,
            train_end_cycles,

            training=True
        )

        # --------------------------------------------------------
        # VALIDATION
        # --------------------------------------------------------

        (
            val_loss,
            val_mse,
            val_physics

        ) = run_epoch(
            model,
            optimizer,

            X_val,
            y_val,

            val_engine_ids,
            val_end_cycles,

            training=False
        )

        # --------------------------------------------------------
        # SAVE HISTORY
        # --------------------------------------------------------

        history["loss"].append(
            train_loss
        )

        history["mse"].append(
            train_mse
        )

        history["physics_loss"].append(
            train_physics
        )

        history["val_loss"].append(
            val_loss
        )

        history["val_mse"].append(
            val_mse
        )

        history["val_physics_loss"].append(
            val_physics
        )

        # --------------------------------------------------------
        # PRINT RESULTS
        # --------------------------------------------------------

        print(
            f"  Train Loss    : "
            f"{train_loss:.4f}"
        )

        print(
            f"  Train MSE     : "
            f"{train_mse:.4f}"
        )

        print(
            f"  Train Physics : "
            f"{train_physics:.6f}"
        )

        print(
            f"  Val Loss      : "
            f"{val_loss:.4f}"
        )

        print(
            f"  Val MSE       : "
            f"{val_mse:.4f}"
        )

        print(
            f"  Val Physics   : "
            f"{val_physics:.6f}"
        )

        # --------------------------------------------------------
        # BEST MODEL
        # --------------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            epochs_without_improvement = 0

            model.save(
                MODEL_FILE
            )

            print(
                f"  ✓ Best model saved "
                f"(Val Loss: "
                f"{val_loss:.4f})"
            )

        else:

            epochs_without_improvement += 1

            print(
                f"  No improvement "
                f"({epochs_without_improvement}/"
                f"{PATIENCE})"
            )

        # --------------------------------------------------------
        # EARLY STOPPING
        # --------------------------------------------------------

        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print(
                "\nEarly stopping triggered."
            )

            break

    # ============================================================
    # SAVE TRAINING HISTORY
    # ============================================================

    np.savez(
        HISTORY_FILE,

        loss=np.array(
            history["loss"]
        ),

        mse=np.array(
            history["mse"]
        ),

        physics_loss=np.array(
            history["physics_loss"]
        ),

        val_loss=np.array(
            history["val_loss"]
        ),

        val_mse=np.array(
            history["val_mse"]
        ),

        val_physics_loss=np.array(
            history["val_physics_loss"]
        )
    )

    # ============================================================
    # LOAD BEST MODEL
    # ============================================================

    print("\n" + "=" * 70)
    print("LOADING BEST MODEL")
    print("=" * 70)

    if MODEL_FILE.exists():

        model = tf.keras.models.load_model(
            MODEL_FILE,
            custom_objects={
                "PhysicsInformedLSTM":
                    PhysicsInformedLSTM
            }
        )

        print(
            "\n✓ Best model loaded:"
        )

        print(
            MODEL_FILE
        )

    else:

        print(
            "\nWARNING: Best model file "
            "not found."
        )

    # ============================================================
    # FINAL SUMMARY
    # ============================================================

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"\nBest validation loss : "
        f"{best_val_loss:.4f}"
    )

    print(
        f"Epochs completed     : "
        f"{len(history['loss'])}"
    )

    print(
        "\nFiles saved:"
    )

    print(
        f"  {MODEL_FILE}"
    )

    print(
        f"  {HISTORY_FILE}"
    )

    print("\n" + "=" * 70)


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":

    main()