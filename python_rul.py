from pathlib import Path
import sys
import numpy as np
import tensorflow as tf


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT CUSTOM PI-LSTM CLASS
# ============================================================

from src.models.pi_lstm import PhysicsInformedLSTM


# ============================================================
# FILE PATHS
# ============================================================

MODEL_PATH = PROJECT_ROOT / "results" / "pi_lstm_FD001_exp4.keras"
SCALER_PATH = PROJECT_ROOT / "results" / "scaler_FD001.npz"


# ============================================================
# MODEL SETTINGS
# ============================================================

WINDOW_SIZE = 30
NUM_SENSORS = 14


# ============================================================
# LOAD SCALER
# ============================================================

scaler = np.load(SCALER_PATH)

MEAN = scaler["mean"].astype(np.float32)
STD = scaler["std"].astype(np.float32)


# ============================================================
# LOAD PI-LSTM MODEL
# ============================================================

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "PhysicsInformedLSTM": PhysicsInformedLSTM
    },
    compile=False
)


# ============================================================
# ENGINE HISTORY
# ============================================================

history = {}


# ============================================================
# PREDICT RUL
# ============================================================

def predict_rul(engine_id, cycle, sensor_data):

    # Convert inputs
    engine_id = int(engine_id)
    cycle = int(cycle)

    # Convert LabVIEW array to NumPy
    sensors = np.asarray(
        sensor_data,
        dtype=np.float32
    ).reshape(-1)

    # Check sensor count
    if len(sensors) != NUM_SENSORS:
        raise ValueError(
            f"Expected {NUM_SENSORS} sensors, "
            f"received {len(sensors)}"
        )

    # Normalize using training scaler
    sensors = (sensors - MEAN) / STD

    # Create engine history
    if engine_id not in history:
        history[engine_id] = []

    # Add current cycle
    history[engine_id].append(sensors)

    # Keep only latest 30 cycles
    history[engine_id] = history[engine_id][-WINDOW_SIZE:]

    # Need 30 cycles before prediction
    if len(history[engine_id]) < WINDOW_SIZE:
        return -1.0

    # Convert to array
    sequence = np.asarray(
        history[engine_id],
        dtype=np.float32
    )

    # Add batch dimension
    # (30,14) -> (1,30,14)
    sequence = np.expand_dims(
        sequence,
        axis=0
    )

    # Model prediction
    prediction = model.predict(
        sequence,
        verbose=0
    )

    # Return RUL
    return float(prediction[0][0])

def predict_all_rul(data_2d):
    data = np.asarray(data_2d, dtype=np.float32)

    if data.ndim != 2:
        raise ValueError("Expected a 2D array")

    if data.shape[1] != 16:
        raise ValueError(
            f"Expected 16 columns, received {data.shape[1]}"
        )

    results = np.full(data.shape[0], -1.0, dtype=np.float32)

    all_windows = []
    all_indices = []

    # Process each engine separately
    engine_ids = data[:, 0].astype(int)

    for engine_id in np.unique(engine_ids):

        engine_rows = data[engine_ids == engine_id]

        sensors = engine_rows[:, 2:16]

        # Scale sensors
        sensors = (sensors - MEAN) / STD

        if len(sensors) < WINDOW_SIZE:
            continue

        windows = []

        for i in range(WINDOW_SIZE - 1, len(sensors)):
            window = sensors[i - WINDOW_SIZE + 1:i + 1]
            windows.append(window)

            # Find original row index
            original_index = np.where(
                np.all(data == engine_rows[i], axis=1)
            )[0][0]

            all_indices.append(original_index)

        all_windows.extend(windows)

    if not all_windows:
        return results

    X = np.asarray(all_windows, dtype=np.float32)

    predictions = model.predict(
        X,
        batch_size=256,
        verbose=0
    ).reshape(-1)

    for index, prediction in zip(all_indices, predictions):
        results[index] = float(prediction)

    return results.tolist()