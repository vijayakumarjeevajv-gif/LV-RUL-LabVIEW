"""
Prepare FD004 test sequences for cross-condition generalization.

IMPORTANT:
- Model is trained on FD001.
- FD004 is treated as an unseen target domain.
- The scaler is fitted on FD001 training data and reused here.
- No FD004 training data is used to fit preprocessing.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "CMaps"
RESULTS_DIR = PROJECT_ROOT / "results"

TEST_FILE = DATA_DIR / "test_FD004.txt"
RUL_FILE = DATA_DIR / "RUL_FD004.txt"

FD001_SCALER_FILE = RESULTS_DIR / "scaler_FD001.npz"
OUTPUT_FILE = RESULTS_DIR / "sequences_FD004_test.npz"


# ============================================================
# Configuration
# ============================================================

WINDOW_SIZE = 30
RUL_CAP = 125

SENSOR_COLUMNS = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]


# ============================================================
# Helper: load C-MAPSS text file
# ============================================================

def load_cmapss_file(file_path):

    columns = (
        ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=columns,
        engine="python",
    )

    return df


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("FD004 TEST SEQUENCE GENERATION")
    print("Cross-condition generalization: FD001 -> FD004")
    print("=" * 70)

    # --------------------------------------------------------
    # Check required files
    # --------------------------------------------------------

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"FD004 test file not found:\n{TEST_FILE}"
        )

    if not RUL_FILE.exists():
        raise FileNotFoundError(
            f"FD004 RUL file not found:\n{RUL_FILE}"
        )

    if not FD001_SCALER_FILE.exists():
        raise FileNotFoundError(
            f"FD001 scaler not found:\n{FD001_SCALER_FILE}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load FD004 test data
    # --------------------------------------------------------

    print("\n[1/6] Loading FD004 test data...")

    test_df = load_cmapss_file(TEST_FILE)

    rul_df = pd.read_csv(
        RUL_FILE,
        header=None,
        names=["RUL"],
    )

    print(f"FD004 test rows: {len(test_df)}")
    print(f"FD004 test engines: {test_df['unit_id'].nunique()}")
    print(f"FD004 RUL entries: {len(rul_df)}")

    # --------------------------------------------------------
    # Validate engine/RUL count
    # --------------------------------------------------------

    engine_ids = sorted(test_df["unit_id"].unique())

    if len(engine_ids) != len(rul_df):
        raise ValueError(
            "Number of FD004 test engines does not match "
            "number of RUL entries."
        )

    # --------------------------------------------------------
    # Calculate FD004 RUL
    # --------------------------------------------------------

    print("\n[2/6] Calculating FD004 RUL values...")

    final_rul_by_engine = rul_df["RUL"].to_numpy(dtype=float)

    final_rul_map = {
        int(engine_id): float(final_rul_by_engine[index])
        for index, engine_id in enumerate(engine_ids)
    }

    max_cycle_by_engine = (
        test_df.groupby("unit_id")["cycle"]
        .max()
        .to_dict()
    )

    test_df["max_cycle"] = test_df["unit_id"].map(max_cycle_by_engine)

    test_df["final_rul"] = test_df["unit_id"].map(final_rul_map)

    if test_df["final_rul"].isna().any():
        raise ValueError(
            "Missing final RUL values for some FD004 engines."
        )

    test_df["RUL"] = (
        test_df["max_cycle"]
        - test_df["cycle"]
        + test_df["final_rul"]
    )

    # Apply the same RUL cap used for FD001.
    test_df["RUL"] = test_df["RUL"].clip(upper=RUL_CAP)

    # --------------------------------------------------------
    # Load FD001 training scaler
    # --------------------------------------------------------

    print("\n[3/6] Loading FD001 training scaler...")

    scaler_data = np.load(FD001_SCALER_FILE)

    scaler_mean = scaler_data["mean"].astype(np.float32)
    scaler_std = scaler_data["std"].astype(np.float32)

    if "sensor_columns" in scaler_data:

        scaler_sensor_columns = [
            str(x) for x in scaler_data["sensor_columns"]
        ]

        if scaler_sensor_columns != SENSOR_COLUMNS:
            raise ValueError(
                "FD001 scaler sensor columns do not match "
                "the FD004 sensor configuration."
            )

    if len(scaler_mean) != len(SENSOR_COLUMNS):
        raise ValueError(
            "FD001 scaler mean length does not match "
            "number of sensors."
        )

    if len(scaler_std) != len(SENSOR_COLUMNS):
        raise ValueError(
            "FD001 scaler std length does not match "
            "number of sensors."
        )

    if np.any(scaler_std == 0):
        raise ValueError(
            "FD001 scaler contains zero standard deviation."
        )

    print("Using scaler fitted on FD001 training data.")
    print("FD004 data is NOT used to fit the scaler.")

    # --------------------------------------------------------
    # Normalize FD004 using FD001 scaler
    # --------------------------------------------------------

    print("\n[4/6] Normalizing FD004 using FD001 scaler...")

    sensor_values = test_df[SENSOR_COLUMNS].to_numpy(
        dtype=np.float32
    )

    normalized_values = (
        sensor_values - scaler_mean
    ) / scaler_std

    normalized_values = normalized_values.astype(np.float32)

    # --------------------------------------------------------
    # Create final window for each FD004 test engine
    # --------------------------------------------------------

    print("\n[5/6] Creating final 30-cycle windows...")

    X_test = []
    y_test = []
    test_engine_ids = []
    test_end_cycles = []

    for engine_id in engine_ids:

        engine_mask = (
            test_df["unit_id"].to_numpy() == engine_id
        )

        engine_indices = np.where(engine_mask)[0]

        # ----------------------------------------------------
        # Normal case:
        # Engine has at least 30 observed cycles.
        # ----------------------------------------------------

        if len(engine_indices) >= WINDOW_SIZE:

            window_indices = engine_indices[-WINDOW_SIZE:]

            window = normalized_values[window_indices]

        # ----------------------------------------------------
        # Short-engine case:
        # Engine has fewer than 30 observed cycles.
        #
        # We keep all actual observations and left-pad the
        # beginning using the first observed sensor state.
        # ----------------------------------------------------

        else:

            actual_window = normalized_values[engine_indices]

            padding_length = WINDOW_SIZE - len(actual_window)

            padding = np.repeat(
                actual_window[0:1],
                padding_length,
                axis=0,
            )

            window = np.concatenate(
                [padding, actual_window],
                axis=0,
            )

        # ----------------------------------------------------
        # Final observed cycle and corresponding RUL
        # ----------------------------------------------------

        final_index = engine_indices[-1]

        target_rul = float(
            test_df.iloc[final_index]["RUL"]
        )

        end_cycle = int(
            test_df.iloc[final_index]["cycle"]
        )

        X_test.append(window)
        y_test.append(target_rul)
        test_engine_ids.append(int(engine_id))
        test_end_cycles.append(end_cycle)

    # --------------------------------------------------------
    # Convert to NumPy arrays
    # --------------------------------------------------------

    X_test = np.asarray(
        X_test,
        dtype=np.float32,
    )

    y_test = np.asarray(
        y_test,
        dtype=np.float32,
    )

    test_engine_ids = np.asarray(
        test_engine_ids,
        dtype=np.int32,
    )

    test_end_cycles = np.asarray(
        test_end_cycles,
        dtype=np.int32,
    )

    # --------------------------------------------------------
    # Validation checks
    # --------------------------------------------------------

    print("\n[6/6] Validating and saving...")

    if not np.isfinite(X_test).all():
        raise ValueError(
            "X_test contains NaN or infinite values."
        )

    if not np.isfinite(y_test).all():
        raise ValueError(
            "y_test contains NaN or infinite values."
        )

    if X_test.shape[1] != WINDOW_SIZE:
        raise ValueError(
            f"Unexpected window size: {X_test.shape}"
        )

    if X_test.shape[2] != len(SENSOR_COLUMNS):
        raise ValueError(
            f"Unexpected number of sensors: {X_test.shape}"
        )

    # --------------------------------------------------------
    # Save FD004 test sequences
    # --------------------------------------------------------

    np.savez_compressed(
        OUTPUT_FILE,
        X_test=X_test,
        y_test=y_test,
        test_engine_ids=test_engine_ids,
        test_end_cycles=test_end_cycles,
        sensor_columns=np.array(SENSOR_COLUMNS),
        window_size=np.array(WINDOW_SIZE),
        rul_cap=np.array(RUL_CAP),
        scaler_source=np.array("FD001 training scaler"),
        source_dataset=np.array("FD004"),
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FD004 SEQUENCE GENERATION COMPLETE")
    print("=" * 70)

    print("\nOutput file:")
    print(f"  {OUTPUT_FILE}")

    print("\nDataset shapes:")
    print(f"  X_test : {X_test.shape}")
    print(f"  y_test : {y_test.shape}")

    print("\nConfiguration:")
    print(f"  Engines       : {len(test_engine_ids)}")
    print(f"  Window size   : {WINDOW_SIZE}")
    print(f"  Sensors       : {len(SENSOR_COLUMNS)}")
    print(f"  RUL cap       : {RUL_CAP}")
    print(f"  Scaler source : FD001 training data")

    print("\nFD004 final RUL statistics:")
    print(f"  Minimum : {y_test.min():.2f}")
    print(f"  Maximum : {y_test.max():.2f}")
    print(f"  Mean    : {y_test.mean():.2f}")

    print("\nFirst 10 engines:")

    for i in range(min(10, len(test_engine_ids))):

        print(
            f"  Engine {test_engine_ids[i]:3d} | "
            f"End cycle {test_end_cycles[i]:3d} | "
            f"RUL {y_test[i]:6.1f}"
        )

    print("\nReady for FD001 -> FD004 model evaluation.")


if __name__ == "__main__":
    main()