"""
C-MAPSS FD001
Sequence Generation for Physics-Informed LSTM RUL Prediction

Pipeline:
Raw C-MAPSS data
        ↓
Processed training data with RUL
        ↓
Engine-level train/validation split
        ↓
Training-only normalization
        ↓
30-cycle sliding windows
        ↓
Train / Validation / Test sequences
        ↓
Engine IDs preserved for physics constraint
        ↓
sequences_FD001.npz
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "CMaps"
RESULTS_DIR = PROJECT_ROOT / "results"

PROCESSED_FILE = RESULTS_DIR / "train_FD001_with_RUL.csv"

TRAIN_FILE = DATA_DIR / "train_FD001.txt"
TEST_FILE = DATA_DIR / "test_FD001.txt"
RUL_FILE = DATA_DIR / "RUL_FD001.txt"


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 30
RUL_CAP = 125
RANDOM_SEED = 42


# ============================================================
# SELECTED SENSORS
# ============================================================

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
# LOAD PROCESSED TRAINING DATA
# ============================================================

def load_training_data():

    print("\nLoading processed FD001 training data...")

    if not PROCESSED_FILE.exists():

        raise FileNotFoundError(
            f"\nProcessed training file not found:\n"
            f"{PROCESSED_FILE}\n\n"
            f"Run this first:\n"
            f"python src/data/rul_preprocessing.py"
        )

    df = pd.read_csv(PROCESSED_FILE)

    print(
        f"Loaded processed training data: "
        f"{len(df):,} rows"
    )

    print(
        f"Engines: "
        f"{df['unit_id'].nunique()}"
    )

    return df


# ============================================================
# LOAD TEST DATA + CALCULATE TEST RUL
# ============================================================

def load_test_data():

    print("\nLoading C-MAPSS FD001 test data...")

    columns = [
        "unit_id",
        "cycle",
        "setting_1",
        "setting_2",
        "setting_3",
    ]

    columns += [
        f"sensor_{i}"
        for i in range(1, 22)
    ]

    if not TEST_FILE.exists():

        raise FileNotFoundError(
            f"Test file not found:\n{TEST_FILE}"
        )

    test_df = pd.read_csv(
        TEST_FILE,
        sep=r"\s+",
        header=None,
        names=columns
    )

    if not RUL_FILE.exists():

        raise FileNotFoundError(
            f"RUL file not found:\n{RUL_FILE}"
        )

    rul_df = pd.read_csv(
        RUL_FILE,
        sep=r"\s+",
        header=None
    )

    final_rul_values = pd.to_numeric(
        rul_df.iloc[:, 0],
        errors="coerce"
    ).to_numpy(dtype=float)

    print("\nRUL FILE CHECK")
    print("-" * 60)

    print(
        f"RUL values loaded: "
        f"{len(final_rul_values)}"
    )

    print(
        f"First 5 RUL values: "
        f"{final_rul_values[:5]}"
    )

    print(
        f"Last 5 RUL values: "
        f"{final_rul_values[-5:]}"
    )

    if np.isnan(final_rul_values).any():

        raise ValueError(
            "RUL_FD001.txt contains "
            "NaN or non-numeric values."
        )

    test_engine_ids = sorted(
        test_df["unit_id"].unique()
    )

    number_of_test_engines = len(
        test_engine_ids
    )

    print(
        f"\nTest engines: "
        f"{number_of_test_engines}"
    )

    if len(final_rul_values) != number_of_test_engines:

        raise ValueError(
            "\nMismatch between test engines and RUL values!\n"
            f"Test engines = {number_of_test_engines}\n"
            f"RUL values   = {len(final_rul_values)}"
        )

    # --------------------------------------------------------
    # ENGINE → FINAL RUL MAPPING
    # --------------------------------------------------------

    rul_mapping = {}

    for engine_id, rul_value in zip(
        test_engine_ids,
        final_rul_values
    ):

        rul_mapping[int(engine_id)] = float(rul_value)

    print("\nRUL MAPPING CHECK")
    print("-" * 60)

    print("First 5 engines:")

    for engine_id in test_engine_ids[:5]:

        print(
            f"Engine {engine_id}: "
            f"final RUL = "
            f"{rul_mapping[engine_id]}"
        )

    print("...")

    print("Last 5 engines:")

    for engine_id in test_engine_ids[-5:]:

        print(
            f"Engine {engine_id}: "
            f"final RUL = "
            f"{rul_mapping[engine_id]}"
        )

    # --------------------------------------------------------
    # LAST OBSERVED CYCLE
    # --------------------------------------------------------

    max_cycles = (
        test_df
        .groupby("unit_id")["cycle"]
        .max()
        .rename("max_cycle")
    )

    test_df = test_df.merge(
        max_cycles,
        on="unit_id",
        how="left"
    )

    # --------------------------------------------------------
    # ASSIGN FINAL RUL
    # --------------------------------------------------------

    test_df["final_rul"] = (
        test_df["unit_id"]
        .map(rul_mapping)
    )

    if test_df["final_rul"].isna().any():

        missing_engines = (
            test_df.loc[
                test_df["final_rul"].isna(),
                "unit_id"
            ]
            .unique()
        )

        raise ValueError(
            "\nRUL mapping failed.\n"
            f"Missing engines: {missing_engines}"
        )

    # --------------------------------------------------------
    # CALCULATE TEST RUL
    # --------------------------------------------------------

    test_df["RUL"] = (
        test_df["max_cycle"]
        - test_df["cycle"]
        + test_df["final_rul"]
    )

    # --------------------------------------------------------
    # REMOVE TEMPORARY COLUMNS
    # --------------------------------------------------------

    test_df.drop(
        columns=[
            "max_cycle",
            "final_rul",
        ],
        inplace=True
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if test_df["RUL"].isna().any():

        raise ValueError(
            "NaN values detected "
            "in calculated test RUL."
        )

    if np.isinf(test_df["RUL"]).any():

        raise ValueError(
            "Infinite values detected "
            "in calculated test RUL."
        )

    print("\nTEST RUL CALCULATION")
    print("-" * 60)

    print("✓ Test RUL calculation successful")

    print(
        f"Test RUL minimum: "
        f"{test_df['RUL'].min():.2f}"
    )

    print(
        f"Test RUL maximum: "
        f"{test_df['RUL'].max():.2f}"
    )

    print(
        f"Loaded test data: "
        f"{len(test_df):,} rows"
    )

    print(
        f"Test engines: "
        f"{test_df['unit_id'].nunique()}"
    )

    return test_df


# ============================================================
# ENGINE-LEVEL TRAIN / VALIDATION SPLIT
# ============================================================

def split_engines(df):

    engines = np.array(
        sorted(df["unit_id"].unique())
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    rng.shuffle(engines)

    split_index = int(
        len(engines) * 0.80
    )

    train_engines = np.sort(
        engines[:split_index]
    )

    val_engines = np.sort(
        engines[split_index:]
    )

    train_df = df[
        df["unit_id"].isin(train_engines)
    ].copy()

    val_df = df[
        df["unit_id"].isin(val_engines)
    ].copy()

    print("\nENGINE SPLIT")
    print("-" * 60)

    print(
        f"Training engines   : "
        f"{len(train_engines)}"
    )

    print(
        f"Validation engines : "
        f"{len(val_engines)}"
    )

    print(
        f"Training rows      : "
        f"{len(train_df):,}"
    )

    print(
        f"Validation rows    : "
        f"{len(val_df):,}"
    )

    print("\nTraining engine IDs:")
    print(train_engines)

    print("\nValidation engine IDs:")
    print(val_engines)

    return (
        train_df,
        val_df,
        train_engines,
        val_engines
    )


# ============================================================
# FIT NORMALIZATION
# ============================================================

def fit_scaler(train_df):

    mean = (
        train_df[SENSOR_COLUMNS]
        .mean()
        .values
    )

    std = (
        train_df[SENSOR_COLUMNS]
        .std()
        .values
    )

    std[std < 1e-8] = 1.0

    return mean, std


# ============================================================
# NORMALIZE SENSOR DATA
# ============================================================

def normalize(
    df,
    mean,
    std
):

    df = df.copy()

    values = (
        df[SENSOR_COLUMNS].values
    )

    values = (
        values - mean
    ) / std

    df[SENSOR_COLUMNS] = values

    return df


# ============================================================
# CREATE TRAIN / VALIDATION SEQUENCES
#
# IMPORTANT:
# Engine IDs are preserved.
#
# For every window:
#
# X[i]      = 30-cycle sensor window
# y[i]      = RUL at final cycle of window
# engine[i] = engine that produced this window
#
# This allows train.py to later calculate:
#
# Physics loss =
# penalty when predicted RUL increases
# as the same engine moves forward.
# ============================================================

def create_sequences(
    df,
    window_size
):

    X = []
    y = []
    engine_ids = []
    end_cycles = []

    # --------------------------------------------------------
    # PROCESS EACH ENGINE SEPARATELY
    # --------------------------------------------------------

    for engine_id, engine_df in (
        df.groupby("unit_id", sort=True)
    ):

        # ALWAYS preserve temporal order

        engine_df = (
            engine_df
            .sort_values("cycle")
            .reset_index(drop=True)
        )

        sensor_values = (
            engine_df[SENSOR_COLUMNS]
            .values
        )

        rul_values = (
            engine_df["RUL"]
            .values
        )

        cycle_values = (
            engine_df["cycle"]
            .values
        )

        # ----------------------------------------------------
        # RUL CLIPPING
        # ----------------------------------------------------

        rul_values = np.minimum(
            rul_values,
            RUL_CAP
        )

        # ----------------------------------------------------
        # CHECK WINDOW LENGTH
        # ----------------------------------------------------

        if len(engine_df) < window_size:

            continue

        # ----------------------------------------------------
        # SLIDING WINDOWS
        # ----------------------------------------------------

        for end_idx in range(
            window_size,
            len(engine_df) + 1
        ):

            start_idx = (
                end_idx - window_size
            )

            window = (
                sensor_values[
                    start_idx:end_idx
                ]
            )

            target_rul = (
                rul_values[
                    end_idx - 1
                ]
            )

            target_cycle = (
                cycle_values[
                    end_idx - 1
                ]
            )

            X.append(window)

            y.append(target_rul)

            engine_ids.append(
                engine_id
            )

            end_cycles.append(
                target_cycle
            )

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.float32
    )

    engine_ids = np.asarray(
        engine_ids,
        dtype=np.int32
    )

    end_cycles = np.asarray(
        end_cycles,
        dtype=np.int32
    )

    return (
        X,
        y,
        engine_ids,
        end_cycles
    )


# ============================================================
# CREATE TEST SEQUENCES
# ============================================================

def create_test_sequences(
    df,
    window_size
):

    X = []
    y = []
    engine_ids = []
    end_cycles = []

    # --------------------------------------------------------
    # ONE FINAL WINDOW PER ENGINE
    # --------------------------------------------------------

    for engine_id, engine_df in (
        df.groupby("unit_id", sort=True)
    ):

        engine_df = (
            engine_df
            .sort_values("cycle")
            .reset_index(drop=True)
        )

        sensor_values = (
            engine_df[SENSOR_COLUMNS]
            .values
        )

        cycle_values = (
            engine_df["cycle"]
            .values
        )

        if len(engine_df) < window_size:

            continue

        # ----------------------------------------------------
        # LAST WINDOW
        # ----------------------------------------------------

        window = (
            sensor_values[-window_size:]
        )

        final_rul = (
            engine_df["RUL"].iloc[-1]
        )

        final_rul = min(
            final_rul,
            RUL_CAP
        )

        final_cycle = (
            cycle_values[-1]
        )

        X.append(window)

        y.append(final_rul)

        engine_ids.append(
            engine_id
        )

        end_cycles.append(
            final_cycle
        )

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.float32
    )

    engine_ids = np.asarray(
        engine_ids,
        dtype=np.int32
    )

    end_cycles = np.asarray(
        end_cycles,
        dtype=np.int32
    )

    return (
        X,
        y,
        engine_ids,
        end_cycles
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print(
        "C-MAPSS FD001 - SEQUENCE GENERATION"
    )
    print("=" * 70)

    print(
        f"\nWindow size : {WINDOW_SIZE}"
    )

    print(
        f"RUL cap     : {RUL_CAP}"
    )

    print(
        f"Sensors     : {len(SENSOR_COLUMNS)}"
    )

    print("\nSelected sensors:")

    print(
        ", ".join(SENSOR_COLUMNS)
    )

    # ========================================================
    # STEP 1 — LOAD TRAINING DATA
    # ========================================================

    train_df = load_training_data()

    # ========================================================
    # STEP 2 — LOAD TEST DATA
    # ========================================================

    test_df = load_test_data()

    # ========================================================
    # STEP 3 — ENGINE SPLIT
    # ========================================================

    (
        train_split,
        val_split,
        train_engine_list,
        val_engine_list
    ) = split_engines(train_df)

    # ========================================================
    # STEP 4 — FIT NORMALIZATION
    # ========================================================

    print("\n" + "=" * 70)
    print("FITTING NORMALIZATION")
    print("=" * 70)

    mean, std = fit_scaler(
        train_split
    )

    print("\nTraining sensor means:")

    for sensor, value in zip(
        SENSOR_COLUMNS,
        mean
    ):

        print(
            f"{sensor:>10}: {value: .6f}"
        )

    print("\nTraining sensor standard deviations:")

    for sensor, value in zip(
        SENSOR_COLUMNS,
        std
    ):

        print(
            f"{sensor:>10}: {value: .6f}"
        )

    # ========================================================
    # STEP 5 — NORMALIZE
    # ========================================================

    train_norm = normalize(
        train_split,
        mean,
        std
    )

    val_norm = normalize(
        val_split,
        mean,
        std
    )

    test_norm = normalize(
        test_df,
        mean,
        std
    )

    # ========================================================
    # STEP 6 — TRAIN SEQUENCES
    # ========================================================

    print("\n" + "=" * 70)
    print(
        "CREATING TRAINING SEQUENCES"
    )
    print("=" * 70)

    (
        X_train,
        y_train,
        train_engine_ids,
        train_end_cycles
    ) = create_sequences(
        train_norm,
        WINDOW_SIZE
    )

    print(
        f"X_train shape: "
        f"{X_train.shape}"
    )

    print(
        f"y_train shape: "
        f"{y_train.shape}"
    )

    print(
        f"train_engine_ids shape: "
        f"{train_engine_ids.shape}"
    )

    print(
        f"train_end_cycles shape: "
        f"{train_end_cycles.shape}"
    )

    # ========================================================
    # STEP 7 — VALIDATION SEQUENCES
    # ========================================================

    print("\n" + "=" * 70)
    print(
        "CREATING VALIDATION SEQUENCES"
    )
    print("=" * 70)

    (
        X_val,
        y_val,
        val_engine_ids,
        val_end_cycles
    ) = create_sequences(
        val_norm,
        WINDOW_SIZE
    )

    print(
        f"X_val shape: "
        f"{X_val.shape}"
    )

    print(
        f"y_val shape: "
        f"{y_val.shape}"
    )

    print(
        f"val_engine_ids shape: "
        f"{val_engine_ids.shape}"
    )

    print(
        f"val_end_cycles shape: "
        f"{val_end_cycles.shape}"
    )

    # ========================================================
    # STEP 8 — TEST SEQUENCES
    # ========================================================

    print("\n" + "=" * 70)
    print(
        "CREATING TEST SEQUENCES"
    )
    print("=" * 70)

    (
        X_test,
        y_test,
        test_engine_ids,
        test_end_cycles
    ) = create_test_sequences(
        test_norm,
        WINDOW_SIZE
    )

    print(
        f"X_test shape: "
        f"{X_test.shape}"
    )

    print(
        f"y_test shape: "
        f"{y_test.shape}"
    )

    print(
        f"test_engine_ids shape: "
        f"{test_engine_ids.shape}"
    )

    print(
        f"Test engines: "
        f"{len(test_engine_ids)}"
    )

    # ========================================================
    # STEP 9 — FINAL DATA VALIDATION
    # ========================================================

    print("\n" + "=" * 70)
    print(
        "FINAL DATA VALIDATION"
    )
    print("=" * 70)

    arrays = {

        "X_train": X_train,
        "y_train": y_train,

        "X_val": X_val,
        "y_val": y_val,

        "X_test": X_test,
        "y_test": y_test,

        "train_engine_ids": train_engine_ids,
        "val_engine_ids": val_engine_ids,
        "test_engine_ids": test_engine_ids,

        "train_end_cycles": train_end_cycles,
        "val_end_cycles": val_end_cycles,
        "test_end_cycles": test_end_cycles,
    }

    for name, array in arrays.items():

        if np.isnan(array).any():

            raise ValueError(
                f"NaN detected in {name}"
            )

        if np.isinf(array).any():

            raise ValueError(
                f"Infinity detected in {name}"
            )

    # --------------------------------------------------------
    # CHECK ENGINE IDS MATCH SAMPLE COUNTS
    # --------------------------------------------------------

    if len(train_engine_ids) != len(X_train):

        raise ValueError(
            "Training engine ID count does not "
            "match training sequence count."
        )

    if len(val_engine_ids) != len(X_val):

        raise ValueError(
            "Validation engine ID count does not "
            "match validation sequence count."
        )

    if len(test_engine_ids) != len(X_test):

        raise ValueError(
            "Test engine ID count does not "
            "match test sequence count."
        )

    print(
        "✓ No NaN values detected"
    )

    print(
        "✓ No infinite values detected"
    )

    print(
        "✓ Engine IDs match sequence counts"
    )

    print(
        "✓ Temporal ordering preserved inside engines"
    )

    # ========================================================
    # STEP 10 — SAVE SEQUENCES
    # ========================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sequence_file = (
        RESULTS_DIR
        / "sequences_FD001.npz"
    )

    np.savez_compressed(

        sequence_file,

        # Data
        X_train=X_train,
        y_train=y_train,

        X_val=X_val,
        y_val=y_val,

        X_test=X_test,
        y_test=y_test,

        # ----------------------------------------------------
        # ENGINE METADATA
        # ----------------------------------------------------

        train_engine_ids=train_engine_ids,
        val_engine_ids=val_engine_ids,
        test_engine_ids=test_engine_ids,

        # ----------------------------------------------------
        # CYCLE METADATA
        # ----------------------------------------------------

        train_end_cycles=train_end_cycles,
        val_end_cycles=val_end_cycles,
        test_end_cycles=test_end_cycles,

        # ----------------------------------------------------
        # CONFIGURATION
        # ----------------------------------------------------

        sensor_columns=np.array(
            SENSOR_COLUMNS
        ),

        window_size=np.array(
            WINDOW_SIZE
        ),

        rul_cap=np.array(
            RUL_CAP
        ),

        # Store complete engine split as well
        train_engine_list=train_engine_list,
        val_engine_list=val_engine_list,
    )

    # ========================================================
    # STEP 11 — SAVE SCALER
    # ========================================================

    scaler_file = (
        RESULTS_DIR
        / "scaler_FD001.npz"
    )

    np.savez(
        scaler_file,

        mean=mean,
        std=std,

        sensor_columns=np.array(
            SENSOR_COLUMNS
        ),
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print(
        "SEQUENCE GENERATION COMPLETE"
    )
    print("=" * 70)

    print("\nDataset shapes:")

    print(
        f"  X_train : {X_train.shape}"
    )

    print(
        f"  y_train : {y_train.shape}"
    )

    print(
        f"  X_val   : {X_val.shape}"
    )

    print(
        f"  y_val   : {y_val.shape}"
    )

    print(
        f"  X_test  : {X_test.shape}"
    )

    print(
        f"  y_test  : {y_test.shape}"
    )

    print("\nMetadata:")

    print(
        f"  Train engine IDs : "
        f"{train_engine_ids.shape}"
    )

    print(
        f"  Val engine IDs   : "
        f"{val_engine_ids.shape}"
    )

    print(
        f"  Test engine IDs  : "
        f"{test_engine_ids.shape}"
    )

    print(
        f"  Train cycles     : "
        f"{train_end_cycles.shape}"
    )

    print(
        f"  Val cycles       : "
        f"{val_end_cycles.shape}"
    )

    print(
        f"  Test cycles      : "
        f"{test_end_cycles.shape}"
    )

    print("\nRUL ranges after clipping:")

    print(
        f"  Train: "
        f"{y_train.min():.1f} -> "
        f"{y_train.max():.1f}"
    )

    print(
        f"  Val  : "
        f"{y_val.min():.1f} -> "
        f"{y_val.max():.1f}"
    )

    print(
        f"  Test : "
        f"{y_test.min():.1f} -> "
        f"{y_test.max():.1f}"
    )

    print("\nFiles saved:")

    print(
        f"  {sequence_file}"
    )

    print(
        f"  {scaler_file}"
    )

    print("\nPhysics metadata:")

    print(
        "  ✓ Engine IDs preserved"
    )

    print(
        "  ✓ End-cycle positions preserved"
    )

    print(
        "  ✓ Consecutive windows remain ordered"
    )

    print(
        "\nNext stage:"
    )

    print(
        "  Update train.py to use "
        "engine-aware physics loss."
    )

    print("\n" + "=" * 70)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()