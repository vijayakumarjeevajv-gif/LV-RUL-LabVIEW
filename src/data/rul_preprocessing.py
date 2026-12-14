from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# IMPORT C-MAPSS LOADER
# ============================================================

CURRENT_DIR = Path(__file__).resolve().parent

if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from cmapss_loader import load_cmapss


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)


# ============================================================
# GENERATE TRAINING RUL
# ============================================================

def add_training_rul(train_df):
    """
    Generate RUL labels for the C-MAPSS training data.

    For each engine:

        RUL = final_cycle - current_cycle

    Example:

        cycle 1   -> RUL = 99
        cycle 2   -> RUL = 98
        ...
        cycle 100 -> RUL = 0
    """

    df = train_df.copy()

    # Find the final cycle of every engine
    max_cycles = (
        df.groupby("unit_id")["cycle"]
        .max()
        .rename("max_cycle")
    )

    # Attach final cycle to every observation
    df = df.merge(
        max_cycles,
        on="unit_id",
        how="left"
    )

    # Calculate RUL
    df["RUL"] = df["max_cycle"] - df["cycle"]

    # Remove helper column
    df.drop(
        columns=["max_cycle"],
        inplace=True
    )

    return df


# ============================================================
# VERIFY RUL
# ============================================================

def verify_rul(train_df):
    """Perform basic checks on generated RUL labels."""

    print("\n" + "=" * 70)
    print("RUL VERIFICATION")
    print("=" * 70)

    print("\nRUL statistics:")
    print(train_df["RUL"].describe())

    print("\nMinimum RUL:", train_df["RUL"].min())
    print("Maximum RUL:", train_df["RUL"].max())

    # Check final cycle of every engine
    final_rows = (
        train_df
        .sort_values(["unit_id", "cycle"])
        .groupby("unit_id")
        .tail(1)
    )

    final_rul_values = final_rows["RUL"].unique()

    print("\nRUL values at final cycle:")
    print(final_rul_values)

    if (final_rows["RUL"] == 0).all():
        print("\n✓ Every training engine has RUL = 0 at failure.")
    else:
        print("\n✗ RUL verification failed.")

    # Check for negative RUL
    negative_count = (train_df["RUL"] < 0).sum()

    print("\nNegative RUL values:", negative_count)

    if negative_count == 0:
        print("✓ No negative RUL values.")

    print("\n" + "=" * 70)


# ============================================================
# CHECK MONOTONICITY
# ============================================================

def check_rul_monotonicity(train_df):
    """
    Verify that RUL decreases as engine cycle increases.
    """

    violations = []

    for unit_id, engine_data in train_df.groupby("unit_id"):

        engine_data = engine_data.sort_values("cycle")

        rul_values = engine_data["RUL"].values

        # RUL should never increase
        increases = (rul_values[1:] > rul_values[:-1]).sum()

        if increases > 0:
            violations.append(
                (unit_id, increases)
            )

    print("\n" + "=" * 70)
    print("RUL MONOTONICITY CHECK")
    print("=" * 70)

    if not violations:
        print("\n✓ RUL is monotonically decreasing for all engines.")
    else:
        print("\n✗ RUL monotonicity violations detected:")
        print(violations)

    print("\n" + "=" * 70)


# ============================================================
# PLOT RUL TRAJECTORIES
# ============================================================

def plot_rul_examples(train_df):

    selected_engines = [1, 2, 3]

    plt.figure(figsize=(10, 6))

    for engine_id in selected_engines:

        engine_data = train_df[
            train_df["unit_id"] == engine_id
        ]

        plt.plot(
            engine_data["cycle"],
            engine_data["RUL"],
            label=f"Engine {engine_id}"
        )

    plt.xlabel("Engine Cycle")
    plt.ylabel("Remaining Useful Life (RUL)")

    plt.title(
        "C-MAPSS FD001 - RUL Trajectories"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    output_file = (
        PLOTS_DIR /
        "rul_trajectories_FD001.png"
    )

    plt.savefig(
        output_file,
        dpi=200
    )

    plt.show()

    print(f"\nRUL plot saved to:\n{output_file}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\nLoading C-MAPSS FD001...")

    train_df, test_df, rul_df = load_cmapss("FD001")

    print(
        f"Loaded {len(train_df):,} training observations "
        f"from {train_df['unit_id'].nunique()} engines."
    )

    # Generate RUL
    train_with_rul = add_training_rul(train_df)

    # Verify
    verify_rul(train_with_rul)

    # Check monotonicity
    check_rul_monotonicity(train_with_rul)

    # Save processed training data
    output_file = (
        RESULTS_DIR /
        "train_FD001_with_RUL.csv"
    )

    train_with_rul.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nProcessed training data saved to:\n{output_file}"
    )

    # Plot RUL
    plot_rul_examples(train_with_rul)

    print("\nRUL preprocessing completed successfully.")