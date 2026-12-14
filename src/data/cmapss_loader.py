from pathlib import Path
import pandas as pd


# ============================================================
# C-MAPSS DATA LOADER
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "CMaps"

COLUMN_NAMES = (
    ["unit_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_cmapss(fd_number: str = "FD001"):
    """
    Load C-MAPSS training data, test data and RUL data.

    Parameters
    ----------
    fd_number : str
        Dataset subset, e.g. FD001, FD002, FD003, FD004.

    Returns
    -------
    train_df : pandas.DataFrame
    test_df : pandas.DataFrame
    rul_df : pandas.DataFrame
    """

    train_file = DATA_DIR / f"train_{fd_number}.txt"
    test_file = DATA_DIR / f"test_{fd_number}.txt"
    rul_file = DATA_DIR / f"RUL_{fd_number}.txt"

    # Check that files exist
    for file_path in [train_file, test_file, rul_file]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Could not find: {file_path}"
            )

    # Load training data
    train_df = pd.read_csv(
        train_file,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES
    )

    # Load test data
    test_df = pd.read_csv(
        test_file,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES
    )

    # Load test RUL values
    rul_df = pd.read_csv(
        rul_file,
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    return train_df, test_df, rul_df


def print_dataset_summary(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame
):
    """Print a basic summary of the loaded dataset."""

    print("\n" + "=" * 60)
    print("C-MAPSS DATASET SUMMARY")
    print("=" * 60)

    print(f"\nTraining rows       : {len(train_df):,}")
    print(f"Training engines    : {train_df['unit_id'].nunique():,}")
    print(f"Training cycles     : {train_df['cycle'].nunique():,}")

    print(f"\nTest rows           : {len(test_df):,}")
    print(f"Test engines        : {test_df['unit_id'].nunique():,}")
    print(f"Test RUL values     : {len(rul_df):,}")

    print("\nOperating settings:")
    for column in ["setting_1", "setting_2", "setting_3"]:
        print(
            f"  {column}: "
            f"min={train_df[column].min():.4f}, "
            f"max={train_df[column].max():.4f}"
        )

    print("\nSensor count:")
    print(" ", len([c for c in train_df.columns if c.startswith("sensor_")]))

    print("\nMissing values:")
    print(f"  Training: {train_df.isna().sum().sum()}")
    print(f"  Test    : {test_df.isna().sum().sum()}")
    print(f"  RUL     : {rul_df.isna().sum().sum()}")

    print("\nFirst 5 training rows:")
    print(train_df.head())

    print("\n" + "=" * 60)


if __name__ == "__main__":

    # Start with FD001
    train_data, test_data, test_rul = load_cmapss("FD001")

    print_dataset_summary(
        train_data,
        test_data,
        test_rul
    )