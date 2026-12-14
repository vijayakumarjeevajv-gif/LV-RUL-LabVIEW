from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "CMaps"
TEST_FILE = DATA_DIR / "test_FD004.txt"

WINDOW_SIZE = 30


def main():

    print("=" * 70)
    print("FD004 SHORT-ENGINE PADDING VERIFICATION")
    print("=" * 70)

    columns = (
        ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    test_df = pd.read_csv(
        TEST_FILE,
        sep=r"\s+",
        header=None,
        names=columns,
        engine="python",
    )

    engine_lengths = (
        test_df.groupby("unit_id")["cycle"]
        .count()
    )

    short_engines = engine_lengths[
        engine_lengths < WINDOW_SIZE
    ]

    print(f"\nTotal FD004 test engines : {len(engine_lengths)}")
    print(f"Window size              : {WINDOW_SIZE}")
    print(
        f"Engines with >= 30 cycles: "
        f"{(engine_lengths >= WINDOW_SIZE).sum()}"
    )
    print(
        f"Engines with < 30 cycles : "
        f"{len(short_engines)}"
    )

    if len(short_engines) > 0:

        print("\nShort engines:")

        for engine_id, cycles in short_engines.items():

            print(
                f"  Engine {int(engine_id):3d} : "
                f"{int(cycles):2d} cycles"
            )

        print("\nThese engines required left-padding.")

    else:

        print("\nNo engines required padding.")

    # --------------------------------------------------------
    # Verify generated sequence file
    # --------------------------------------------------------

    sequence_file = (
        PROJECT_ROOT
        / "results"
        / "sequences_FD004_test.npz"
    )

    data = np.load(sequence_file)

    X_test = data["X_test"]

    print("\nGenerated FD004 sequence shape:")
    print(f"  X_test = {X_test.shape}")

    print("\nVerification complete.")


if __name__ == "__main__":
    main()