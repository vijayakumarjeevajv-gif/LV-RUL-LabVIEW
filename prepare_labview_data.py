from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent

input_file = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "CMaps"
    / "test_FD001.txt"
)

output_file = (
    PROJECT_ROOT
    / "data"
    / "test_FD001_labview.tsv"
)

columns = [
    "unit_id",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
    "sensor_1",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_5",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_10",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_16",
    "sensor_17",
    "sensor_18",
    "sensor_19",
    "sensor_20",
    "sensor_21",
]

df = pd.read_csv(
    input_file,
    sep=r"\s+",
    header=None,
    names=columns
)

selected_columns = [
    "unit_id",
    "cycle",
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

labview_df = df[selected_columns]

labview_df.to_csv(
    output_file,
    sep="\t",
    index=False,
    header=False
)

print("LabVIEW data preparation successful")
print("Input :", input_file)
print("Output:", output_file)
print("Shape :", labview_df.shape)
print()
print(labview_df.head())