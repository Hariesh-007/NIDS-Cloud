
from pathlib import Path
from collections import Counter
import json

import numpy as np
import pandas as pd

INPUT_FILE = Path("data/processed/cicids2017_combined.csv")
REPORT_DIR = Path("data/reports")

CHUNK_SIZE = 100_000


def run_eda():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    label_counts = Counter()
    feature_stats = {}

    total_rows = 0
    numeric_columns = None

    print("Starting CICIDS2017 exploratory analysis...")

    for chunk in pd.read_csv(
        INPUT_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        chunk.columns = chunk.columns.astype(str).str.strip()

        if "Label" not in chunk.columns:
            raise ValueError("Label column not found.")

        if numeric_columns is None:
            numeric_columns = [
                col for col in chunk.columns
                if col != "Label"
            ]

            for col in numeric_columns:
                feature_stats[col] = {
                    "count": 0,
                    "invalid": 0,
                    "infinite": 0,
                    "sum": 0.0,
                    "sum_squares": 0.0,
                    "min": None,
                    "max": None
                }

        total_rows += len(chunk)

        # Attack category distribution
        labels = (
            chunk["Label"]
            .astype("string")
            .str.strip()
            .fillna("<MISSING>")
        )

        label_counts.update(labels.value_counts().to_dict())

        # Numeric feature statistics
        for col in numeric_columns:

            original = chunk[col]

            values = pd.to_numeric(
                original.astype("string").str.strip(),
                errors="coerce"
            )

            invalid = (
                original.notna() & values.isna()
            ).sum()

            array = values.to_numpy(
                dtype=np.float64,
                na_value=np.nan
            )

            finite_mask = np.isfinite(array)

            finite_values = array[finite_mask]

            stats = feature_stats[col]

            stats["invalid"] += int(invalid)
            stats["infinite"] += int(np.isinf(array).sum())

            if len(finite_values) == 0:
                continue

            stats["count"] += len(finite_values)
            stats["sum"] += float(finite_values.sum())
            stats["sum_squares"] += float(
                np.square(finite_values).sum()
            )

            current_min = float(finite_values.min())
            current_max = float(finite_values.max())

            if stats["min"] is None:
                stats["min"] = current_min
                stats["max"] = current_max
            else:
                stats["min"] = min(stats["min"], current_min)
                stats["max"] = max(stats["max"], current_max)

        print(f"Analyzed {total_rows:,} records...")

    # Label distribution report
    label_report = []

    for label, count in label_counts.most_common():

        percentage = count / total_rows * 100

        label_report.append({
            "attack_type": label,
            "records": count,
            "percentage": round(percentage, 4)
        })

    label_df = pd.DataFrame(label_report)

    label_df.to_csv(
        REPORT_DIR / "attack_distribution.csv",
        index=False
    )

    # Feature summary report
    feature_report = []

    for col, stats in feature_stats.items():

        count = stats["count"]

        if count:
            mean = stats["sum"] / count

            variance = max(
                0.0,
                stats["sum_squares"] / count - mean ** 2
            )

            std = np.sqrt(variance)

        else:
            mean = None
            std = None

        feature_report.append({
            "feature": col,
            "valid_values": count,
            "mean": mean,
            "std": std,
            "min": stats["min"],
            "max": stats["max"],
            "invalid_values": stats["invalid"],
            "infinite_values": stats["infinite"]
        })

    feature_df = pd.DataFrame(feature_report)

    feature_df.to_csv(
        REPORT_DIR / "feature_summary.csv",
        index=False
    )

    # Overall report
    report = {
        "dataset": INPUT_FILE.name,
        "total_records": total_rows,
        "total_features": len(numeric_columns),
        "number_of_classes": len(label_counts),
        "class_distribution": dict(label_counts),
        "feature_summary_file": "feature_summary.csv",
        "attack_distribution_file": "attack_distribution.csv"
    }

    with open(
        REPORT_DIR / "eda_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 60)
    print("EDA COMPLETED")
    print("=" * 60)

    print("Total records:", f"{total_rows:,}")
    print("Total numeric features:", len(numeric_columns))
    print("Attack categories:", len(label_counts))

    print("\nATTACK DISTRIBUTION")

    print(label_df.to_string(index=False))

    print("\nReports saved in:", REPORT_DIR)


if __name__ == "__main__":
    run_eda()
