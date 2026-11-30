
from pathlib import Path
from collections import Counter
import json

import numpy as np
import pandas as pd

INPUT_FILE = Path("data/processed/cicids2017_combined.csv")
REPORT_DIR = Path("data/reports")
REPORT_FILE = REPORT_DIR / "cicids2017_audit.json"

CHUNK_SIZE = 100_000


def audit_dataset():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    missing_counts = Counter()
    infinite_counts = Counter()
    invalid_numeric_counts = Counter()
    label_counts = Counter()

    total_rows = 0
    columns = None

    print("Starting CICIDS2017 dataset audit...")

    for chunk in pd.read_csv(
        INPUT_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        chunk.columns = chunk.columns.astype(str).str.strip()

        if columns is None:
            columns = list(chunk.columns)

            if "Label" not in columns:
                raise ValueError("Target column 'Label' not found.")

        elif list(chunk.columns) != columns:
            raise ValueError("Inconsistent columns detected.")

        total_rows += len(chunk)

        # Count missing values.
        missing_counts.update(
            chunk.isna().sum().to_dict()
        )

        # Analyze labels.
        labels = chunk["Label"].astype("string").str.strip()
        label_counts.update(
            labels.fillna("<MISSING>").value_counts().to_dict()
        )

        # Inspect numeric features.
        for col in columns:
            if col == "Label":
                continue

            original = chunk[col]
            numeric = pd.to_numeric(original, errors="coerce")

            invalid_count = (
                original.notna() & numeric.isna()
            ).sum()

            if invalid_count:
                invalid_numeric_counts[col] += int(invalid_count)

            infinite_count = np.isinf(
                numeric.to_numpy(dtype=float, na_value=np.nan)
            ).sum()

            if infinite_count:
                infinite_counts[col] += int(infinite_count)

        print(f"Audited {total_rows:,} records...")

    report = {
        "dataset": INPUT_FILE.name,
        "total_rows": total_rows,
        "total_columns": len(columns),
        "columns": columns,
        "missing_values": dict(missing_counts),
        "infinite_values": dict(infinite_counts),
        "invalid_numeric_values": dict(invalid_numeric_counts),
        "label_distribution": dict(label_counts),
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 55)
    print("DATASET AUDIT COMPLETED")
    print("=" * 55)
    print("Total records:", f"{total_rows:,}")
    print("Total columns:", len(columns))
    print("\nAttack label distribution:")

    for label, count in sorted(label_counts.items()):
        print(f"{label}: {count:,}")

    print("\nMissing values:", sum(missing_counts.values()))
    print("Infinite values:", sum(infinite_counts.values()))
    print(
        "Invalid numeric values:",
        sum(invalid_numeric_counts.values())
    )

    print("\nReport saved to:", REPORT_FILE)


if __name__ == "__main__":
    audit_dataset()
