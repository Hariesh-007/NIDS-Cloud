
import json
import math
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "data" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000
LABEL_COLUMN = "Label"


def normalize_columns(columns):
    """Remove leading/trailing spaces from column names."""
    return [str(col).strip() for col in columns]


def inspect_file(file_path):
    print(f"\nInspecting: {file_path.name}")

    report = {
        "file": file_path.name,
        "row_count": 0,
        "column_count": 0,
        "missing_values": Counter(),
        "infinite_values": Counter(),
        "invalid_numeric_values": Counter(),
        "duplicate_rows_within_chunks": 0,
        "label_distribution": Counter(),
        "warnings": [],
    }

    # Read headers separately
    header = pd.read_csv(
        file_path,
        nrows=0,
        encoding="utf-8-sig"
    )

    columns = normalize_columns(header.columns)

    report["column_count"] = len(columns)

    if columns.count(LABEL_COLUMN) != 1:
        report["warnings"].append(
            "Expected exactly one Label column."
        )
        return report

    duplicates = [
        col for col in set(columns)
        if columns.count(col) > 1
    ]

    if duplicates:
        report["warnings"].append(
            f"Duplicate column names: {duplicates}"
        )

    # Read data in manageable chunks
    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig",
        low_memory=False
    ):
        chunk.columns = normalize_columns(chunk.columns)

        report["row_count"] += len(chunk)

        # Count missing values
        missing = chunk.isna().sum()

        for col, count in missing.items():
            report["missing_values"][col] += int(count)

        # Count exact duplicate rows within this chunk
        report["duplicate_rows_within_chunks"] += int(
            chunk.duplicated().sum()
        )

        # Normalize labels
        labels = chunk[LABEL_COLUMN].astype("string").str.strip()

        report["label_distribution"].update(
            labels.fillna("MISSING_LABEL").value_counts().to_dict()
        )

        # Inspect numeric features
        for col in chunk.columns:
            if col == LABEL_COLUMN:
                continue

            original = chunk[col]
            numeric = pd.to_numeric(
                original,
                errors="coerce"
            )

            invalid = (
                original.notna() & numeric.isna()
            ).sum()

            if invalid:
                report["invalid_numeric_values"][col] += int(invalid)

            infinite = np.isinf(
                numeric.to_numpy(dtype=float, na_value=np.nan)
            ).sum()

            if infinite:
                report["infinite_values"][col] += int(infinite)

    # Convert counters into JSON-compatible dictionaries
    for key in [
        "missing_values",
        "infinite_values",
        "invalid_numeric_values",
        "label_distribution",
    ]:
        report[key] = dict(report[key])

    if report["duplicate_rows_within_chunks"]:
        report["warnings"].append(
            "Duplicate count covers duplicates within individual "
            "chunks only, not across chunks or files."
        )

    return report


def main():
    files = sorted(RAW_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {RAW_DIR}"
        )

    print("=" * 60)
    print("CICIDS2017 DATASET VALIDATION")
    print("=" * 60)

    reports = []

    reference_columns = None

    for file_path in files:
        # Compare normalized schemas
        header = pd.read_csv(
            file_path,
            nrows=0,
            encoding="utf-8-sig"
        )

        columns = normalize_columns(header.columns)

        if reference_columns is None:
            reference_columns = set(columns)
        elif set(columns) != reference_columns:
            print(f"WARNING: Schema mismatch in {file_path.name}")

        report = inspect_file(file_path)
        reports.append(report)

        print(f"Rows: {report['row_count']:,}")
        print(f"Columns: {report['column_count']}")
        print("Labels:", report["label_distribution"])

    # Aggregate label distribution
    total_labels = Counter()

    for report in reports:
        total_labels.update(report["label_distribution"])

    final_report = {
        "dataset": "CICIDS2017",
        "files_processed": len(reports),
        "total_rows": sum(r["row_count"] for r in reports),
        "reference_column_count": len(reference_columns or []),
        "global_label_distribution": dict(total_labels),
        "file_reports": reports,
    }

    output_file = REPORT_DIR / "cicids2017_validation.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=4)

    print("\n" + "=" * 60)
    print("VALIDATION COMPLETED")
    print("=" * 60)

    print("Total files:", len(files))
    print("Total rows:", f"{final_report['total_rows']:,}")
    print("Total classes:", len(total_labels))
    print("Report saved:", output_file)


if __name__ == "__main__":
    main()
