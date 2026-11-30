
from pathlib import Path
from collections import Counter
import json

import numpy as np
import pandas as pd

INPUT_FILE = Path("data/processed/cicids2017_combined.csv")

OUTPUT_DIR = Path("data/processed")
REPORT_DIR = Path("data/reports")

OUTPUT_FILE = OUTPUT_DIR / "cicids2017_cleaned.csv"
TEMP_FILE = OUTPUT_DIR / "cicids2017_cleaned.tmp.csv"
REPORT_FILE = REPORT_DIR / "cleaning_report.json"

CHUNK_SIZE = 100_000


def normalize_label(value):
    """Normalize known malformed CICIDS2017 label characters."""

    if pd.isna(value):
        return pd.NA

    label = str(value).strip()

    # CICIDS2017 web attack labels can contain
    # the Unicode replacement character.
    label = label.replace("\ufffd", "-")

    return label


def clean_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if TEMP_FILE.exists():
        TEMP_FILE.unlink()

    report = {
        "input_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),
        "rows_read": 0,
        "rows_written": 0,
        "rows_dropped_missing_label": 0,
        "invalid_numeric_values": {},
        "infinite_values": {},
        "missing_feature_values": {},
        "attack_distribution": {},
    }

    label_counts = Counter()

    print("Starting CICIDS2017 cleaning...")

    try:
        for chunk in pd.read_csv(
            INPUT_FILE,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):

            chunk.columns = (
                chunk.columns.astype(str).str.strip()
            )

            if "Label" not in chunk.columns:
                raise ValueError("Label column not found.")

            report["rows_read"] += len(chunk)

            # Normalize labels.
            chunk["Label"] = (
                chunk["Label"]
                .apply(normalize_label)
                .astype("string")
            )

            # Drop records without a usable target.
            missing_labels = int(chunk["Label"].isna().sum())

            report["rows_dropped_missing_label"] += missing_labels

            chunk = chunk.dropna(subset=["Label"]).copy()

            # Generate binary classification target:
            # 0 = BENIGN, 1 = ATTACK
            chunk["BinaryLabel"] = (
                chunk["Label"].ne("BENIGN").astype("int8")
            )

            feature_columns = [
                col for col in chunk.columns
                if col not in ("Label", "BinaryLabel")
            ]

            # Convert network traffic features.
            for col in feature_columns:

                original = chunk[col]

                numeric = pd.to_numeric(
                    original.astype("string").str.strip(),
                    errors="coerce"
                )

                invalid_count = int(
                    (original.notna() & numeric.isna()).sum()
                )

                if invalid_count:
                    report["invalid_numeric_values"][col] = (
                        report["invalid_numeric_values"].get(col, 0)
                        + invalid_count
                    )

                array = numeric.to_numpy(
                    dtype=np.float64,
                    na_value=np.nan
                )

                infinite_count = int(np.isinf(array).sum())

                if infinite_count:
                    report["infinite_values"][col] = (
                        report["infinite_values"].get(col, 0)
                        + infinite_count
                    )

                numeric = numeric.replace(
                    [np.inf, -np.inf],
                    np.nan
                )

                missing_count = int(numeric.isna().sum())

                if missing_count:
                    report["missing_feature_values"][col] = (
                        report["missing_feature_values"].get(col, 0)
                        + missing_count
                    )

                chunk[col] = numeric

            label_counts.update(
                chunk["Label"].value_counts().to_dict()
            )

            rows_written = len(chunk)

            chunk.to_csv(
                TEMP_FILE,
                mode="a",
                header=(
                    not TEMP_FILE.exists()
                    or TEMP_FILE.stat().st_size == 0
                ),
                index=False
            )

            report["rows_written"] += rows_written

            print(
                f"Cleaned {report['rows_read']:,} records..."
            )

        if report["rows_written"] == 0:
            raise ValueError("No valid records were produced.")

        report["attack_distribution"] = dict(label_counts)

        TEMP_FILE.replace(OUTPUT_FILE)

        with open(REPORT_FILE, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)

        print("\n" + "=" * 60)
        print("DATA CLEANING COMPLETED")
        print("=" * 60)

        print("Rows read:", f"{report['rows_read']:,}")
        print("Rows written:", f"{report['rows_written']:,}")
        print(
            "Rows dropped:",
            f"{report['rows_dropped_missing_label']:,}"
        )

        print("\nAttack categories:")
        for label, count in sorted(label_counts.items()):
            print(f"{label}: {count:,}")

        print("\nCleaned dataset:", OUTPUT_FILE)
        print("Cleaning report:", REPORT_FILE)

    except Exception:
        if TEMP_FILE.exists():
            TEMP_FILE.unlink()
        raise


if __name__ == "__main__":
    clean_dataset()
