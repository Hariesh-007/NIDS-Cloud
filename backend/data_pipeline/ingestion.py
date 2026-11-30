
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

OUTPUT_FILE = PROCESSED_DIR / "cicids2017_combined.csv"
TEMP_FILE = PROCESSED_DIR / "cicids2017_combined.tmp.csv"

CHUNK_SIZE = 100_000


def standardize_columns(columns):
    """Remove whitespace and standardize column names."""
    return [str(col).replace("\ufeff", "").strip() for col in columns]


def ingest_dataset():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(RAW_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {RAW_DIR.resolve()}"
        )

    expected_columns = None
    total_rows = 0

    if TEMP_FILE.exists():
        TEMP_FILE.unlink()

    print(f"Found {len(csv_files)} CSV files.")

    try:
        for file in csv_files:
            print(f"\nProcessing: {file.name}")

            reader = pd.read_csv(
                file,
                chunksize=CHUNK_SIZE,
                encoding="utf-8-sig",
                low_memory=False
            )

            file_rows = 0

            for chunk in reader:
                chunk.columns = standardize_columns(chunk.columns)

                # Reject duplicate column names after standardization.
                if chunk.columns.duplicated().any():
                    duplicates = chunk.columns[
                        chunk.columns.duplicated()
                    ].tolist()

                    raise ValueError(
                        f"Duplicate columns in {file.name}: {duplicates}"
                    )

                # Identify the target label column.
                label_columns = [
                    col for col in chunk.columns
                    if col.lower() == "label"
                ]

                if len(label_columns) != 1:
                    raise ValueError(
                        f"Expected exactly one Label column in {file.name}"
                    )

                if label_columns[0] != "Label":
                    chunk.rename(
                        columns={label_columns[0]: "Label"},
                        inplace=True
                    )

                # Ensure every source file has the same schema.
                current_columns = list(chunk.columns)

                if expected_columns is None:
                    expected_columns = current_columns
                elif current_columns != expected_columns:
                    raise ValueError(
                        f"Column mismatch in {file.name}.\n"
                        f"Expected: {expected_columns}\n"
                        f"Received: {current_columns}"
                    )

                # Normalize label text without changing attack categories.
                chunk["Label"] = chunk["Label"].astype("string").str.strip()

                # Append each chunk to the consolidated CSV.
                chunk.to_csv(
                    TEMP_FILE,
                    mode="a",
                    header=not TEMP_FILE.exists() or TEMP_FILE.stat().st_size == 0,
                    index=False
                )

                rows = len(chunk)
                file_rows += rows
                total_rows += rows

            print(f"Rows processed: {file_rows:,}")

        # Publish the output only after every source file succeeds.
        TEMP_FILE.replace(OUTPUT_FILE)

        print("\n" + "=" * 60)
        print("DATASET INGESTION COMPLETED")
        print("=" * 60)
        print(f"Source files: {len(csv_files)}")
        print(f"Total rows: {total_rows:,}")
        print(f"Total columns: {len(expected_columns)}")
        print(f"Output: {OUTPUT_FILE}")
        print("\nCombined dataset saved successfully.")

    except Exception:
        if TEMP_FILE.exists():
            TEMP_FILE.unlink()
        raise


if __name__ == "__main__":
    ingest_dataset()
