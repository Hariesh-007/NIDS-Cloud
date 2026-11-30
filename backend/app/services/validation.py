from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

def validate_dataframe(df: pd.DataFrame, label_column: str | None = "Label") -> dict:
    if df.empty:
        raise ValueError("The uploaded dataset has no rows.")
    if len(df.columns) == 0:
        raise ValueError("The uploaded dataset has no columns.")

    numeric = df.select_dtypes(include=[np.number])
    non_finite = {}
    for col in numeric.columns:
        count = int((~np.isfinite(numeric[col].to_numpy(dtype=float))).sum())
        if count:
            non_finite[str(col)] = count

    constant_columns = [
        str(c) for c in df.columns
        if df[c].nunique(dropna=False) <= 1
    ]
    duplicate_rows = int(df.duplicated().sum())
    missing = {str(k): int(v) for k, v in df.isna().sum().items() if int(v) > 0}

    label_distribution = None
    if label_column and label_column in df.columns:
        counts = df[label_column].astype("string").fillna("<MISSING>").value_counts(dropna=False)
        label_distribution = {str(k): int(v) for k, v in counts.items()}

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "duplicate_row_count": duplicate_rows,
        "missing_values_by_column": missing,
        "constant_columns": constant_columns,
        "numeric_columns": [str(c) for c in numeric.columns],
        "categorical_columns": [str(c) for c in df.columns if c not in numeric.columns],
        "non_finite_numeric_values": non_finite,
        "label_column": label_column if label_column in df.columns else None,
        "label_distribution": label_distribution,
        "warnings": _warnings(df, duplicate_rows, missing, non_finite, label_distribution),
    }

def _warnings(df, duplicates, missing, non_finite, distribution):
    warnings = []
    if missing:
        warnings.append("Missing values found; define an explicit imputation policy.")
    if duplicates:
        warnings.append("Duplicate rows found; investigate before removing.")
    if non_finite:
        warnings.append("Infinite or non-finite numeric values found.")
    if distribution:
        counts = list(distribution.values())
        if counts and min(counts) < max(counts) * 0.2:
            warnings.append("Potential class imbalance: smallest class is below 20% of largest class.")
    return warnings

def validate_csv(path: str | Path, label_column: str | None = "Label") -> dict:
    # low_memory=False avoids mixed-type inference inconsistencies across CSV chunks.
    df = pd.read_csv(path, low_memory=False)
    return validate_dataframe(df, label_column=label_column)

def save_report(report: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
