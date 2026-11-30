
from typing import Any

import numpy as np
import pandas as pd

from backend.app.services.model_loader import model_loader


class PredictionService:

    TARGET_COLUMNS = {"Label", "BinaryLabel"}

    def __init__(self):
        self.models = None

    def initialize(self):
        """Load trained models if they are not already loaded."""

        if self.models is None:
            self.models = model_loader.load_models()

        return True

    def _prepare_features(
        self,
        record: dict[str, Any],
        artifact: dict
    ) -> pd.DataFrame:
        """Validate and arrange incoming features."""

        if not isinstance(record, dict):
            raise TypeError("Input record must be a dictionary.")

        feature_names = artifact["feature_names"]

        if not feature_names:
            raise ValueError("Model has no registered features.")

        if len(feature_names) != len(set(feature_names)):
            raise ValueError("Model contains duplicate feature names.")

        incoming_names = set(record.keys())

        leaked_columns = incoming_names.intersection(
            self.TARGET_COLUMNS
        )

        if leaked_columns:
            raise ValueError(
                f"Target columns cannot be prediction inputs: "
                f"{sorted(leaked_columns)}"
            )

        missing_features = [
            feature for feature in feature_names
            if feature not in incoming_names
        ]

        unexpected_features = [
            feature for feature in record
            if feature not in feature_names
        ]

        if missing_features:
            raise ValueError(
                f"Missing required features: {missing_features}"
            )

        if unexpected_features:
            raise ValueError(
                f"Unexpected input features: {unexpected_features}"
            )

        # Preserve the exact feature order used during training.
        X = pd.DataFrame(
            [[record[name] for name in feature_names]],
            columns=feature_names
        )

        # Convert values to numeric.
        for column in feature_names:
            X[column] = pd.to_numeric(
                X[column],
                errors="coerce"
            )

        # Infinite values are treated as missing.
        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Reject values that cannot be interpreted as numeric.
        for column in feature_names:
            original = pd.Series(
                [record[column]]
            )

            converted = pd.to_numeric(
                original,
                errors="coerce"
            )

            if original.notna().iloc[0] and converted.isna().iloc[0]:
                raise ValueError(
                    f"Feature '{column}' must contain a numeric value."
                )

        return X

    def _predict(
        self,
        record: dict[str, Any],
        model_name: str
    ) -> dict:

        self.initialize()

        if model_name not in self.models:
            raise ValueError(
                f"Unknown model: {model_name}"
            )

        artifact = self.models[model_name]

        X = self._prepare_features(
            record,
            artifact
        )

        pipeline = artifact["pipeline"]

        predicted_class = pipeline.predict(X)[0]

        if model_name == "binary":
            predicted_class = (
                "ATTACK" if str(predicted_class) == "1"
                else "BENIGN"
            )

        probabilities = pipeline.predict_proba(X)[0]

        classifier = pipeline.named_steps["classifier"]

        classes = classifier.classes_

        probability_map = {
            str(label): round(float(probability), 6)
            for label, probability in zip(
                classes,
                probabilities
            )
        }

        confidence = max(probability_map.values())

        return {
            "model": model_name,
            "target": artifact["target"],
            "prediction": str(predicted_class),
            "confidence": round(confidence, 6),
            "probabilities": probability_map,
            "status": "success"
        }

    def predict_binary(
        self,
        record: dict[str, Any]
    ) -> dict:
        """Predict BENIGN or ATTACK."""

        return self._predict(
            record,
            "binary"
        )

    def predict_multiclass(
        self,
        record: dict[str, Any]
    ) -> dict:
        """Predict the specific traffic category."""

        return self._predict(
            record,
            "multiclass"
        )

    def predict_both(
        self,
        record: dict[str, Any]
    ) -> dict:
        """Run both classifiers on the same traffic record."""

        binary = self.predict_binary(record)

        multiclass = self.predict_multiclass(record)

        return {
            "binary_detection": binary,
            "multiclass_detection": multiclass,
            "status": "success"
        }
    # Append these methods to PredictionService in backend/app/services/prediction_service.py

    def prepare_dataframe(
        self,
        df: pd.DataFrame,
        artifact: dict,
        allow_extra_columns: bool = False,
    ) -> pd.DataFrame:
        """Validate and align a multi-row DataFrame for vectorized inference."""
        if df.empty:
            raise ValueError("Input DataFrame has no rows.")

        feature_names = artifact["feature_names"]
        incoming_names = set(df.columns)

        missing_features = [f for f in feature_names if f not in incoming_names]
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")

        if not allow_extra_columns:
            leaked = incoming_names.intersection(self.TARGET_COLUMNS)
            if leaked:
                raise ValueError(
                    f"Target columns cannot be prediction inputs: {sorted(leaked)}"
                )
            unexpected = [c for c in df.columns if c not in feature_names]
            if unexpected:
                raise ValueError(f"Unexpected input features: {unexpected}")

        X = df[feature_names].copy()

        for col in feature_names:
            raw_series = X[col]
            converted = pd.to_numeric(raw_series, errors="coerce")
            bad_mask = raw_series.notna() & converted.isna()
            if bad_mask.any():
                first_bad_row = int(bad_mask.idxmax())
                raise ValueError(
                    f"Feature '{col}' contains non-numeric value at row {first_bad_row}."
                )
            X[col] = converted

        X = X.replace([np.inf, -np.inf], np.nan)
        return X

    def predict_batch(
        self,
        df: pd.DataFrame,
        allow_extra_columns: bool = True,
    ) -> list[dict]:
        """Run vectorized binary and multiclass inference on a DataFrame."""
        self.initialize()

        binary_art = self.models["binary"]
        multi_art = self.models["multiclass"]

        X_bin = self.prepare_dataframe(df, binary_art, allow_extra_columns=allow_extra_columns)
        X_mul = self.prepare_dataframe(df, multi_art, allow_extra_columns=allow_extra_columns)

        bin_pipe = binary_art["pipeline"]
        mul_pipe = multi_art["pipeline"]

        bin_preds = bin_pipe.predict(X_bin)
        bin_probs = bin_pipe.predict_proba(X_bin)
        bin_classes = [str(c) for c in bin_pipe.named_steps["classifier"].classes_]

        mul_preds = mul_pipe.predict(X_mul)
        mul_probs = mul_pipe.predict_proba(X_mul)
        mul_classes = [str(c) for c in mul_pipe.named_steps["classifier"].classes_]

        results: list[dict] = []
        for idx in range(len(df)):
            b_label = "ATTACK" if str(bin_preds[idx]) == "1" else "BENIGN"
            b_prob_map = {
                ("ATTACK" if cls == "1" else "BENIGN" if cls == "0" else cls): round(float(p), 6)
                for cls, p in zip(bin_classes, bin_probs[idx])
            }
            m_label = str(mul_preds[idx])
            m_prob_map = {
                cls: round(float(p), 6)
                for cls, p in zip(mul_classes, mul_probs[idx])
            }

            results.append({
                "binary_detection": {
                    "model": "binary",
                    "target": binary_art["target"],
                    "prediction": b_label,
                    "confidence": round(max(b_prob_map.values()), 6),
                    "probabilities": b_prob_map,
                },
                "multiclass_detection": {
                    "model": "multiclass",
                    "target": multi_art["target"],
                    "prediction": m_label,
                    "confidence": round(max(m_prob_map.values()), 6),
                    "probabilities": m_prob_map,
                },
                "status": "success",
            })

        return results


prediction_service = PredictionService()
