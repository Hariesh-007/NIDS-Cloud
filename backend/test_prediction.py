
import pandas as pd

from backend.app.services.prediction_service import (
    prediction_service
)

TEST_FILE = "data/processed/splits/multiclass_test.csv"


def main():

    print("=" * 60)
    print("NIDS MODEL INFERENCE TEST")
    print("=" * 60)

    # Load models.
    prediction_service.initialize()

    # Load one actual held-out traffic record.
    df = pd.read_csv(
        TEST_FILE,
        nrows=1,
        low_memory=False
    )

    # Get the feature schema from the loaded model.
    artifact = prediction_service.models["binary"]

    feature_names = artifact["feature_names"]

    missing = set(feature_names) - set(df.columns)

    if missing:
        raise ValueError(
            f"Test dataset is missing features: {missing}"
        )

    # Exclude target labels.
    record = df[feature_names].iloc[0].to_dict()

    print("\nRunning binary and multiclass inference...")

    result = prediction_service.predict_both(record)

    print("\nPREDICTION RESULT")
    print("=" * 60)

    print("\nBinary classification:")
    print(result["binary_detection"])

    print("\nMulticlass classification:")
    print(result["multiclass_detection"])

    print("\nInference test completed successfully.")


if __name__ == "__main__":
    main()
