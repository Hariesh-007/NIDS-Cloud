
import warnings
import sklearn
import joblib

from pathlib import Path

warnings.simplefilter("always")

models = [
    Path("backend/models/binary_model.joblib"),
    Path("backend/models/multiclass_model.joblib"),
]

print("Current Scikit-learn:", sklearn.__version__)

for path in models:
    print("\n" + "=" * 50)
    print("Checking:", path)

    if not path.exists():
        print("MODEL FILE NOT FOUND")
        continue

    try:
        artifact = joblib.load(path)

        pipeline = artifact["pipeline"]
        imputer = pipeline.named_steps["imputer"]

        print("Model type:", artifact["model_type"])
        print("Features:", len(artifact["feature_names"]))
        print("Imputer:", type(imputer).__name__)
        print("Imputer attributes:", list(imputer.__dict__.keys()))

        print("Model loaded successfully.")

    except Exception as exc:
        print("MODEL LOADING FAILED:", repr(exc))
