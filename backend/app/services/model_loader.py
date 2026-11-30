
from pathlib import Path
import joblib

MODEL_DIR = Path("backend/models")

MODEL_FILES = {
    "binary": MODEL_DIR / "binary_model.joblib",
    "multiclass": MODEL_DIR / "multiclass_model.joblib",
}


class ModelLoader:

    def __init__(self):
        self.models = {}

    def load_models(self):
        for name, path in MODEL_FILES.items():

            if not path.exists():
                raise FileNotFoundError(
                    f"{name} model not found: {path}"
                )

            artifact = joblib.load(path)

            if not isinstance(artifact, dict):
                raise ValueError(
                    f"Invalid artifact format: {name}"
                )

            required = {
                "pipeline",
                "feature_names",
                "target",
                "model_type",
            }

            if not required.issubset(artifact):
                raise ValueError(
                    f"Incomplete artifact: {name}"
                )

            if artifact["model_type"] != name:
                raise ValueError(
                    f"Model type mismatch: {name}"
                )

            self.models[name] = artifact

            print(
                f"Loaded {name} model successfully. "
                f"Features: {len(artifact['feature_names'])}"
            )

        return self.models

    def get_model(self, name):
        if name not in self.models:
            raise RuntimeError(
                f"Model not loaded: {name}"
            )

        return self.models[name]


model_loader = ModelLoader()
