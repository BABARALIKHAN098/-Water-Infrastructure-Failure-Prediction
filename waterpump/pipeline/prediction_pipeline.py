import json
import joblib
import numpy as np
import pandas as pd

from waterpump.constant.serving import CLASSES
from waterpump.model_versions import validate_versions
from waterpump.utils.main_utils.utils import logged_step


class PredictionPipeline:
    @logged_step
    def __init__(self, directory):
        self.metadata = json.loads((directory / "metadata.json").read_text())
        validate_versions(self.metadata)
        for name in ("model", "preprocessor", "label_encoder"):
            path = directory / (name + ".pkl")
            try:
                value = joblib.load(path)
                setattr(self, name, value)
            except Exception as exc:
                raise ValueError(f"Cannot load {path}") from exc
        if any(tuple(classes) != CLASSES for classes in
               (self.label_encoder.classes_, self.model.classes_, self.metadata["classes"])):
            raise ValueError("Class mismatch in model.pkl, label_encoder.pkl or metadata.json")
        if not hasattr(self.preprocessor, "transform"):
            raise ValueError("Invalid preprocessor.pkl")
        self.features = self.metadata["features"]

    @logged_step
    def predict(self, records):
        frame = pd.DataFrame(records, columns=self.features)
        labels, probs = self.model.predict_with_probabilities(frame)
        if (probs.shape != (len(records), len(CLASSES)) or not np.allclose(probs.sum(axis=1), 1)
                or (probs < 0).any() or not set(labels) <= set(CLASSES)):
            raise ValueError("Invalid model.pkl output")
        return [(str(label), dict(zip(CLASSES, row.tolist()))) for label, row in zip(labels, probs, strict=True)]

    @logged_step
    def explain(self, record):
        """Permutation SHAP with an all-missing baseline and antithetic paths."""
        fields = [key for key in self.features if record.get(key) is not None]
        rng = np.random.default_rng(42)
        paths = []
        for _ in range(8):
            order = rng.permutation(fields).tolist()
            paths.extend([order, order[::-1]])
        rows = {frozenset(): {}}
        for path in paths:
            for i in range(1, len(path)+1):
                subset = frozenset(path[:i])
                rows[subset] = {key: record[key] for key in subset}
        results = dict(zip(rows, self.predict(list(rows.values()))))
        label = results[frozenset(fields)][0]
        values = dict.fromkeys(fields, 0.0)
        for path in paths:
            previous = frozenset()
            for key in path:
                current = previous | {key}
                values[key] += (results[current][1][label] - results[previous][1][label]) / len(paths)
                previous = current
        return label, dict(sorted(values.items(), key=lambda pair: -abs(pair[1]))[:10])
