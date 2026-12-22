import numpy as np
import pandas as pd

from waterpump.utils.main_utils.utils import logged_step


class PumpStack:
    """Meta-classifier trained on fold-local out-of-fold probabilities."""

    def __init__(self, members, meta):
        self.members = members
        self.meta = meta
        self.classes_ = meta.classes_

    def predict_proba(self, X):
        return self.meta.predict_proba(np.hstack([m.predict_proba(X) for m in self.members]))


class WaterPumpModel:
    """Raw pump records in, decoded service statuses out."""

    @logged_step
    def __init__(self, preprocessor, model, label_encoder, weights=(1., 1., 1.)):
        self.preprocessor = preprocessor
        self.model = model
        self.label_encoder = label_encoder
        self.weights = np.asarray(weights, dtype=float)
        self.classes_ = label_encoder.classes_
        if not np.array_equal(model.classes_, np.arange(len(self.classes_))):
            raise ValueError("Model and encoder class orders differ")

    @logged_step
    def predict_proba(self, rows):
        frame = pd.DataFrame([rows] if isinstance(rows, dict) else rows)
        return self.model.predict_proba(self.preprocessor.transform(frame))

    @logged_step
    def predict(self, rows):
        return self.predict_with_probabilities(rows)[0]

    def predict_with_probabilities(self, rows):
        probabilities = self.predict_proba(rows)
        codes = (probabilities * self.weights).argmax(axis=1)
        return self.label_encoder.inverse_transform(codes), probabilities
