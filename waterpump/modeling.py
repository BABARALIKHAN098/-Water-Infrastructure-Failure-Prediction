"""Importable helpers for the fitted notebook pipeline."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone


def as_strings(frame):
    return frame.astype('string').fillna('unknown').astype(object)


class AdjustedClassifier(ClassifierMixin, BaseEstimator):
    """Apply validation-selected class decision weights after fitting."""
    def __init__(self, estimator, weights):
        self.estimator = estimator
        self.weights = weights

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X) * self.weights, axis=1)]


def sample_counts(y):
    """Proportional training subset for the KNN benchmark."""
    return {i: int(n * 6500 / len(y)) for i, n in enumerate(np.bincount(y))}
