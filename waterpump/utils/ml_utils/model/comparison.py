"""Shared fold preparation, nested ensemble selection and scoring."""
from dataclasses import dataclass, field

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from waterpump.constant.training_pipeline import RANDOM_SEED
from waterpump.utils.main_utils.utils import logged_step
from waterpump.utils.ml_utils.model.candidates import MODEL_SPECS, STACK, ENSEMBLES


@dataclass
class Partition:
    train: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    truth: np.ndarray
    indices: np.ndarray
    leaders: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def macro(y, pred):
    return float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0))


def rank(row):
    return (-row["macro_f1"], -row["repair_recall"], row["prediction_s"], row["model"])


@logged_step
def make_folds(raw, y, preprocessor, count):
    splits = StratifiedKFold(count, shuffle=True, random_state=RANDOM_SEED)
    folds = []
    for a, b in splits.split(raw, y):
        prep = clone(preprocessor)
        folds.append(Partition(prep.fit_transform(raw.iloc[a]), y[a], prep.transform(raw.iloc[b]),
                               y[b], b))
    return folds


@logged_step
def fit_candidate(name, part, params):
    options = params.get("model", {})
    if name == "Voting":
        members = [(n, MODEL_SPECS[n](**params.get(n, {}))) for n in part.leaders]
        estimator = MODEL_SPECS[name](estimators=members, **options)
    elif name == "Stacking":
        inputs = np.hstack([part.meta[n] for n in STACK])
        meta = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED, **options)
        meta.fit(inputs, part.y)
        members = [MODEL_SPECS[n]().fit(part.train, part.y) for n in STACK]
        return MODEL_SPECS[name](members, meta)
    else:
        estimator = MODEL_SPECS[name](**options)
    return estimator.fit(part.train, part.y)


@logged_step
def cross_validate(name, folds, params, meta=None):
    scores = []
    for part in folds:
        model = fit_candidate(name, part, params)
        probabilities = model.predict_proba(part.valid)
        if meta is not None:
            meta[part.indices] = probabilities
        pred = (probabilities * params.get("decision", [1., 1., 1.])).argmax(1)
        scores.append(macro(part.truth, pred))
    return scores


@logged_step
def prepare_ensembles(part, folds, names):
    """Select voting members and construct stack inputs without using part.valid."""
    scores = {}
    for name in names:
        if name in ENSEMBLES:
            continue
        if name in STACK:
            part.meta[name] = np.empty((len(part.y), 3))
        scores[name] = cross_validate(name, folds, {}, part.meta.get(name))
    part.leaders = sorted(scores, key=lambda n: (-np.mean(scores[n]), n))[:3]
    return scores
