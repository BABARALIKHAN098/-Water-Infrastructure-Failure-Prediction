"""Factories and conditional search spaces for the pump classifier."""
from functools import partial
from importlib import import_module

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from waterpump.utils.ml_utils.model.estimator import PumpStack
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from waterpump.constant.training_pipeline import RANDOM_SEED as SEED


def external(module, name, **kwargs):
    return getattr(import_module(module), name)(**kwargs)


# Only instantiate optional backends when the training stage starts.
MODEL_SPECS = {
    "Dummy": partial(DummyClassifier, strategy="most_frequent", random_state=SEED),
    "Logistic": partial(LogisticRegression, C=1., max_iter=1000, random_state=SEED),
    "KNN": partial(KNeighborsClassifier, n_neighbors=11, weights="distance"),
    "DecisionTree": partial(DecisionTreeClassifier, min_samples_leaf=5, random_state=SEED),
    "NaiveBayes": GaussianNB,
    "RandomForest": partial(RandomForestClassifier, n_estimators=150, min_samples_leaf=2,
                            n_jobs=1, random_state=SEED),
    "WeightedForest": partial(RandomForestClassifier, n_estimators=150, min_samples_leaf=2,
                              class_weight="balanced", n_jobs=1, random_state=SEED),
    "ExtraTrees": partial(ExtraTreesClassifier, n_estimators=150, min_samples_leaf=2,
                          n_jobs=1, random_state=SEED),
    "AdaBoost": partial(AdaBoostClassifier, learning_rate=.5, random_state=SEED),
    "GradientBoosting": partial(GradientBoostingClassifier, random_state=SEED),
    "XGBoost": partial(external, "xgboost", "XGBClassifier", n_estimators=150, max_depth=6,
                       n_jobs=1, random_state=SEED),
    "LightGBM": partial(external, "lightgbm", "LGBMClassifier", n_estimators=150,
                        subsample_freq=1, verbosity=-1, n_jobs=1, random_state=SEED),
    "CatBoost": partial(external, "catboost", "CatBoostClassifier", iterations=150, depth=6,
                        verbose=False, thread_count=1, random_seed=SEED, allow_writing_files=False),
    "Voting": partial(VotingClassifier, voting="soft"),
    "Stacking": PumpStack,
}
STACK = ("DecisionTree", "ExtraTrees", "Logistic")
ENSEMBLES = ("Voting", "Stacking")


def suggest(trial, name, prefix=""):
    def integer(key, lo, hi):
        return trial.suggest_int(prefix + key, lo, hi)

    def real(key, lo, hi, log=False):
        return trial.suggest_float(prefix + key, lo, hi, log=log)

    def choice(key, options):
        return trial.suggest_categorical(prefix + key, options)

    if name == "Dummy":
        return dict(strategy=choice("strategy", ["most_frequent", "prior", "stratified"]))
    if name == "Logistic":
        return dict(C=real("C", .01, 100, True), class_weight=choice("class_weight", [None, "balanced"]))
    if name == "KNN":
        return dict(n_neighbors=integer("neighbors", 3, 25), p=integer("p", 1, 2),
                    weights=choice("weights", ["uniform", "distance"]))
    if name == "NaiveBayes":
        return dict(var_smoothing=real("smoothing", 1e-12, 1e-5, True))
    if name == "DecisionTree":
        return dict(max_depth=integer("depth", 4, 30), min_samples_leaf=integer("leaf", 1, 20))
    if name in ("RandomForest", "WeightedForest", "ExtraTrees"):
        return dict(n_estimators=integer("trees", 75, 400), max_depth=integer("depth", 8, 36),
                    min_samples_leaf=integer("leaf", 1, 12), max_features=real("features", .1, .8))
    if name == "Stacking":
        return dict(C=real("meta_C", .01, 100, True))
    if name == "Voting":
        return dict(weights=[real(f"weight_{i}", .1, 3.) for i in range(3)])
    rate = real("rate", .01, .3, True)
    trees = integer("trees", 75, 400)
    if name == "CatBoost":
        return dict(iterations=trees, learning_rate=rate, depth=integer("depth", 4, 9),
                    l2_leaf_reg=real("l2", .01, 10, True))
    params = dict(n_estimators=trees, learning_rate=rate)
    if name != "AdaBoost":
        params.update(max_depth=integer("depth", 3, 9), subsample=real("sample", .6, 1.))
    if name in ("XGBoost", "LightGBM"):
        params.update(reg_alpha=real("l1", .001, 10, True), reg_lambda=real("l2", .001, 10, True))
    if name == "LightGBM":
        params["num_leaves"] = integer("leaves", 15, 127)
    return params
