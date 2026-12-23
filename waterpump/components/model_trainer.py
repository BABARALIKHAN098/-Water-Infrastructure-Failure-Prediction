"""Compare candidates, tune one winner and release only a verified pump model."""
import json
from datetime import datetime, timezone
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import os
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import classification_report, confusion_matrix

from waterpump.components.model_explainer import evaluation_plots, explain_model
from waterpump.constant import training_pipeline as cfg
from waterpump.entity.artifact_entity import ModelTrainerArtifact
from waterpump.logging import get_logger
from waterpump.utils.main_utils.utils import (
    load_numpy_array_data, load_object, logged_step, read_yaml_file, save_object,
)
from waterpump.utils.ml_utils.metric.classification_metric import classification_metrics
from waterpump.utils.ml_utils.model.candidates import MODEL_SPECS, ENSEMBLES, STACK, suggest
from waterpump.utils.ml_utils.model.comparison import (
    Partition, cross_validate, fit_candidate, make_folds, prepare_ensembles, rank,
)
from waterpump.utils.ml_utils.model.estimator import WaterPumpModel
from waterpump.utils.ml_utils.model.tracking import configure_tracking, publish_bundle, register_bundle


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str), encoding="utf-8")


@dataclass
class Evaluation:
    row: dict
    params: dict
    train: object
    valid: object
    predictions: np.ndarray
    probabilities: np.ndarray


@logged_step
def check_gates(score, gap, config):
    if score < config.expected_score:
        raise ValueError(f"Validation macro F1 {score:.6f} below {config.expected_score}")
    if gap > config.overfitting_limit:
        raise ValueError(f"Overfitting gap {gap:.6f} above {config.overfitting_limit}")


class ModelTrainer:
    @logged_step
    def __init__(self, transformation, validation, config):
        self.artifact = transformation
        self.validation = validation
        self.config = config
        self.log = get_logger()
        self.reports = config.reports
        self.plots = self.reports / "plots"
        self.reports.mkdir(parents=True, exist_ok=True)
        self.tags = {"pipeline_timestamp": config.run_dir.name, "seed": str(config.seed),
                     "input": "raw", "git_revision": os.getenv("GITHUB_SHA", "local"),
                     "sklearn_version": version("scikit-learn")}

    @logged_step
    def load_training_data(self):
        a, v = self.artifact, self.validation
        if not v.validation_status:
            raise ValueError("Failed validation")
        paths = [v.valid_train_file_path, v.valid_test_file_path, a.transformed_train_file_path,
                 a.transformed_test_file_path, a.transformed_object_file_path]
        if any(self.config.run_dir.resolve() not in path.resolve().parents for path in paths):
            raise ValueError("Mixed pipeline timestamps")
        self.prep = load_object(a.transformed_object_file_path)
        self.labels = self.prep.label_encoder_
        if self.labels.classes_.tolist() != list(cfg.CLASS_MAPPING):
            raise ValueError("Invalid target mapping")
        names = json.loads((a.transformed_object_file_path.parent / cfg.FEATURE_NAMES_FILE).read_text())
        if (names != self.prep["columns"].get_feature_names_out().tolist()
                or len(set(names)) != len(names)):
            raise ValueError("Feature names disagree with the transformer")
        required = set(read_yaml_file(cfg.RAW_SCHEMA_FILE)["columns"])
        manifest = {}
        ids = []
        parts = []
        for split, csv, array in zip(("train", "test"), paths[:2], paths[2:4]):
            raw = pd.read_csv(csv, low_memory=False)
            y = self.labels.transform(raw.pop(cfg.TARGET_COLUMN))
            data = load_numpy_array_data(array)
            if (not len(y) or set(raw) != required or data.shape != (len(y), len(names)+1)
                    or not np.isfinite(data).all() or not np.array_equal(data[:, -1], y)):
                raise ValueError(f"Invalid {split} input. Require aligned raw rows without SMOTE")
            ingested = self.config.run_dir / cfg.DATA_INGESTION_DIR / cfg.INGESTED_DIR / csv.name
            keys = pd.read_csv(ingested, usecols=[cfg.ID_COLUMN])[cfg.ID_COLUMN]
            if len(keys) != len(y) or not keys.is_unique or keys.isna().any():
                raise ValueError(f"Invalid {split} IDs")
            ids.append(set(keys))
            manifest[split] = {"rows": len(raw), "id_digest": sha256(keys.to_numpy().tobytes()).hexdigest(),
                               "sha256": sha256(csv.read_bytes()).hexdigest()}
            parts.append((raw, data[:, :-1], y))
        if ids[0] & ids[1]:
            raise ValueError("Pump IDs overlap across splits")
        (self.train, x, y), (self.valid, z, t) = parts
        if np.bincount(y, minlength=3).min() < self.config.folds or len(set(t)) != 3:
            raise ValueError("Insufficient examples per class")
        np.testing.assert_allclose(self.prep.transform(self.valid), z)
        self.full = Partition(x, y, z, t, np.arange(len(t)))
        self.tags["data_sha256"] = manifest["train"]["sha256"]
        write_json(self.reports / "split_manifest.json", manifest)

    @logged_step
    def preflight(self):
        # Fail before any remote run if an installed binary cannot be loaded.
        for name, factory in MODEL_SPECS.items():
            if name in ENSEMBLES:
                continue
            try:
                model = factory()
                if name in ("CatBoost", "XGBoost", "LightGBM"):
                    key = "iterations" if name == "CatBoost" else "n_estimators"
                    model.set_params(**{key: 2})
                    model.fit(np.random.default_rng(42).normal(size=(90, 4)), np.arange(90) % 3)
            except Exception as exc:
                raise RuntimeError(f"Required candidate {name} failed preflight") from exc

    @logged_step
    def prepare_comparison(self):
        self.folds = make_folds(self.train, self.full.y, self.prep, self.config.folds)
        write_json(self.config.model_trainer_dir / "folds.json",
                   [fold.indices.tolist() for fold in self.folds])
        self.scores = prepare_ensembles(self.full, self.folds, MODEL_SPECS)
        self.ml.log_metrics({f"cv_macro_f1_{name}": float(np.mean(scores))
                             for name, scores in self.scores.items()})
        self.log.info("Voting members by CV: %s", self.full.leaders)
        # Every outer fold selects members and creates meta-features on its own rows.
        for fold in self.folds:
            mask = np.ones(len(self.train), dtype=bool)
            mask[fold.indices] = False
            inner = make_folds(self.train.iloc[mask], fold.y, self.prep, 3)
            prepare_ensembles(fold, inner, MODEL_SPECS)
        for name in ENSEMBLES:
            self.scores[name] = cross_validate(name, self.folds, {})
            self.ml.log_metric(f"cv_macro_f1_{name}", float(np.mean(self.scores[name])))

    @logged_step
    def evaluate(self, name, params, scores):
        start = perf_counter()
        model = fit_candidate(name, self.full, params)
        seconds = perf_counter() - start
        weights = params.get("decision", [1., 1., 1.])
        start = perf_counter()
        probabilities = model.predict_proba(self.full.valid)
        pred = (probabilities * weights).argmax(1)
        latency = perf_counter() - start
        train_pred = (model.predict_proba(self.full.train) * weights).argmax(1)
        train = classification_metrics(self.full.y, train_pred)
        valid = classification_metrics(self.full.truth, pred)
        row = {"model": name, "cv_macro_f1": float(np.mean(scores)),
               "cv_std": float(np.std(scores)), "train_macro_f1": train.macro_f1,
               "gap": train.macro_f1 - valid.macro_f1, "training_s": seconds,
               "prediction_s": latency}
        for key, value in asdict(valid).items():
            if isinstance(value, dict):
                row.update({f"{key}_{i}": value[label] for i, label in enumerate(cfg.CLASS_MAPPING)})
            else:
                row[key] = value
        self.log.info("%s metrics: %s", name, row)
        return Evaluation(row, params, train, valid, pred, probabilities), model

    @logged_step
    def compare(self):
        self.results = {}
        self.settings = {}
        for name in MODEL_SPECS:
            with self.ml.start_run(run_name=name, tags={**self.tags, "stage": "candidate"}) as run:
                result, model = self.evaluate(name, {}, self.scores[name])
                self.ml.log_metrics({k: v for k, v in result.row.items() if k != "model"})
                self.ml.log_metrics({f"fold_{i}": score for i, score in enumerate(self.scores[name])})
                self.settings[name] = self.parameters(name, model)
                self.ml.log_params(self.settings[name])
                path = self.config.model_trainer_dir / "candidate.pkl"
                save_object(path, WaterPumpModel(self.prep, model, self.labels))
                self.ml.log_artifact(str(path))
                result.row["run_id"] = run.info.run_id
                self.results[name] = result
        self.table = pd.DataFrame(sorted([r.row for r in self.results.values()], key=rank))
        self.table.to_csv(self.reports / "model_comparison.csv", index=False)
        self.winner = self.table.iloc[0]["model"]
        self.log.info("Winner: %s", self.winner)

    @logged_step
    def parameters(self, name, model):
        if name == "Stacking":
            return {"members": str(STACK), "meta_C": model.meta.C}
        resolved = {k: str(v)[:500] for k, v in model.get_params().items()
                    if not hasattr(v, "fit")}
        if name == "Voting":
            resolved["members"] = str(self.full.leaders)
        return resolved

    @logged_step
    def tune(self):
        import optuna

        name = self.winner
        baseline = self.results[name]
        configs, trials = {}, {}

        def objective(trial):
            with self.ml.start_run(run_name=f"trial-{trial.number:02d}", nested=True, tags=self.tags):
                params = {}
                if trial.number:
                    params["model"] = suggest(trial, name)
                    if name == "Voting":
                        members = {n for fold in [self.full, *self.folds] for n in fold.leaders}
                        for member in sorted(members):
                            params[member] = suggest(trial, member, member + "_")
                    params["decision"] = [1., trial.suggest_float("repair", .3, 4., log=True),
                                          trial.suggest_float("failure", .5, 1.8, log=True)]
                configs[trial.number] = params
                self.ml.log_params({"candidate": name, "baseline": trial.number == 0,
                                    "baseline_run_id": baseline.row["run_id"], **trial.params})
                scores = cross_validate(name, self.folds, params)
                if not trial.number:
                    np.testing.assert_allclose(scores, self.scores[name], atol=1e-7)
                trials[trial.number] = scores
                value = float(np.mean(scores))
                self.ml.log_metrics({"cv_macro_f1": value, **{f"fold_{i}": v for i, v in enumerate(scores)}})
                return value

        with self.ml.start_run(run_name=f"Tune {name}", tags={**self.tags, "stage": "tuning"}):
            self.ml.log_artifact(str(self.reports / "model_comparison.csv"))
            study = optuna.create_study(direction="maximize",
                                        sampler=optuna.samplers.TPESampler(seed=self.config.seed))
            study.optimize(objective, n_trials=self.config.n_trials)
            idx = study.best_trial.number
            study.trials_dataframe().to_csv(self.reports / "optuna_trials.csv", index=False)
            self.ml.log_artifact(str(self.reports / "optuna_trials.csv"))
            self.ml.log_params({"best_trial": idx, **study.best_params})
            self.ml.log_metrics({"best_cv_macro_f1": study.best_value,
                                 "gain": study.best_value - baseline.row["cv_macro_f1"]})
            self.log.info("Best trial %s, settings %s", idx, configs[idx])
            tuned = self.evaluate(name, configs[idx], trials[idx])[0] if idx else baseline
            self.choice = tuned if rank(tuned.row) < rank(baseline.row) else baseline
            self.best_trial = {"number": idx, "params": configs[idx], "score": study.best_value,
                               "tuned_selected": self.choice is not baseline}
            comparison = pd.DataFrame([dict(variant="baseline", **baseline.row),
                                       dict(variant="tuned", **tuned.row)])
            comparison.to_csv(self.reports / "tuned_vs_untuned.csv", index=False)
            self.ml.log_artifact(str(self.reports / "tuned_vs_untuned.csv"))

    @logged_step
    def refit(self):
        raw = pd.concat([self.train, self.valid], ignore_index=True)
        y = np.concatenate([self.full.y, self.full.truth])
        prep = clone(self.prep)
        x = prep.fit_transform(raw)
        prep.label_encoder_ = self.labels
        refit = Partition(x, y, None, None, None, leaders=self.full.leaders)
        if self.winner == "Stacking":
            folds = make_folds(raw, y, self.prep, self.config.folds)
            prepare_ensembles(refit, folds, STACK)
        estimator = fit_candidate(self.winner, refit, self.choice.params)
        bundle = WaterPumpModel(prep, estimator, self.labels,
                                self.choice.params.get("decision", [1., 1., 1.]))
        folder = self.config.trained_model_dir
        save_object(self.config.trained_model_file_path, bundle)
        save_object(folder / "preprocessor.pkl", prep)
        save_object(folder / "label_encoder.pkl", self.labels)
        write_json(self.reports / cfg.FEATURE_NAMES_FILE,
                   prep["columns"].get_feature_names_out().tolist())
        loaded = load_object(self.config.trained_model_file_path)
        sample = self.valid.head(3)
        np.testing.assert_array_equal(loaded.predict(sample), bundle.predict(sample))
        np.testing.assert_array_equal(loaded.predict(sample.iloc[0].to_dict()), bundle.predict(sample.head(1)))
        return loaded

    @logged_step
    def finalize(self):
        c = self.config
        result = self.choice
        row = result.row
        truth = self.full.truth
        with self.ml.start_run(run_name=f"Final {self.winner}", tags={**self.tags, "stage": "final"}) as run:
            metrics = self.reports / "metrics.json"
            report = {
                "winner": self.winner, "selected_settings": result.params,
                "baseline_parameters": self.settings[self.winner],
                "tuning": self.best_trial, "members": self.full.leaders,
                "classes": cfg.CLASS_MAPPING, "selection": row,
                "train": asdict(result.train), "validation": asdict(result.valid),
                "comparison": self.table.to_dict("records"),
                "classification_report": classification_report(
                    truth, result.predictions, target_names=list(cfg.CLASS_MAPPING),
                    output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(truth, result.predictions).tolist(),
                "run_id": run.info.run_id, "score_floor": c.expected_score,
                "gap_limit": c.overfitting_limit, "folds": c.folds, "seed": c.seed,
                "passed": row["macro_f1"] >= c.expected_score and row["gap"] <= c.overfitting_limit,
            }
            write_json(metrics, report)
            self.log.info("Final decision %s: %s, gates passed=%s", self.winner, row, report["passed"])
            self.ml.log_params({"winner": self.winner, "tuned": self.best_trial["tuned_selected"],
                                "settings": json.dumps(result.params)})
            self.ml.log_metrics({k: v for k, v in row.items() if k not in ("model", "run_id")})
            self.ml.log_artifact(str(metrics), artifact_path="selection")
            evaluation_plots(self.plots, self.table, truth, result.predictions, result.probabilities)
            if not report["passed"]:
                self.ml.log_artifacts(str(self.reports), artifact_path="reports")
                check_gates(row["macro_f1"], row["gap"], c)

            bundle = self.refit()
            report["parameters"] = self.parameters(self.winner, bundle.model)
            self.ml.log_params(report["parameters"])
            top = explain_model(self.plots, bundle, self.train, self.valid, truth)
            report["top_features"] = top
            summary = (f"# {self.winner}\n\nValidation macro F1 {row['macro_f1']:.4f}, "
                       f"accuracy {row['accuracy']:.1%}, repair recall {row['repair_recall']:.1%}, "
                       f"train gap {row['gap']:.4f}.\n\nTop features by absolute SHAP include "
                       f"{', '.join(top)}.\n\nValidation supported selection. Random splits may "
                       "overstate generalization across locations and years. SHAP explains the "
                       "refitted probabilities before class weights on validation-origin rows "
                       "included in the refit.\n")
            (self.reports / "summary.md").write_text(summary, encoding="utf-8")
            write_json(metrics, report)
            self.ml.log_artifacts(str(c.trained_model_dir), artifact_path="bundle")
            version = register_bundle(self.ml, bundle, self.valid.head(3))
            report["registry_version"] = version
            write_json(metrics, report)
            self.ml.log_artifacts(str(self.reports), artifact_path="reports")
            self.ml.set_tag("registry_version", version)
        from waterpump.model_versions import runtime_versions
        write_json(c.trained_model_dir / "metadata.json", {
            **runtime_versions(),
            "model_name": self.winner, "model_version": str(version),
            "training_date": datetime.now(timezone.utc).isoformat(),
            "validation_macro_f1": row["macro_f1"],
            "features": [col for col in self.train if col not in cfg.DROP_COLUMNS
                         and col not in ("pump_age", "population_missing", "construction_year_missing",
                                         "gps_height_missing", "amount_tsh_zero")],
            "classes": self.labels.classes_.tolist(),
            "classification_report": report["classification_report"],
            "confusion_matrix": report["confusion_matrix"],
            "top_features": top,
        })
        publish_bundle(c.trained_model_dir, c.final_dir)
        return ModelTrainerArtifact(c.trained_model_file_path, result.train, result.valid,
                                    metrics, run.info.run_id, version)

    @logged_step
    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        self.ml = configure_tracking()
        # Make setup visible even when a native backend fails before the first fit.
        with self.ml.start_run(run_name="Training setup", tags={**self.tags, "stage": "setup"}):
            self.ml.log_params({"seed": self.config.seed, "folds": self.config.folds,
                                "optuna_trials": self.config.n_trials,
                                "expected_score": self.config.expected_score,
                                "gap_limit": self.config.overfitting_limit,
                                "candidates": ", ".join(MODEL_SPECS)})
            self.ml.set_tag("step", "backend_preflight")
            self.preflight()
            self.ml.set_tag("step", "input_checks")
            self.load_training_data()
            self.ml.set_tag("data_sha256", self.tags["data_sha256"])
            self.ml.log_params({"train_rows": len(self.full.y), "validation_rows": len(self.full.truth),
                                "features": self.full.train.shape[1]})
            self.ml.set_tag("step", "cross_validation")
            self.prepare_comparison()
            self.ml.set_tag("step", "complete")
        self.compare()
        self.tune()
        return self.finalize()
