import json
from functools import partial

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier

from waterpump.components import model_trainer as trainer
from waterpump.components.data_transformation import DataTransformation
from waterpump.constant import training_pipeline as cfg
from waterpump.entity.artifact_entity import DataValidationArtifact
from waterpump.entity.config_entity import (
    DataTransformationConfig, ModelTrainerConfig, TrainingPipelineConfig,
)
from waterpump.exception import WaterPumpException
from waterpump.utils.main_utils.utils import load_object, read_yaml_file
from waterpump.utils.ml_utils.metric.classification_metric import classification_metrics
from waterpump.utils.ml_utils.model.candidates import MODEL_SPECS, ENSEMBLES, STACK
from waterpump.utils.ml_utils.model.comparison import rank
from waterpump.utils.ml_utils.model.tracking import configure_tracking, publish_bundle


def test_boundaries_and_metrics(tmp_path):
    config = ModelTrainerConfig(TrainingPipelineConfig(tmp_path))
    trainer.check_gates(.70, .15, config)
    for score, gap in [(.6999, .01), (.707861, .17279)]:
        with pytest.raises(WaterPumpException):
            trainer.check_gates(score, gap, config)
    metrics = classification_metrics([0, 1, 1, 2], [0, 1, 0, 2])
    assert metrics.repair_recall == .5 and metrics.accuracy == .75
    assert len(MODEL_SPECS) == 15
    row = dict(model="a", macro_f1=.7, repair_recall=.5, prediction_s=2.)
    assert rank(dict(row, repair_recall=.6)) < rank(row)
    assert rank(dict(row, prediction_s=.01)) < rank(row)


def test_credentials_required(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)
    with pytest.raises(WaterPumpException, match="MLFLOW_TRACKING_PASSWORD"):
        configure_tracking()


def test_rollback(tmp_path, monkeypatch):
    import os
    old, new = tmp_path / "old", tmp_path / "new"
    for folder in (old, new):
        folder.mkdir()
        for name in ("model.pkl", "preprocessor.pkl", "label_encoder.pkl"):
            (folder / name).write_text(folder.name)
    original = os.replace

    def fail_model(src, dest):
        if src.name == "model.pkl":
            raise OSError("simulated lock")
        original(src, dest)

    monkeypatch.setattr(os, "replace", fail_model)
    with pytest.raises(WaterPumpException, match="simulated lock"):
        publish_bundle(new, old)
    assert all(p.read_text() == "old" for p in old.iterdir())


def fixture_data(tmp_path):
    pipeline = TrainingPipelineConfig(tmp_path)
    folder = pipeline.artifact_dir
    schema = read_yaml_file(cfg.RAW_SCHEMA_FILE)
    ingested = folder / cfg.DATA_INGESTION_DIR / cfg.INGESTED_DIR
    ingested.mkdir(parents=True)
    for split, n, offset in (("train", 90, 0), ("test", 18, 90)):
        code = np.arange(n) % 3
        data = {c: ["sample"] * n for c in schema["columns"]}
        data.update({c: np.arange(n) % 7 + 1 for c in schema["numeric_columns"]})
        data.update(date_recorded="2011-01-02", longitude=35, latitude=-5,
                    construction_year=1990, region="north", gps_height=100 + code * 500,
                    status_group=np.asarray(list(cfg.CLASS_MAPPING))[code])
        frame = pd.DataFrame(data)
        frame.to_csv(folder / f"{split}.csv", index=False)
        frame.assign(id=np.arange(n) + offset).to_csv(ingested / f"{split}.csv", index=False)
    validation = DataValidationArtifact(True, folder/"train.csv", folder/"test.csv",
                                        None, None, None)
    config = DataTransformationConfig(pipeline, use_smote=False)
    arrays = DataTransformation(validation, config).initiate_data_transformation()
    return trainer.ModelTrainer(arrays, validation, ModelTrainerConfig(pipeline))


def test_reject_misaligned_array(tmp_path):
    component = fixture_data(tmp_path)
    path = component.artifact.transformed_train_file_path
    x = np.load(path)
    np.save(path, np.vstack([x, x[-1]]))
    with pytest.raises(WaterPumpException, match="without SMOTE"):
        component.load_training_data()


def test_local_training(tmp_path, monkeypatch):
    """Exercise real MLflow locally with no remote credentials or production release."""
    monkeypatch.setenv("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    monkeypatch.setenv("MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING", "false")
    for key in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD", "MLFLOW_RUN_ID"):
        monkeypatch.delenv(key, raising=False)
    uri = "sqlite:///" + (tmp_path / "tracking.db").as_posix()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    import mlflow
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    experiment_id = mlflow.create_experiment("local-test", artifact_location=(tmp_path/"runs").as_uri())
    mlflow.set_experiment("local-test")
    monkeypatch.setattr(trainer, "configure_tracking", lambda: mlflow)
    for name in list(MODEL_SPECS):
        if name not in (*STACK, *ENSEMBLES):
            monkeypatch.delitem(MODEL_SPECS, name)
    monkeypatch.setitem(MODEL_SPECS, "ExtraTrees", partial(
        ExtraTreesClassifier, n_estimators=6, random_state=42))
    component = fixture_data(tmp_path)
    component.config.folds = 2
    component.config.n_trials = 2
    component.config.final_dir = tmp_path / "release"
    result = component.initiate_model_trainer()
    report = json.loads(result.metrics_file_path.read_text())
    assert report["passed"] and len(report["comparison"]) == 5
    runs = mlflow.search_runs(experiment_ids=[experiment_id])
    assert len(runs) == 10
    setup = runs[runs["tags.stage"] == "setup"].iloc[0]
    assert setup["tags.step"] == "complete"
    assert setup["params.folds"] == "2"
    assert 0 <= setup["metrics.cv_macro_f1_Voting"] <= 1
    assert len(list(component.plots.glob("shap_*.png"))) == 6
    bundle = load_object(component.config.final_dir / "model.pkl")
    assert bundle.predict(component.valid.iloc[0].to_dict())[0] == "functional"

    def blocked():
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(component, "preflight", blocked)
    with pytest.raises(WaterPumpException, match="backend unavailable"):
        component.initiate_model_trainer()
    failed = mlflow.search_runs(experiment_ids=[experiment_id], filter_string="attributes.status = 'FAILED'")
    assert len(failed) == 1
    assert failed.iloc[0]["tags.step"] == "backend_preflight"
