import pandas as pd
import pytest

from waterpump.components.data_validation import DataValidation
from waterpump.entity.artifact_entity import DataIngestionArtifact
from waterpump.entity.config_entity import DataValidationConfig, TrainingPipelineConfig
from waterpump.exception import WaterPumpException
from waterpump.pipeline.training_pipeline import TrainingPipeline
from waterpump.utils.main_utils.utils import read_yaml_file


@pytest.fixture
def inputs(tmp_path):
    schema = read_yaml_file("data_schema/schema.yaml")
    data = {c: [1, 2, 3] for c in schema["numeric_columns"]}
    for c in schema["numeric_columns"]:
        if schema["columns"][c] == "int8":
            data[c] = [0, 0, 1]
    data.update({c: ["one", "two", "three"] for c in schema["categorical_columns"]})
    data.update(region_code=1, district_code=2, latitude=-6, longitude=35,
                date_recorded="2012-01-01", status_group=schema["target_classes"])
    frame = pd.DataFrame(data)
    artifact = DataIngestionArtifact(tmp_path / "train.csv", tmp_path / "test.csv")
    frame.to_csv(artifact.trained_file_path, index=False)
    frame.to_csv(artifact.test_file_path, index=False)
    return artifact, frame


@pytest.mark.parametrize("issue", ["missing", "dtype", "classes", "extra"])
def test_pipeline_stops_on_invalid_data(inputs, tmp_path, monkeypatch, issue):
    artifact, frame = inputs
    if issue == "missing":
        frame = frame.drop(columns="longitude")
    elif issue == "dtype":
        frame["population"] = "invalid"
    elif issue == "extra":
        frame["unexpected"] = 1
    else:
        frame["status_group"] = "functional"
    frame.to_csv(artifact.trained_file_path, index=False)
    monkeypatch.setattr("waterpump.pipeline.training_pipeline.TrainingPipelineConfig",
                        lambda: TrainingPipelineConfig(tmp_path))
    pipeline = TrainingPipeline()
    monkeypatch.setattr(pipeline, "start_data_ingestion", lambda: artifact)
    with pytest.raises(WaterPumpException, match="Validation failed"):
        pipeline.run_pipeline()
    config = DataValidationConfig(pipeline.training_pipeline_config)
    assert config.invalid_train_file_path.exists() and config.invalid_test_file_path.exists()
    assert not config.valid_train_file_path.exists()
    assert config.drift_report_file_path.exists()


def test_advisories_and_report(inputs, tmp_path):
    artifact, frame = inputs
    train = frame.assign(id=[1, 2, 3], longitude=0, funder="unknown", population=-1)
    pd.concat([train, train]).to_csv(artifact.trained_file_path, index=False)
    config = DataValidationConfig(TrainingPipelineConfig(tmp_path))
    validation = DataValidation(artifact, config)
    out = validation.initiate_data_validation()
    assert out.validation_status
    saved = pd.read_csv(out.valid_train_file_path)
    assert len(saved) == 3 and "id" not in saved
    report = read_yaml_file(out.drift_report_file_path)
    assert set(report["columns"]) == set(frame)
    assert all(0 <= item["p_value"] <= 1 for item in report["columns"].values())
    shifted = pd.concat([frame] * 20)
    assert validation.detect_dataset_drift(shifted, shifted.assign(population=900))
    assert read_yaml_file(out.drift_report_file_path)["summary"]["drifted_columns"] == ["population"]
