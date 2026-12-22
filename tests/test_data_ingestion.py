import numpy as np
import pandas as pd
import pytest

from waterpump.components.data_ingestion import DataIngestion
from waterpump.entity.config_entity import DataIngestionConfig, TrainingPipelineConfig
from waterpump.exception import WaterPumpException
from waterpump.utils.main_utils import utils


def test_raw_merge_and_split(tmp_path):
    config = DataIngestionConfig(TrainingPipelineConfig(tmp_path), tmp_path, None)
    values = pd.DataFrame({"id": range(100), "height": range(100)})
    labels = pd.DataFrame({"id": range(100), "status_group": ["ok"]*60 + ["fail"]*30 + ["repair"]*10})
    values.to_csv(tmp_path / "train.csv", index=False)
    labels.iloc[::-1].to_csv(tmp_path / "train-labels.csv", index=False)
    values.iloc[:0].to_csv(tmp_path / "test.csv", index=False)
    ingestion = DataIngestion(config)
    artifact = ingestion.initiate_data_ingestion()
    train = pd.read_csv(artifact.trained_file_path)
    test = pd.read_csv(artifact.test_file_path)
    assert (len(train), len(test)) == (80, 20)
    assert set(train.id).isdisjoint(test.id)
    pd.testing.assert_frame_equal(pd.read_csv(config.feature_store_file_path), values.merge(labels))
    for part in [train, test]:
        assert part.status_group.value_counts(normalize=True).equals(
            labels.status_group.value_counts(normalize=True)
        )
    with pytest.raises(WaterPumpException, match="ID mismatch"):
        ingestion.merge_data(values, labels.iloc[:-1])
    with pytest.raises(WaterPumpException):
        ingestion.merge_data(values, pd.concat([labels, labels.head(1)]))


def test_missing_file(tmp_path):
    config = DataIngestionConfig(TrainingPipelineConfig(tmp_path), clean_file_path=tmp_path / "missing.csv")
    with pytest.raises(WaterPumpException, match=r"missing\.csv.*\.py:\d+"):
        DataIngestion(config).initiate_data_ingestion()


def test_utilities(tmp_path):
    folder = tmp_path / "nested"
    content = {"seed": 42}
    utils.write_yaml_file(folder / "params.yaml", content)
    assert utils.read_yaml_file(folder / "params.yaml") == content
    utils.save_object(folder / "obj.pkl", content)
    assert utils.load_object(folder / "obj.pkl") == content
    array = np.arange(10)
    utils.save_numpy_array_data(folder / "array.npy", array)
    np.testing.assert_array_equal(utils.load_numpy_array_data(folder / "array.npy"), array)
