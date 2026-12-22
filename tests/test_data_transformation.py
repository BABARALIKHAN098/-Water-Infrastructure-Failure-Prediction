import json

import numpy as np
import pandas as pd
import pytest

from waterpump.components.data_transformation import DataTransformation, FrequencyEncoder
from waterpump.entity.artifact_entity import DataValidationArtifact
from waterpump.entity.config_entity import DataTransformationConfig, TrainingPipelineConfig
from waterpump.utils.main_utils.utils import load_numpy_array_data, load_object


@pytest.mark.parametrize("encoding,smote", [("frequency", True), ("ordinal", False)])
def test_saved_pipeline(tmp_path, encoding, smote):
    train = pd.DataFrame({
        "amount_tsh": [0, 10, 20] * 4,
        "population": range(12),
        "gps_height": 120,
        "longitude": 35,
        "latitude": -6,
        "date_recorded": "2012-05-14",
        "construction_year": 1999,
        "region": "North",
        "funder": ["Gov", " GOVERNMENT "] * 6,
        "status_group": ["functional"] * 6 + ["functional needs repair"] * 2 + ["non functional"] * 4,
    })
    test = train.head(1).assign(region="new region", population=99999, funder="new funder")
    inputs = DataValidationArtifact(True, tmp_path/"train.csv", tmp_path/"test.csv",
                                    tmp_path/"bad_train", tmp_path/"bad_test", tmp_path/"report")
    train.to_csv(inputs.valid_train_file_path, index=False)
    test.to_csv(inputs.valid_test_file_path, index=False)
    config = DataTransformationConfig(TrainingPipelineConfig(tmp_path), encoding, smote)
    output = DataTransformation(inputs, config).initiate_data_transformation()
    pipe = load_object(output.transformed_object_file_path)
    a = load_numpy_array_data(output.transformed_train_file_path)
    b = load_numpy_array_data(output.transformed_test_file_path)
    names = json.loads(config.feature_names_file_path.read_text())
    assert a.shape == (18 if smote else 12, len(names) + 1)
    assert b.shape == (1, a.shape[1])
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert "government" in pipe["features"].kept_["funder"]
    assert pipe["features"].bounds_.population.max() <= 11
    assert pipe.label_encoder_.inverse_transform([1])[0] == "functional needs repair"
    raw = test.drop(columns="status_group").iloc[0].to_dict()
    raw.update(id=1, recorded_by="test", num_private=0)
    np.testing.assert_allclose(pipe.transform(raw), b[:, :-1])


def test_frequency_excludes_held_out_rows():
    frame = pd.DataFrame({"ward": ["A", "B", "C", "D", "E"]})
    encoder = FrequencyEncoder()
    assert (encoder.fit_transform(frame) == 0).all()
    assert (encoder.transform(frame) == .2).all()
