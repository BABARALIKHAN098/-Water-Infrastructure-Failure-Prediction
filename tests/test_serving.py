import json
from unittest.mock import MagicMock, Mock

import pytest

from app.settings import Settings
from waterpump.exception import WaterPumpException
from waterpump.model_versions import runtime_versions
from waterpump.pipeline.prediction_pipeline import PredictionPipeline


def test_preflight_before_unpickle(monkeypatch):
    metadata = runtime_versions()
    metadata["library_versions"]["numpy"] = "0"
    directory = MagicMock()
    (directory / "metadata.json").read_text.return_value = json.dumps(metadata)
    load = Mock()
    monkeypatch.setattr("joblib.load", load)
    with pytest.raises(WaterPumpException) as error:
        PredictionPipeline(directory)
    assert "numpy" in str(error.value.__cause__)
    load.assert_not_called()


def test_https_cookie(monkeypatch):
    monkeypatch.delenv("COOKIE_SECURE", raising=False)
    assert Settings(_env_file=None, app_env="production").cookie_secure
    assert not Settings(app_env="production", cookie_secure=False).cookie_secure
