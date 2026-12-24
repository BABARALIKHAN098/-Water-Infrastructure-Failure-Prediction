import csv
import io
import json
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from app.main import create_app
from app.settings import Settings
from waterpump.constant.serving import CLASSES
from waterpump.exception import WaterPumpException

ROW = {"id": 53, "region": "Iringa", "population": 109, "construction_year": 1999,
       "date_recorded": "2011-03-14", "public_meeting": True}


@pytest.fixture(scope="module")
def client():
    root = Path("logs") / uuid4().hex
    from app.database import Base, connect
    url = f"sqlite:///{root.as_posix()}/api.db"
    engine = connect(url)
    Base.metadata.create_all(engine)
    engine.dispose()
    settings = Settings(api_key="internal", database_url=url, max_batch_size=3, max_csv_size_mb=1,
                        prediction_log_dir=root, prediction_output_dir=root)
    with TestClient(create_app(settings)) as test:
        test.headers["X-API-Key"] = "internal"
        yield test
    for file in root.iterdir():
        file.unlink()
    root.rmdir()


def test_health(client):
    health = client.get("/health").json()
    info = client.get("/model/info").json()
    assert health["status"] == "ok" and health["model_name"] == info["model_name"]
    assert info["features"] and info["model_version"] == health["model_version"]
    assert client.get("/docs").is_success and client.get("/openapi.json").is_success


def test_predict(client, monkeypatch):
    model = client.app.state.model
    expected = model.predict(ROW)[0]
    calls = []
    original = model.predict_proba

    def spy(rows):
        calls.append(len(rows))
        return original(rows)

    monkeypatch.setattr(model, "predict_proba", spy)
    response = client.post("/predict", json={**ROW, "extra": "ignored"})
    body = response.json()
    assert body["prediction"] == expected and expected in CLASSES
    assert calls == [1]
    assert sum(body["probabilities"].values()) == pytest.approx(1)
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert float(response.headers["X-Process-Time-Ms"]) > 0
    root = client.app.state.settings.prediction_log_dir
    assert any(json.loads(line)["request_id"] == body["request_id"]
               for file in root.glob("*.jsonl") for line in file.read_text().splitlines())
    assert "waterpump_predictions_total" in client.get("/metrics").text


@pytest.mark.parametrize("row", [{"population": "ten"}, {"permit": 4}, {"date_recorded": "bad"}])
def test_invalid(client, row):
    assert client.post("/predict", json=row).status_code == 422


def test_batch(client):
    rows = [{"id": 1}, ROW, {"id": 5, "region": "unseen"}]
    result = client.post("/predict/batch", json={"records": rows}).json()
    assert [r["id"] for r in result["results"]] == [1, 53, 5]
    for invalid in ([], rows * 2, rows * 334):
        assert client.post("/predict/batch", json={"records": invalid}).status_code == 422


def test_csv(client):
    def upload(data):
        return client.post("/predict/csv", files={"file": ("test.csv", data, "text/csv")})
    response = upload("id,population\n1,10\n2,20\n3,\n4,40\n")
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert [r["id"] for r in rows] == list("1234")
    assert all(r["predicted"] in CLASSES for r in rows)
    sample = (Path(__file__).parent / "fixtures/sample_input.csv").read_text()
    expected = [r["id"] for r in csv.DictReader(io.StringIO(sample))]
    response = upload(sample)
    assert response.is_success
    predictions = list(csv.DictReader(io.StringIO(response.text)))
    assert [r["id"] for r in predictions] == expected
    assert all(r["predicted"] in CLASSES for r in predictions)
    assert upload("bad\n1").status_code == 422
    assert upload("population\nx").status_code == 422
    assert upload("x" * 1048577).status_code == 413


def test_missing_or_corrupt():
    root = Path("logs") / uuid4().hex
    root.mkdir(parents=True)
    (root / "metadata.json").write_bytes(Path("final_model/metadata.json").read_bytes())
    for broken in (False, True):
        if broken:
            (root / "model.pkl").write_bytes(b"invalid")
        with pytest.raises(WaterPumpException, match="model.pkl"):
            with TestClient(create_app(Settings(model_dir=root))):
                pytest.fail("started with invalid model")
    (root / "model.pkl").unlink()
    (root / "metadata.json").unlink()
    root.rmdir()


def test_unavailable(client, monkeypatch):
    monkeypatch.setitem(client.app.state._state, "model", None)
    assert client.post("/predict", json=ROW).status_code == 503
    assert client.get("/health").status_code == 503


def test_failure(client, monkeypatch):
    def fail(rows):
        raise RuntimeError("sensitive")
    monkeypatch.setattr(client.app.state.model, "predict_proba", fail)
    response = client.post("/predict", json=ROW)
    assert response.status_code == 500 and "sensitive" not in response.text


def test_key(client, monkeypatch):
    monkeypatch.setitem(client.app.state._state, "settings", Settings(api_key="test"))
    assert client.post("/predict", json=ROW).status_code == 401
    response = client.post("/explain", json=ROW, headers={"X-API-Key": "test"})
    assert response.json()["contributions"]
