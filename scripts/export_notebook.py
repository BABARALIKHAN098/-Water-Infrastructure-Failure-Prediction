"""Run from project root with python -m scripts.export_notebook."""
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from waterpump.model_versions import runtime_versions
from waterpump.notebook_features import NotebookFeatures
from waterpump.utils.ml_utils.model.estimator import WaterPumpModel
from waterpump.utils.ml_utils.model.tracking import publish_bundle


def export():
    source = Path("artifacts")
    model_file = source / "model.pkl"
    versions = runtime_versions()
    pins = Path("notebooks/requirements-model.txt").read_text().splitlines()
    recorded = dict(line.split("==") for line in pins if "==" in line)
    if versions["python_version"] != "3.14.6" or any(
            recorded.get(k) != v for k, v in versions["library_versions"].items()):
        raise RuntimeError("Export in the notebook training environment")
    model = joblib.load(model_file)
    labels = joblib.load(source / "label_encoder.pkl")
    metrics = json.loads((source / "metrics.json").read_text())
    raw = pd.read_csv("Pump_Data/raw/train.csv", low_memory=False)
    clean = pd.read_csv("data/interim/pump_clean.csv").drop(columns="status_group")
    adapter = NotebookFeatures().fit(raw, clean)
    check = adapter.transform(raw)
    for c in clean:
        a, b = check[c], clean[c]
        same = np.isclose(a, b, equal_nan=True) if b.dtype.kind in "if" else a.astype(str) == b.astype(str)
        if not same.all():
            raise ValueError((c, (~same).sum(), list(zip(a[~same][:3], b[~same][:3]))))
    prep = Pipeline([("raw", adapter), ("prep", model[0])])
    bundle = WaterPumpModel(prep, model[-1], labels)
    np.testing.assert_allclose(bundle.predict_proba(raw.head(100)), model.predict_proba(clean.head(100)))
    metadata = dict(**versions, model_name=metrics["best_model"], model_version=sha256(model_file.read_bytes()).hexdigest()[:12],
                    training_date=datetime.fromtimestamp(model_file.stat().st_mtime, timezone.utc).isoformat(),
                    training_date_source="model file modification time",
                    validation_macro_f1=metrics["classification_report"]["macro avg"]["f1-score"],
                    classification_report=metrics["classification_report"],
                    confusion_matrix=metrics["confusion_matrix"],
                    top_features=pd.read_csv(source / "reports/feature_importance.csv").iloc[:8, 0].tolist(),
                    features=adapter.raw, classes=labels.classes_.tolist())
    stage = source / uuid4().hex
    stage.mkdir()
    try:

        for name, obj in (("model", bundle), ("preprocessor", prep), ("label_encoder", labels)):
            joblib.dump(obj, stage / (name + ".pkl"), compress=2)
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2))
        publish_bundle(stage, Path("final_model"))
    finally:
        for file in stage.iterdir():
            file.unlink()
        stage.rmdir()


if __name__ == "__main__":
    export()
