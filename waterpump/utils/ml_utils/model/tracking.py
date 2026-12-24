"""MLflow tracking and publication helpers for timestamped training runs."""
import os
import shutil
from time import sleep
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np

from waterpump.constant import training_pipeline as cfg
from waterpump.utils.main_utils.utils import logged_step


@logged_step
def configure_tracking():
    keys = ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")
    missing = [k for k in keys if not os.environ.get(k, "").strip()]
    if missing:
        raise ValueError(f"Missing tracking settings: {missing}")
    uri = os.environ[keys[0]]
    parsed = urlsplit(uri)
    if (parsed.scheme != "https" or parsed.hostname != "dagshub.com" or parsed.username
            or parsed.password or parsed.query or parsed.fragment
            or not parsed.path.rstrip("/").endswith(".mlflow")):
        raise ValueError("Expected a credential-free DagsHub repository MLflow URI")
    import mlflow
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    mlflow.set_experiment(cfg.EXPERIMENT)
    return mlflow


@logged_step
def register_bundle(mlflow, bundle, sample):
    # Log an MLflow model directory under the run, including the wrapper source.
    # This keeps the registered source addressable via a runs:/ URI.
    from tempfile import TemporaryDirectory
    libraries = ["scikit-learn", "pandas", "numpy", "joblib", "imbalanced-learn",
                 "scipy", "pyyaml", "xgboost", "catboost", "lightgbm", "mlflow"]
    try:
        version("xgboost")
    except PackageNotFoundError:
        libraries[libraries.index("xgboost")] = "xgboost-cpu"
    requirements = [f"{k}=={version(k)}" for k in libraries]
    with TemporaryDirectory() as temp:
        path = Path(temp) / "model"
        signature = mlflow.models.infer_signature(sample, bundle.predict(sample))
        mlflow.sklearn.save_model(bundle, str(path), code_paths=["waterpump"],
                                  serialization_format="cloudpickle", signature=signature,
                                  pip_requirements=requirements)
        checksum = sha256((path / "model.pkl").read_bytes()).digest()
        mlflow.log_artifacts(str(path), artifact_path="model")
    uri = f"runs:/{mlflow.active_run().info.run_id}/model"
    registered = mlflow.register_model(uri, cfg.REGISTRY_NAME)
    # Verify the returned artifact against our own upload before deserializing it.
    with TemporaryDirectory() as temp:
        remote = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{cfg.REGISTRY_NAME}/{registered.version}/model.pkl",
            dst_path=temp,
        )
        payload = Path(remote).read_bytes()
        if sha256(payload).digest() != checksum:
            raise ValueError("Registered model differs from the uploaded model")
        import cloudpickle
        model = cloudpickle.loads(payload)
        np.testing.assert_array_equal(bundle.predict(sample), model.predict(sample))
    return str(registered.version)


def _replace(source, target):
    """Allow short-lived Windows file locks to clear during publish or rollback."""
    for delay in (0.05, 0.1, 0.2, 0.4):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != "nt":
                raise
            sleep(delay)
    os.replace(source, target)


@logged_step
def publish_bundle(source, target):
    """Stage the complete release and restore the old files if replacement fails."""
    target.mkdir(parents=True, exist_ok=True)
    files = [cfg.MODEL_FILE, "preprocessor.pkl", "label_encoder.pkl"]
    if (source / "metadata.json").exists():
        files.append("metadata.json")
    stage = target / f".stage-{uuid4().hex}"
    stage.mkdir()
    replaced = []
    try:
        for name in files:
            shutil.copy2(source / name, stage / name)
            if (target / name).exists():
                shutil.copy2(target / name, stage / (name + ".bak"))
        for name in reversed(files):
            _replace(stage / name, target / name)
            replaced.append(name)
    except Exception:
        for name in reversed(replaced):
            backup = stage / (name + ".bak")
            if backup.exists():
                _replace(backup, target / name)
            else:
                (target / name).unlink()
        raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
