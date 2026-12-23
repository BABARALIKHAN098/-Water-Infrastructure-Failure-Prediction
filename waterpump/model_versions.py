"""Runtime contract for serialized model bundles."""
import platform
from importlib.metadata import PackageNotFoundError, version

LIBRARIES = ("scikit-learn", "xgboost", "lightgbm", "catboost", "numpy", "pandas")


def runtime_versions():
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            if name != "xgboost":
                raise
            versions[name] = version("xgboost-cpu")
    return {"python_version": platform.python_version(), "library_versions": versions}


def validate_versions(metadata):
    current = runtime_versions()
    expected = {"python": metadata.get("python_version"), **metadata.get("library_versions", {})}
    for name, actual in {"python": current["python_version"], **current["library_versions"]}.items():
        if expected.get(name) != actual:
            raise RuntimeError(f"Model version mismatch for {name}: expected {expected.get(name)}, installed {actual}")
