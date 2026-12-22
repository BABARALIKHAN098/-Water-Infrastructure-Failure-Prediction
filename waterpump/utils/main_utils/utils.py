from functools import wraps
from pathlib import Path

import joblib
import numpy as np
import yaml

from waterpump.exception import WaterPumpException
from waterpump.logging import get_logger


def logged_step(func):
    """Keep the original traceback when a nested pipeline step fails."""
    @wraps(func)
    def wrapped(*args, **kwargs):
        logger = get_logger()
        name = func.__qualname__
        logger.info("Start %s", name)
        try:
            result = func(*args, **kwargs)
        except WaterPumpException:
            logger.error("End %s (failed)", name)
            raise
        except Exception as exc:
            logger.exception("End %s (failed)", name)
            raise WaterPumpException(name, exc) from exc
        logger.info("End %s", name)
        return result
    return wrapped


def _output(file_path):
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@logged_step
def read_yaml_file(file_path):
    with Path(file_path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@logged_step
def write_yaml_file(file_path, content):
    with _output(file_path).open("w", encoding="utf-8") as stream:
        yaml.safe_dump(content, stream, sort_keys=False)


@logged_step
def save_numpy_array_data(file_path, array):
    with _output(file_path).open("wb") as stream:
        np.save(stream, array, allow_pickle=False)


@logged_step
def load_numpy_array_data(file_path):
    return np.load(file_path, allow_pickle=False)


@logged_step
def save_object(file_path, obj):
    joblib.dump(obj, _output(file_path))


@logged_step
def load_object(file_path):
    """Load only trusted project artifacts."""
    return joblib.load(file_path)
