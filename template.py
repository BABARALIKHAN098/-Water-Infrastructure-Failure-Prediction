import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="[%(asctime)s]: %(message)s:")

project_name = "waterpump"

list_of_files = [
    ".github/workflows/main.yml",
    f"{project_name}/__init__.py",

    # components
    f"{project_name}/components/__init__.py",
    f"{project_name}/components/data_ingestion.py",
    f"{project_name}/components/data_validation.py",
    f"{project_name}/components/data_transformation.py",
    f"{project_name}/components/model_trainer.py",
    f"{project_name}/components/model_explainer.py",

    # constants
    f"{project_name}/constant/__init__.py",
    f"{project_name}/constant/training_pipeline/__init__.py",

    # entity
    f"{project_name}/entity/__init__.py",
    f"{project_name}/entity/config_entity.py",
    f"{project_name}/entity/artifact_entity.py",

    # exception and logging
    f"{project_name}/exception/__init__.py",
    f"{project_name}/exception/exception.py",
    f"{project_name}/logging/__init__.py",
    f"{project_name}/logging/logger.py",

    # pipeline
    f"{project_name}/pipeline/__init__.py",
    f"{project_name}/pipeline/training_pipeline.py",
    f"{project_name}/pipeline/prediction_pipeline.py",

    # monitoring
    f"{project_name}/monitoring/__init__.py",
    f"{project_name}/monitoring/drift.py",

    # utils
    f"{project_name}/utils/__init__.py",
    f"{project_name}/utils/main_utils/__init__.py",
    f"{project_name}/utils/main_utils/utils.py",
    f"{project_name}/utils/ml_utils/__init__.py",
    f"{project_name}/utils/ml_utils/metric/__init__.py",
    f"{project_name}/utils/ml_utils/metric/classification_metric.py",
    f"{project_name}/utils/ml_utils/model/__init__.py",
    f"{project_name}/utils/ml_utils/model/estimator.py",

    # data and config
    "Pump_Data/.gitkeep",
    "data_schema/schema.yaml",
    "final_model/.gitkeep",
    "prediction_output/.gitkeep",

    # app
    "templates/index.html",
    "static/style.css",
    "static/app.js",
    "tests/__init__.py",
    "tests/test_api.py",

    # root files
    "app.py",
    "main.py",
    "setup.py",
    "requirements.txt",
    "Dockerfile",
    ".dockerignore",
    ".gitignore",
    ".env",
    "README.md",
]

for filepath in list_of_files:
    filepath = Path(filepath)
    filedir, filename = os.path.split(filepath)

    if filedir != "":
        os.makedirs(filedir, exist_ok=True)
        logging.info(f"Creating directory: {filedir} for file: {filename}")

    if (not os.path.exists(filepath)) or (os.path.getsize(filepath) == 0):
        with open(filepath, "w") as f:
            pass
        logging.info(f"Creating empty file: {filepath}")
    else:
        logging.info(f"{filename} already exists")