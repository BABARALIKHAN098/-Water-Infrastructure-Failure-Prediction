from datetime import datetime
from pathlib import Path

from waterpump.constant import training_pipeline as cfg
from waterpump.exception import WaterPumpException
from waterpump.logging import get_logger


class TrainingPipelineConfig:
    def __init__(self, artifact_root=cfg.ARTIFACT_DIR):
        self.pipeline_name = cfg.PIPELINE_NAME
        now = datetime.now()
        self.timestamp = now.strftime("%m_%d_%Y_%H_%M_%S")
        self.artifact_dir = Path(artifact_root) / self.timestamp
        try:
            try:
                self.artifact_dir.mkdir(parents=True)
            except FileExistsError:
                # Keep simultaneous runs separate.
                self.timestamp += now.strftime("_%f")
                self.artifact_dir = Path(artifact_root) / self.timestamp
                self.artifact_dir.mkdir()
        except OSError as exc:
            get_logger().exception("Cannot create %s", self.artifact_dir)
            raise WaterPumpException("Cannot create artifact directory", exc) from exc


class DataIngestionConfig:
    def __init__(self, pipeline_config, raw_data_dir=cfg.RAW_DATA_DIR,
                 clean_file_path=cfg.CLEAN_FILE):
        self.raw_data_dir = Path(raw_data_dir)
        # Explicit None selects the original raw training and competition files.
        self.clean_file_path = Path(clean_file_path) if clean_file_path is not None else None
        self.data_ingestion_dir = pipeline_config.artifact_dir / cfg.DATA_INGESTION_DIR
        self.feature_store_file_path = (
            self.data_ingestion_dir / cfg.FEATURE_STORE_DIR / cfg.FEATURE_STORE_FILE
        )
        ingested = self.data_ingestion_dir / cfg.INGESTED_DIR
        self.training_file_path = ingested / cfg.TRAIN_FILE
        self.test_file_path = ingested / cfg.TEST_FILE
        self.train_test_split_ratio = cfg.TEST_SIZE
        self.random_seed = cfg.RANDOM_SEED


class DataValidationConfig:
    def __init__(self, pipeline_config):
        self.schema_file_path = cfg.SCHEMA_FILE
        self.data_validation_dir = pipeline_config.artifact_dir / cfg.DATA_VALIDATION_DIR
        valid = self.data_validation_dir / cfg.VALIDATED_DIR
        invalid = self.data_validation_dir / cfg.INVALID_DIR
        self.valid_train_file_path = valid / cfg.TRAIN_FILE
        self.valid_test_file_path = valid / cfg.TEST_FILE
        self.invalid_train_file_path = invalid / cfg.TRAIN_FILE
        self.invalid_test_file_path = invalid / cfg.TEST_FILE
        self.drift_report_file_path = (
            self.data_validation_dir / cfg.DRIFT_REPORT_DIR / cfg.DRIFT_REPORT_FILE
        )
        self.drift_threshold = cfg.DRIFT_THRESHOLD
        self.missing_limit = cfg.MISSING_LIMIT


class DataTransformationConfig:
    def __init__(self, pipeline_config, encoding="frequency", use_smote=True):
        self.data_transformation_dir = pipeline_config.artifact_dir / cfg.DATA_TRANSFORMATION_DIR
        arrays = self.data_transformation_dir / cfg.TRANSFORMED_DIR
        objects = self.data_transformation_dir / cfg.TRANSFORMED_OBJECT_DIR
        self.transformed_train_file_path = arrays / cfg.TRANSFORMED_TRAIN_FILE
        self.transformed_test_file_path = arrays / cfg.TRANSFORMED_TEST_FILE
        self.transformed_object_file_path = objects / cfg.PREPROCESSING_FILE
        self.feature_names_file_path = objects / cfg.FEATURE_NAMES_FILE
        self.encoding = encoding
        self.use_smote = use_smote
        self.rare_limit = cfg.RARE_LIMIT


class ModelTrainerConfig:
    def __init__(self, pipeline_config):
        self.run_dir = pipeline_config.artifact_dir
        self.model_trainer_dir = self.run_dir / cfg.MODEL_TRAINER_DIR
        self.trained_model_dir = self.model_trainer_dir / cfg.TRAINED_MODEL_DIR
        self.trained_model_file_path = self.trained_model_dir / cfg.MODEL_FILE
        self.reports = self.model_trainer_dir / "reports"
        self.final_dir = Path("final_model")
        self.expected_score = cfg.EXPECTED_SCORE
        self.overfitting_limit = cfg.MAX_GAP
        self.n_trials = cfg.OPTUNA_TRIALS
        self.folds = cfg.CV_FOLDS
        self.seed = cfg.RANDOM_SEED
