from pathlib import Path

PIPELINE_NAME = "waterpump"
ARTIFACT_DIR = "Artifacts"
TARGET_COLUMN = "status_group"
ID_COLUMN = "id"

RAW_DATA_DIR = Path("Pump_Data/raw")
TRAINING_VALUES_FILE = "train.csv"
TRAINING_LABELS_FILE = "train-labels.csv"
TEST_VALUES_FILE = "test.csv"
CLEAN_FILE = Path("data/interim/pump_clean.csv")

DATA_INGESTION_DIR = "data_ingestion"
FEATURE_STORE_DIR = "feature_store"
INGESTED_DIR = "ingested"
FEATURE_STORE_FILE = "pump_data.csv"
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
TEST_SIZE = 0.2
RANDOM_SEED = 42

SCHEMA_FILE = Path("data_schema/schema.yaml")
DATA_VALIDATION_DIR = "data_validation"
VALIDATED_DIR = "validated"
INVALID_DIR = "invalid"
DRIFT_REPORT_DIR = "drift_report"
DRIFT_REPORT_FILE = "report.yaml"
DRIFT_THRESHOLD = 0.05
MISSING_LIMIT = 0.40
CLASS_SHARE_LIMIT = 0.03

DATA_TRANSFORMATION_DIR = "data_transformation"
TRANSFORMED_DIR = "transformed"
TRANSFORMED_OBJECT_DIR = "transformed_object"
TRANSFORMED_TRAIN_FILE = "train.npy"
TRANSFORMED_TEST_FILE = "test.npy"
PREPROCESSING_FILE = "preprocessing.pkl"
FEATURE_NAMES_FILE = "feature_names.json"
CLASS_MAPPING = {"functional": 0, "functional needs repair": 1, "non functional": 2}
DROP_COLUMNS = (
    ID_COLUMN, TARGET_COLUMN, "recorded_by", "wpt_name", "num_private", "subvillage",
    "scheme_name", "extraction_type_group", "extraction_type_class", "management_group",
    "payment_type", "quality_group", "quantity_group", "source_type", "source_class",
    "waterpoint_type_group",
)
RARE_LIMIT = 10
ONE_HOT_LIMIT = 15
NUMERIC_IMPUTATION = "median"
TEXT_FILL = "unknown"

RAW_SCHEMA_FILE = Path("data_schema/raw_schema.yaml")
MODEL_TRAINER_DIR = "model_trainer"
TRAINED_MODEL_DIR = "trained_model"
MODEL_FILE = "model.pkl"
EXPERIMENT = "pump-status"
REGISTRY_NAME = "waterpump-status"
EXPECTED_SCORE = 0.70
MAX_GAP = 0.15
CV_FOLDS = 5
OPTUNA_TRIALS = 30
