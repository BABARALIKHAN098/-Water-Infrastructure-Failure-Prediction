from waterpump.components.data_ingestion import DataIngestion
from waterpump.components.data_validation import DataValidation
from waterpump.components.data_transformation import DataTransformation
from waterpump.constant import training_pipeline as cfg
from waterpump.entity.artifact_entity import (
    DataIngestionArtifact, DataTransformationArtifact, DataValidationArtifact, ModelTrainerArtifact,
)
from waterpump.entity.config_entity import (
    DataIngestionConfig, DataTransformationConfig, DataValidationConfig, ModelTrainerConfig,
    TrainingPipelineConfig,
)
from waterpump.utils.main_utils.utils import logged_step


class TrainingPipeline:
    def __init__(self):
        self.training_pipeline_config = TrainingPipelineConfig()

    @logged_step
    def start_data_ingestion(self) -> DataIngestionArtifact:
        config = DataIngestionConfig(self.training_pipeline_config, clean_file_path=None)
        return DataIngestion(config).initiate_data_ingestion()

    @logged_step
    def start_data_validation(self, ingestion: DataIngestionArtifact) -> DataValidationArtifact:
        config = DataValidationConfig(self.training_pipeline_config)
        config.schema_file_path = cfg.RAW_SCHEMA_FILE
        return DataValidation(ingestion, config).initiate_data_validation()

    @logged_step
    def start_data_transformation(self, validation: DataValidationArtifact) -> DataTransformationArtifact:
        config = DataTransformationConfig(self.training_pipeline_config, use_smote=False)
        return DataTransformation(validation, config).initiate_data_transformation()

    @logged_step
    def start_model_trainer(self, validation: DataValidationArtifact,
                            transformation: DataTransformationArtifact) -> ModelTrainerArtifact:
        from waterpump.components.model_trainer import ModelTrainer
        config = ModelTrainerConfig(self.training_pipeline_config)
        return ModelTrainer(transformation, validation, config).initiate_model_trainer()

    @logged_step
    def run_pipeline(self) -> ModelTrainerArtifact:
        artifact = self.start_data_validation(self.start_data_ingestion())
        if not artifact.validation_status:
            # logged_step wraps the failure in WaterPumpException with its source line.
            raise ValueError(f"Validation failed. See {artifact.invalid_train_file_path.parent}")
        transformed = self.start_data_transformation(artifact)
        return self.start_model_trainer(artifact, transformed)
