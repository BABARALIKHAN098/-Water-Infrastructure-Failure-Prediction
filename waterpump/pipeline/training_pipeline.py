from waterpump.components.data_ingestion import DataIngestion
from waterpump.components.data_validation import DataValidation
from waterpump.components.data_transformation import DataTransformation
from waterpump.entity.artifact_entity import DataTransformationArtifact
from waterpump.entity.config_entity import DataTransformationConfig
from waterpump.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from waterpump.entity.config_entity import DataIngestionConfig, DataValidationConfig, TrainingPipelineConfig
from waterpump.utils.main_utils.utils import logged_step


class TrainingPipeline:
    def __init__(self):
        self.training_pipeline_config = TrainingPipelineConfig()

    @logged_step
    def start_data_ingestion(self) -> DataIngestionArtifact:
        config = DataIngestionConfig(self.training_pipeline_config)
        return DataIngestion(config).initiate_data_ingestion()

    @logged_step
    def start_data_validation(self, ingestion: DataIngestionArtifact) -> DataValidationArtifact:
        config = DataValidationConfig(self.training_pipeline_config)
        return DataValidation(ingestion, config).initiate_data_validation()

    @logged_step
    def start_data_transformation(self, validation: DataValidationArtifact) -> DataTransformationArtifact:
        config = DataTransformationConfig(self.training_pipeline_config)
        return DataTransformation(validation, config).initiate_data_transformation()

    @logged_step
    def run_pipeline(self) -> DataTransformationArtifact:
        artifact = self.start_data_validation(self.start_data_ingestion())
        if not artifact.validation_status:
            # logged_step wraps the failure in WaterPumpException with its source line.
            raise ValueError(f"Validation failed. See {artifact.invalid_train_file_path.parent}")
        return self.start_data_transformation(artifact)
