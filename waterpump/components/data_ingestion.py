import pandas as pd
from sklearn.model_selection import train_test_split

from waterpump.constant import training_pipeline as cfg
from waterpump.entity.artifact_entity import DataIngestionArtifact
from waterpump.entity.config_entity import DataIngestionConfig
from waterpump.logging import get_logger
from waterpump.utils.main_utils.utils import logged_step


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config
        self.logger = get_logger()

    @logged_step
    def read_raw_data(self):
        def read(path):
            frame = pd.read_csv(path)
            self.logger.info("Read %d rows from %s", len(frame), path)
            return frame

        if self.config.clean_file_path is not None:
            return read(self.config.clean_file_path), None

        raw = self.config.raw_data_dir
        values = read(raw / cfg.TRAINING_VALUES_FILE)
        labels = read(raw / cfg.TRAINING_LABELS_FILE)
        competition = read(raw / cfg.TEST_VALUES_FILE)
        if set(competition.columns) != set(values.columns):
            raise ValueError("Raw train and competition feature columns differ")
        return values, labels

    @logged_step
    def merge_data(self, values, labels=None):
        if labels is None:
            merged = values
            self.logger.info("Using pre-merged EDA data")
        else:
            key = cfg.ID_COLUMN
            if values[key].isna().any() or labels[key].isna().any():
                raise ValueError("Missing pump ID")
            merged = values.merge(labels[[key, cfg.TARGET_COLUMN]], on=key,
                                  how="inner", validate="one_to_one")
            if len(merged) != len(values) or len(merged) != len(labels):
                raise ValueError(f"ID mismatch: {len(values)} values, {len(labels)} labels, "
                                 f"{len(merged)} matches")
        if merged.empty or merged[cfg.TARGET_COLUMN].isna().any():
            raise ValueError("Empty dataset or missing status_group labels")
        self.logger.info("Merged dataset has %d labeled rows", len(merged))
        return merged

    def _save(self, frame, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        self.logger.info("Saved %d rows to %s", len(frame), path)

    @logged_step
    def export_data_into_feature_store(self, frame):
        self._save(frame, self.config.feature_store_file_path)

    @logged_step
    def split_data_as_train_test(self, frame):
        target = cfg.TARGET_COLUMN
        train, test = train_test_split(
            frame, test_size=self.config.train_test_split_ratio,
            random_state=self.config.random_seed, stratify=frame[target],
        )
        if len(train) + len(test) != len(frame):
            raise ValueError("Split row count mismatch")
        for part in (train, test):
            if set(part[target]) != set(frame[target]):
                raise ValueError("Every class must appear in both splits")
        self._save(train, self.config.training_file_path)
        self._save(test, self.config.test_file_path)
        return DataIngestionArtifact(self.config.training_file_path, self.config.test_file_path)

    @logged_step
    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        values, labels = self.read_raw_data()
        merged = self.merge_data(values, labels)
        self.export_data_into_feature_store(merged)
        artifact = self.split_data_as_train_test(merged)
        self.logger.info("Ingested %d rows", len(merged))
        return artifact
