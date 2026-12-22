"""Preprocess validated pump rows and reuse the fitted pipeline for inference."""
import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer, LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler,
)

from waterpump.constant import training_pipeline as cfg
from waterpump.entity.artifact_entity import DataTransformationArtifact, DataValidationArtifact
from waterpump.entity.config_entity import DataTransformationConfig
from waterpump.logging import get_logger
from waterpump.utils.main_utils.utils import logged_step, save_numpy_array_data, save_object


MEASURES = ["construction_year", "population", "longitude", "latitude", "gps_height", "amount_tsh"]
FLAGS = ["construction_year_missing", "population_missing", "gps_height_missing", "amount_tsh_zero"]
ALIASES = {
    "gov": "government", "gov.": "government", "govt": "government",
    "goverment": "government", "goverment of tanzania": "government of tanzania",
}


def low_cardinality(frame):
    return [c for c in frame.select_dtypes(exclude="number")
            if c not in ("ward", "lga", "installer", "funder")
            and frame[c].nunique() <= cfg.ONE_HOT_LIMIT]


def high_cardinality(frame):
    low = low_cardinality(frame)
    return [c for c in frame.select_dtypes(exclude="number") if c not in low]


def numeric_columns(frame):
    return frame.select_dtypes(include="number").columns.tolist()


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Use held-out frequencies for training and full training counts for serving."""

    @logged_step
    def fit(self, X, y=None):
        self.maps_ = {c: X[c].value_counts(normalize=True) for c in X}
        return self

    @logged_step
    def transform(self, X):
        return np.column_stack([X[c].map(freq).fillna(0).to_numpy(dtype=float)
                                for c, freq in self.maps_.items()])

    @logged_step
    def fit_transform(self, X, y=None):
        output = np.zeros(X.shape)
        if len(X) > 1:
            folds = KFold(min(5, len(X)), shuffle=True, random_state=cfg.RANDOM_SEED)
            for a, b in folds.split(X):
                output[b] = FrequencyEncoder().fit(X.iloc[a]).transform(X.iloc[b])
        self.fit(X)
        return output

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_frequency" for c in self.maps_], dtype=object)


class PumpFeatures(TransformerMixin, BaseEstimator):
    """Learn the clipping bounds, regional statistics and category vocabulary."""

    def __init__(self, rare_limit=cfg.RARE_LIMIT):
        self.rare_limit = rare_limit

    @logged_step
    def fit(self, X, y=None):
        self.columns_ = X.columns.tolist()
        self.kept_ = {}
        for c in X.select_dtypes(exclude=["number", "datetime"]):
            counts = X[c].value_counts()
            self.kept_[c] = counts[counts >= self.rare_limit].index
        self.bounds_ = X[MEASURES].quantile([.01, .99])
        clipped = X[MEASURES].clip(self.bounds_.iloc[0], self.bounds_.iloc[1], axis=1)
        self.centers_ = clipped.groupby(X.region)[["latitude", "longitude"]].mean()
        self.center_ = clipped[["latitude", "longitude"]].mean()
        features = DataTransformation.add_features(X, self)
        columns = numeric_columns(features)
        self.medians_ = features[columns].groupby(X.region).median()
        return self

    @logged_step
    def transform(self, X):
        features = DataTransformation.add_features(X[self.columns_], self)
        counts = features.isna().sum().to_dict()
        for c in self.medians_:
            features[c] = features[c].fillna(X.region.map(self.medians_[c]))
        for c, kept in self.kept_.items():
            values = features[c]
            features[c] = values.where(values.isna() | values.isin(kept), "other").fillna(cfg.TEXT_FILL)
        get_logger().info("Features %s; imputation counts (regional and fallback): %s",
                          features.shape, counts)
        return features


class DataTransformation:
    @logged_step
    def __init__(self, validation: DataValidationArtifact, config: DataTransformationConfig):
        self.validation = validation
        self.config = config

    @staticmethod
    @logged_step
    def read_data(file_path):
        frame = pd.read_csv(file_path, low_memory=False)
        get_logger().info("Read %s shape=%s", file_path, frame.shape)
        return frame

    @staticmethod
    @logged_step
    def clean_data(rows):
        if isinstance(rows, dict):
            rows = [rows]
        x = pd.DataFrame(rows).copy()
        dropped = x.columns.intersection([*cfg.DROP_COLUMNS, "pump_age"])
        x.drop(columns=dropped, inplace=True)
        for c in MEASURES:
            x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
        for c in ("construction_year", "longitude", "population"):
            x[c] = x[c].replace(0, np.nan)
        x["gps_height"] = x.gps_height.mask(x.gps_height <= 0)
        x["latitude"] = x.latitude.mask(x.latitude.abs() < .001)
        for c in ("construction_year", "population", "gps_height"):
            flag = c + "_missing"
            # EDA may already have imputed the original value.
            if flag in x:
                x[c] = x[c].mask(pd.to_numeric(x[flag], errors="coerce").eq(1))
            x[flag] = x[c].isna().astype(float)
        x["amount_tsh_zero"] = x.amount_tsh.eq(0).astype(float)
        x["date_recorded"] = pd.to_datetime(x.date_recorded, errors="coerce")
        for c in x.columns.difference(MEASURES + FLAGS + ["date_recorded"]):
            s = x[c].astype("string").str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
            if c in ("region_code", "district_code"):
                s = s.str.replace(r"\.0$", "", regex=True)
            if c in ("installer", "funder"):
                s = s.replace(ALIASES)
            x[c] = s.mask(s.isin(["unknown", "", "none", "0", "zero"]))
        get_logger().info("Cleaned %s -> %s; dropped %s", rows.shape if hasattr(rows, "shape")
                          else len(rows), x.shape, dropped.tolist())
        return x

    @staticmethod
    @logged_step
    def add_features(frame, learned):
        x = frame.copy()
        x[MEASURES] = x[MEASURES].clip(learned.bounds_.iloc[0], learned.bounds_.iloc[1], axis=1)
        date = x.pop("date_recorded").dt
        x["recorded_year"] = date.year.astype(float)
        x["recorded_month"] = date.month.astype(float)
        x["recorded_day_of_week"] = date.dayofweek.astype(float)
        x["pump_age"] = x.recorded_year - x.construction_year
        lat, lon = [x.region.map(learned.centers_[c]).fillna(learned.center_[c])
                    for c in ("latitude", "longitude")]
        # Local equirectangular distance in kilometres.
        x["region_distance_km"] = 111.195 * np.hypot(
            x.latitude - lat, (x.longitude - lon) * np.cos(np.radians((x.latitude + lat) / 2))
        )
        for c in ("population", "amount_tsh"):
            x["log_" + c] = np.log1p(x[c].clip(lower=0))
        return x

    @logged_step
    def get_data_transformer_object(self):
        if self.config.encoding == "frequency":
            encoder = FrequencyEncoder()
        elif self.config.encoding == "ordinal":
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        else:
            raise ValueError("encoding must be frequency or ordinal")
        numeric = make_pipeline(SimpleImputer(strategy=cfg.NUMERIC_IMPUTATION,
                                              keep_empty_features=True), StandardScaler())
        columns = ColumnTransformer([
            ("numeric", numeric, numeric_columns),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), low_cardinality),
            ("high", encoder, high_cardinality),
        ])
        return Pipeline([
            ("clean", FunctionTransformer(DataTransformation.clean_data)),
            ("features", PumpFeatures(self.config.rare_limit)),
            ("columns", columns),
        ])

    @logged_step
    def initiate_data_transformation(self) -> DataTransformationArtifact:
        if not self.validation.validation_status:
            raise ValueError("Transformation requires successful validation")
        train = self.read_data(self.validation.valid_train_file_path)
        test = self.read_data(self.validation.valid_test_file_path)
        pipe = self.get_data_transformer_object()
        train_labels = train.pop(cfg.TARGET_COLUMN)
        labels = LabelEncoder().fit(train_labels)
        if dict(zip(labels.classes_, labels.transform(labels.classes_))) != cfg.CLASS_MAPPING:
            raise ValueError("Unexpected target mapping")
        pipe.label_encoder_ = labels
        # Re-read neither labels nor features during inference.
        y_train = labels.transform(train_labels)
        y_test = labels.transform(test.pop(cfg.TARGET_COLUMN))
        x_train = pipe.fit_transform(train)
        x_test = pipe.transform(test)
        names = pipe.named_steps["columns"].get_feature_names_out().tolist()
        logger = get_logger()
        logger.info("Encoded train=%s test=%s features=%d train counts=%s",
                    x_train.shape, x_test.shape, len(names), np.bincount(y_train))
        if self.config.use_smote:
            neighbors = min(5, int(np.bincount(y_train).min()) - 1)
            if neighbors < 1:
                raise ValueError("SMOTE needs at least two observations per class")
            x_train, y_train = SMOTE(random_state=cfg.RANDOM_SEED, k_neighbors=neighbors).fit_resample(
                x_train, y_train
            )
        c = self.config
        arrays = [(c.transformed_train_file_path, x_train, y_train),
                  (c.transformed_test_file_path, x_test, y_test)]
        for path, features, target in arrays:
            if features.shape[1] != len(names) or not np.isfinite(features).all():
                raise ValueError(f"Invalid transformed features for {path}")
        for path, features, target in arrays:
            array = np.column_stack([features, target])
            save_numpy_array_data(path, array)
            logger.info("Saved %s shape=%s class counts=%s", path, array.shape, np.bincount(target))
        save_object(c.transformed_object_file_path, pipe)
        c.feature_names_file_path.write_text(json.dumps(names, indent=2), encoding="utf-8")
        return DataTransformationArtifact(c.transformed_object_file_path,
                                          c.transformed_train_file_path,
                                          c.transformed_test_file_path)
