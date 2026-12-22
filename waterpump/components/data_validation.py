import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_string_dtype
from scipy.stats import chi2_contingency, ks_2samp

from waterpump.constant import training_pipeline as cfg
from waterpump.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from waterpump.entity.config_entity import DataValidationConfig
from waterpump.logging import get_logger
from waterpump.utils.main_utils.utils import logged_step, read_yaml_file, write_yaml_file


def result(check, passed, details, advisory=False):
    logger = get_logger()
    log = logger.info if passed else (logger.warning if advisory else logger.error)
    log("%s %s: %s", check, "passed" if passed else "failed", details)
    return bool(passed)


class DataValidation:
    @logged_step
    def __init__(self, ingestion: DataIngestionArtifact, config: DataValidationConfig):
        self.ingestion = ingestion
        self.config = config
        self.schema = read_yaml_file(config.schema_file_path)
        self.target = self.schema["target_column"]
        self.expected = set(self.schema["columns"]) | {self.target}

    @staticmethod
    @logged_step
    def read_data(file_path):
        frame = pd.read_csv(file_path, low_memory=False)
        get_logger().info("Read %s: %d rows, %d columns", file_path, *frame.shape)
        return frame

    @logged_step
    def validate_number_of_columns(self, frame):
        return result("Column count", len(frame.columns) == len(self.expected),
                      f"actual={len(frame.columns)}, expected={len(self.expected)}")

    @logged_step
    def validate_column_names(self, frame):
        missing = sorted(self.expected.difference(frame.columns))
        extra = sorted(set(frame.columns) - self.expected)
        return result("Column names", not missing and not extra,
                      f"missing={missing}, extra={extra}")

    @logged_step
    def validate_dtypes(self, frame):
        errors = {}
        for col in self.expected.intersection(frame.columns):
            s = frame[col]
            if col in self.schema["date_columns"]:
                valid = pd.to_datetime(s.dropna(), format="%Y-%m-%d", errors="coerce").notna().all()
            elif col in self.schema["integer_categories"]:
                valid = pd.to_numeric(s.dropna(), errors="coerce").mod(1).eq(0).all()
            elif col in self.schema["numeric_columns"]:
                valid = is_numeric_dtype(s) and not is_bool_dtype(s)
                if valid and self.schema["columns"][col] == "int8":
                    valid = s.dropna().isin([0, 1]).all()
            else:
                valid = (is_string_dtype(s.dropna()) or s.isna().all() or
                         (col in ("public_meeting", "permit") and
                          s.dropna().isin([True, False]).all()))
            if not valid:
                errors[col] = str(s.dtype)
        return result("Dtypes", not errors, f"{len(errors)} invalid: {errors}")

    @logged_step
    def check_target_classes(self, frame, training=True):
        if self.target not in frame:
            return result("Target classes", False, f"missing {self.target}")
        labels = frame[self.target]
        actual = set(labels.dropna())
        expected = set(self.schema["target_classes"])
        valid = actual == expected if training else bool(actual) and actual <= expected
        return result("Target classes", valid and not labels.isna().any(),
                      labels.value_counts(dropna=False).to_dict())

    @logged_step
    def drop_duplicate_ids(self, train, test):
        seen = set()
        for name, frame in (("train", train), ("test", test)):
            if cfg.ID_COLUMN not in frame:
                result(f"{name} duplicate IDs", True, "ID absent from cleaned schema, skipped")
                continue
            ids = frame[cfg.ID_COLUMN]
            repeated = ids.notna() & (ids.duplicated() | ids.isin(seen))
            seen.update(ids.dropna())
            frame.drop(index=frame.index[repeated], inplace=True)
            result(f"{name} duplicate IDs", not repeated.any(), f"dropped={repeated.sum()}", True)

    @logged_step
    def check_missing_values(self, frame):
        shares = frame.isna().mean()
        over = shares[shares >= self.config.missing_limit].mul(100).round(2).to_dict()
        return result("Missing values", not over, f"percent at or above limit={over}", True)

    @logged_step
    def check_hidden_missing_values(self, frame):
        counts = {}
        for col in frame:
            if col in ("construction_year", "longitude", "population"):
                count = pd.to_numeric(frame[col], errors="coerce").eq(0).sum()
            elif is_string_dtype(frame[col].dropna()) and frame[col].notna().any():
                count = frame[col].str.strip().str.lower().isin(["unknown", "none", "", "0"]).sum()
            else:
                continue
            if count:
                counts[col] = int(count)
        return result("Hidden missing values", not counts, counts, True)

    @logged_step
    def check_value_ranges(self, frame):
        counts = {}
        for col, lo, hi in [("latitude", -12, 0), ("longitude", 29, 41),
                            ("population", 0, float("inf"))]:
            if col in frame:
                s = pd.to_numeric(frame[col], errors="coerce").dropna()
                counts[col] = int((~s.between(lo, hi)).sum())
        return result("Value ranges", not any(counts.values()), counts, True)

    @logged_step
    def check_class_balance(self, train, test):
        if self.target not in train or self.target not in test:
            return result("Class balance", False, "missing target", True)
        a, b = [df[self.target].value_counts(normalize=True) for df in (train, test)]
        gaps = a.sub(b, fill_value=0).abs()
        return result("Class balance", (gaps < cfg.CLASS_SHARE_LIMIT).all(),
                      f"percentage point gaps={gaps.mul(100).round(4).to_dict()}", True)

    @logged_step
    def detect_dataset_drift(self, train, test):
        columns = {}
        for col in [*self.schema["columns"], self.target]:
            numeric = col in self.schema["numeric_columns"]
            date = col in self.schema["date_columns"]
            method = "ks" if numeric or date else "chi_square"
            p = None
            if col in train and col in test:
                a, b = train[col].dropna(), test[col].dropna()
                if numeric:
                    a, b = (pd.to_numeric(x, errors="coerce") for x in (a, b))
                if date:
                    a, b = (pd.to_datetime(x, format="%Y-%m-%d", errors="coerce") for x in (a, b))
                if len(a) and len(b) and not a.isna().any() and not b.isna().any():
                    if method == "ks":
                        p = float(ks_2samp(a, b).pvalue)
                    else:
                        counts = pd.concat([a.value_counts(), b.value_counts()], axis=1).fillna(0)
                        p = float(chi2_contingency(counts.to_numpy()).pvalue)
            columns[col] = {"method": method, "p_value": p,
                            "drift_status": None if p is None else p < self.config.drift_threshold}
        drifted = [k for k, v in columns.items() if v["drift_status"]]
        skipped = [k for k, v in columns.items() if v["p_value"] is None]
        summary = {"threshold": self.config.drift_threshold, "drifted_count": len(drifted),
                   "drifted_columns": drifted, "skipped_columns": skipped}
        write_yaml_file(self.config.drift_report_file_path, {"columns": columns, "summary": summary})
        result("Drift", not drifted and not skipped, summary, True)
        return bool(drifted)

    @logged_step
    def initiate_data_validation(self) -> DataValidationArtifact:
        train = self.read_data(self.ingestion.trained_file_path)
        test = self.read_data(self.ingestion.test_file_path)
        # The EDA drops IDs. When supplied, keep them only for deduplication.
        optional_id = self.schema.get("optional_id")
        checks = []
        for check in (self.validate_number_of_columns, self.validate_column_names,
                      self.validate_dtypes):
            for name, frame in (("train", train), ("test", test)):
                get_logger().info("Checking %s", name)
                features = frame.drop(columns=[optional_id]) if optional_id in frame else frame
                checks.append(check(features))
        self.drop_duplicate_ids(train, test)
        for name, frame in (("train", train), ("test", test)):
            if optional_id in frame:
                frame.drop(columns=optional_id, inplace=True)
            get_logger().info("Checking %s (%d rows)", name, len(frame))
            checks.append(self.check_target_classes(frame, training=name == "train"))
            self.check_missing_values(frame)
            self.check_hidden_missing_values(frame)
            self.check_value_ranges(frame)
        self.check_class_balance(train, test)
        self.detect_dataset_drift(train, test)
        valid = all(checks)
        c = self.config
        paths = ((c.valid_train_file_path, c.valid_test_file_path) if valid else
                 (c.invalid_train_file_path, c.invalid_test_file_path))
        for frame, path in zip((train, test), paths):
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False)
            get_logger().info("Saved %d rows to %s", len(frame), path)
        get_logger().info("Validation status: %s", valid)
        return DataValidationArtifact(valid, c.valid_train_file_path, c.valid_test_file_path,
                                      c.invalid_train_file_path, c.invalid_test_file_path,
                                      c.drift_report_file_path)
