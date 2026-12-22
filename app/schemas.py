from datetime import date
from pydantic import BaseModel, ConfigDict, Field, field_validator
from waterpump.constant.serving import MAX_RECORDS


class PumpRecord(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="ignore")
    id: int | None = None
    amount_tsh: float | None = None
    date_recorded: date | None = None
    funder: str | None = None
    gps_height: int | None = None
    installer: str | None = None
    longitude: float | None = None
    latitude: float | None = None
    num_private: int | None = None
    basin: str | None = None
    region: str | None = None
    region_code: int | None = None
    district_code: int | None = None
    lga: str | None = None
    ward: str | None = None
    population: int | None = None
    public_meeting: bool | None = None
    scheme_management: str | None = None
    permit: bool | None = None
    construction_year: int | None = None
    extraction_type: str | None = None
    management: str | None = None
    payment: str | None = None
    water_quality: str | None = None
    quantity: str | None = None
    source: str | None = None
    waterpoint_type: str | None = None

    @field_validator("date_recorded", mode="before")
    @classmethod
    def parse_date(cls, value):
        return date.fromisoformat(value) if isinstance(value, str) else value


class PredictionResponse(BaseModel):
    request_id: str
    id: int | None = None
    prediction: str
    probabilities: dict[str, float]
    model_version: str


class BatchRequest(BaseModel):
    records: list[PumpRecord] = Field(min_length=1, max_length=MAX_RECORDS)


class BatchPredictionResponse(BaseModel):
    results: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_name: str
    model_version: str


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    training_date: str
    training_date_source: str | None = None
    validation_macro_f1: float = Field(ge=0, le=1)
    features: list[str] = Field(min_length=1)
    classes: list[str]
    classification_report: dict | None = None
    confusion_matrix: list[list[int]] | None = None
    top_features: list[str] | None = None


class ErrorResponse(BaseModel):
    request_id: str
    error: str
    message: str


class ExplainResponse(BaseModel):
    request_id: str
    prediction: str
    contributions: dict[str, float]
