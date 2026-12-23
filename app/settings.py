from pathlib import Path
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from waterpump.constant.serving import MAX_RECORDS


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True, protected_namespaces=())
    model_dir: Path = Path("final_model")
    log_level: str = "INFO"
    max_batch_size: int = Field(MAX_RECORDS, ge=1, le=MAX_RECORDS)
    max_csv_size_mb: int = Field(10, ge=1)
    prediction_output_dir: Path = Path("prediction_output")
    prediction_log_dir: Path = Path("prediction_logs")
    allowed_origins: list[str] = ["http://localhost:8000"]
    api_key: SecretStr = SecretStr("")

    database_url: str = Field("sqlite:///./database/waterpump.db", repr=False)
    app_env: str = "development"
    session_secret: SecretStr = SecretStr("")
    session_expire_days: int = Field(7, ge=1)
    remember_me_days: int = Field(30, ge=1)
    cookie_secure: bool = Field(default_factory=lambda data: data["app_env"].lower() == "production")
    demo_enabled: bool = True
    demo_password: SecretStr = SecretStr("")
    google_client_id: str = ""
    google_client_secret: SecretStr = SecretStr("")
    google_redirect_uri: str = "http://localhost:8000/auth/google/callback"
    max_csv_rows: int = Field(20000, ge=1)
    auth_attempts_per_minute: int = Field(5, ge=1)

    @property
    def production(self):
        return self.app_env.lower() == "production"

    @property
    def google_enabled(self):
        return bool(self.google_client_id and self.google_client_secret.get_secret_value())
