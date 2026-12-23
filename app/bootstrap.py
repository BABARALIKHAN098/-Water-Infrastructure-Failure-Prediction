"""One-time container initialization before starting Uvicorn workers."""
import json
from types import SimpleNamespace

from alembic import command
from alembic.config import Config

from app.database import connect, sessions
from app.security import seed
from app.settings import Settings
from waterpump.model_versions import validate_versions


def initialize():
    settings = Settings()
    if len(settings.session_secret.get_secret_value().strip()) < 32:
        raise RuntimeError("Set SESSION_SECRET to at least 32 random characters")
    if not settings.api_key.get_secret_value().strip():
        raise RuntimeError("Set API_KEY")
    if settings.demo_enabled and not settings.demo_password.get_secret_value().strip():
        raise RuntimeError("Set DEMO_PASSWORD or disable DEMO_ENABLED")
    if bool(settings.google_client_id) != bool(settings.google_client_secret.get_secret_value()):
        raise RuntimeError("Provide both Google OAuth credentials or neither")
    validate_versions(json.loads((settings.model_dir / "metadata.json").read_text()))
    for directory in (settings.prediction_output_dir, settings.prediction_log_dir):
        directory.mkdir(parents=True, exist_ok=True)
    command.upgrade(Config("alembic.ini"), "head")
    engine = connect(settings.database_url)
    try:
        seed(SimpleNamespace(settings=settings, db=sessions(engine)))
    finally:
        engine.dispose()


if __name__ == "__main__":
    initialize()
