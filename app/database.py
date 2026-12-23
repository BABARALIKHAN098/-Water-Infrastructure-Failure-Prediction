from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, ForeignKey, Index,
                        Integer, String, create_engine, event)
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, sessionmaker


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    email = Column(String(320), unique=True, index=True, nullable=False)
    full_name = Column(String(100), nullable=False)
    password_hash = Column(String)
    auth_provider = Column(String, default="email", nullable=False)
    google_sub = Column(String, unique=True)
    avatar_url = Column(String)
    role = Column(String, default="user", nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=now, nullable=False)
    last_login_at = Column(DateTime)


class Login(Base):
    __tablename__ = "sessions"
    id = Column(Integer, primary_key=True)
    user_id = Column(ForeignKey("users.id"), nullable=False, index=True)
    token_hash = Column(String(64), unique=True, nullable=False)
    created_at = Column(DateTime, default=now, nullable=False)
    expires_at = Column(DateTime, nullable=False, index=True)
    revoked_at = Column(DateTime)
    last_seen_at = Column(DateTime, default=now)


class Attempt(Base):
    __tablename__ = "auth_attempts"
    id = Column(Integer, primary_key=True)
    bucket = Column(String, nullable=False, index=True)
    created_at = Column(DateTime, default=now, index=True)


class Owned:
    id = Column(Integer, primary_key=True)
    user_id = Column(ForeignKey("users.id"), nullable=False)
    visitor = Column(String(64), nullable=False, default="")
    created_at = Column(DateTime, default=now, nullable=False)


class Job(Owned, Base):
    __tablename__ = "batch_jobs"
    __table_args__ = (Index("ix_jobs_owner_date", "user_id", "created_at"),)
    file_name = Column(String, nullable=False)
    row_count = Column(Integer, nullable=False)
    status = Column(String, default="processing", nullable=False)
    output_path = Column(String)
    completed_at = Column(DateTime)
    error_message = Column(String)


class Prediction(Owned, Base):
    __tablename__ = "predictions"
    __table_args__ = (Index("ix_predictions_owner_date", "user_id", "created_at"),)
    batch_job_id = Column(ForeignKey("batch_jobs.id"), index=True)
    request_id = Column(String, nullable=False, index=True)
    input_json = Column(JSON, nullable=False)
    predicted_label = Column(String, nullable=False, index=True)
    prob_functional = Column(Float, nullable=False)
    prob_needs_repair = Column(Float, nullable=False)
    prob_non_functional = Column(Float, nullable=False)
    model_version = Column(String, nullable=False)
    source = Column(String, nullable=False)
    latency_ms = Column(Float, nullable=False)

    @property
    def probabilities(self):
        return [self.prob_functional, self.prob_needs_repair, self.prob_non_functional]


def connect(url):
    parsed = make_url(url)
    sqlite = parsed.get_backend_name() == "sqlite"
    if sqlite and parsed.database:
        Path(parsed.database).parent.mkdir(exist_ok=True, parents=True)
    engine = create_engine(parsed, hide_parameters=True, pool_pre_ping=True,
                           connect_args={"check_same_thread": False, "timeout": 30} if sqlite else {})
    if sqlite:
        @event.listens_for(engine, "connect")
        def enable_keys(connection, _):
            connection.execute("PRAGMA busy_timeout=30000")
            connection.execute("PRAGMA journal_mode=WAL").fetchone()
            connection.execute("PRAGMA foreign_keys=ON")
    return engine


def sessions(engine):
    return sessionmaker(engine, expire_on_commit=False)
