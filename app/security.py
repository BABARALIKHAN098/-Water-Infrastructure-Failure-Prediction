from datetime import timedelta
from hashlib import sha256
from secrets import compare_digest, token_urlsafe

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from pwdlib import PasswordHash
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError

from app.database import Job, Login, Prediction, User, now

passwords = PasswordHash.recommended()
DEMO = "demo@waterpump.app"
SERVICE = "api@waterpump.invalid"


def digest(token):
    return sha256(token.encode()).hexdigest()


def seed(state):
    settings = state.settings
    for email, name, role in [(SERVICE, "API", "service"), (DEMO, "Demo User", "demo")]:
        if role == "demo" and not settings.demo_enabled:
            continue
        with state.db() as db:
            user = db.scalar(select(User).where(User.email == email))
            if user and user.role != role:
                raise RuntimeError("Reserved identity conflict")
            if not user:
                password = settings.demo_password.get_secret_value()
                if role == "demo" and not password:
                    raise RuntimeError("Configure DEMO_PASSWORD or disable DEMO_ENABLED")
                db.add(User(email=email, full_name=name, role=role, auth_provider=role,
                            password_hash=passwords.hash(password) if role == "demo" else None))
                try:
                    db.commit()
                except IntegrityError:
                    db.rollback()
                    if not db.scalar(select(User).filter_by(email=email, role=role)):
                        raise
    cleanup(state)


def cleanup(state):
    today = now().replace(hour=0, minute=0, second=0, microsecond=0)
    with state.db.begin() as db:
        demo = select(User.id).where(User.role == "demo")
        old = (Job.user_id.in_(demo), Job.created_at < today)
        files = db.scalars(select(Job.output_path).where(*old)).all()
        db.execute(delete(Prediction).where(Prediction.user_id.in_(demo),
                                           (Prediction.created_at < today) |
                                           Prediction.batch_job_id.in_(select(Job.id).where(*old))))
        db.execute(delete(Job).where(*old))
        db.execute(delete(Login).where(Login.expires_at <= now()))
    for name in files:
        if name and "/" not in name and "\\" not in name:
            (state.settings.prediction_output_dir / name).unlink(missing_ok=True)


def csrf(request, value):
    expected = request.session.get("csrf")
    if not expected or not isinstance(value, str) or not compare_digest(expected.encode(), value.encode()):
        raise HTTPException(403, "Refresh the page and try again.")


def revoke(request, db):
    token = request.session.get("token")
    if token:
        db.execute(update(Login).where(Login.token_hash == digest(token)).values(revoked_at=now()))
    request.session.clear()


def sign_in(request, db, user, remember=False):
    settings = request.app.state.settings
    revoke(request, db)
    token = token_urlsafe(32)
    days = settings.remember_me_days if remember else settings.session_expire_days
    db.add(Login(user_id=user.id, token_hash=digest(token), expires_at=now()+timedelta(days=days)))
    user.last_login_at = now()
    db.commit()
    request.session.update(token=token, csrf=token_urlsafe(32))


def identify(request):
    token = request.session.get("token")
    if not token:
        return None
    state = request.app.state
    with state.db() as db:
        pair = db.execute(select(User, Login).join(Login).where(
            Login.token_hash == digest(token), Login.revoked_at.is_(None),
            Login.expires_at > now(), User.is_active.is_(True))).first()
        if not pair:
            request.session.clear()
            return None
        user, login = pair
        if user.role == "demo" and not state.settings.demo_enabled:
            return None
        if login.last_seen_at < now()-timedelta(minutes=10):
            login.last_seen_at = now()
            db.commit()
        request.state.user = user
        request.state.visitor = digest("demo:" + token) if user.role == "demo" else ""
        return user


def authorize(request: Request, key: str | None = Security(APIKeyHeader(name="X-API-Key", auto_error=False))):
    state = request.app.state
    if key:
        expected = state.settings.api_key.get_secret_value()
        if expected and compare_digest(expected.encode(), key.encode()):
            with state.db() as db:
                request.state.user = db.scalar(select(User).filter_by(email=SERVICE, role="service", is_active=True))
                request.state.visitor = ""
                if request.state.user:
                    return
    elif identify(request):
        csrf(request, request.headers.get("X-CSRF-Token"))
        return
    raise HTTPException(401, "Sign in or provide a valid API key")
