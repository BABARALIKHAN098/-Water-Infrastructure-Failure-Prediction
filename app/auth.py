from datetime import timedelta

from authlib.integrations.starlette_client import OAuth
from authlib.integrations.base_client.errors import OAuthError
from fastapi import APIRouter, Depends, HTTPException, Request
from httpx import HTTPError
from pydantic import BaseModel, EmailStr, Field, ValidationError
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from starlette.concurrency import run_in_threadpool

from app.database import Attempt, Login, User, now
from app.security import DEMO, SERVICE, csrf, digest, identify, passwords, revoke, sign_in
from app.views import member, page, redirect

router = APIRouter(include_in_schema=False)


class Registration(BaseModel):
    full_name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(min_length=10, max_length=256)


def google_client(settings):
    if settings.google_enabled:
        return OAuth().register("google", client_id=settings.google_client_id,
                                client_secret=settings.google_client_secret.get_secret_value(),
                                server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
                                client_kwargs={"scope": "openid email profile"})


def limit(request, db):
    # A shared rolling window also covers requests handled by other workers.
    bucket = digest(request.url.path + ":" + request.client.host)
    cutoff = now() - timedelta(minutes=1)
    db.execute(delete(Attempt).where(Attempt.created_at <= cutoff))
    count = db.scalar(select(func.count()).select_from(Attempt).where(Attempt.bucket == bucket))
    if count >= request.app.state.settings.auth_attempts_per_minute:
        raise HTTPException(429, "Too many attempts. Please wait a minute.")
    db.add(Attempt(bucket=bucket))
    db.commit()


async def checked(request: Request):
    form = await request.form()
    csrf(request, form.get("csrf"))
    return {k: v for k, v in form.items() if isinstance(v, str)}


@router.get("/")
def landing(request: Request):
    identify(request)
    return page(request, "index")


@router.get("/login")
@router.get("/signup")
def account(request: Request):
    return redirect("/dashboard") if identify(request) else page(request, "auth")


@router.post("/signup")
@router.post("/login")
@router.post("/demo")
def authenticate(request: Request, form=Depends(checked)):
    state = request.app.state
    email = form.get("email", "").strip().lower()
    password = form.get("password", "")
    with state.db() as db:
        limit(request, db)
        if request.url.path == "/demo":
            if not state.settings.demo_enabled:
                raise HTTPException(404)
            user = db.scalar(select(User).filter_by(email=DEMO, role="demo", is_active=True))
            if not user:
                raise HTTPException(403, "Demo unavailable")
        elif request.url.path == "/signup":
            try:
                data = Registration(full_name=form.get("full_name", "").strip(), email=email, password=password)
            except ValidationError as exc:
                first = exc.errors()[0]
                message = first["loc"][0].replace("_", " ").title() + ": " + first["msg"]
                return page(request, "auth", 422, error=message)
            if password != form.get("confirm_password"):
                return page(request, "auth", 422, error="Passwords do not match.")
            email = str(data.email).lower()
            if email in (DEMO, SERVICE):
                return page(request, "auth", 409, error="This email is unavailable.")
            user = User(full_name=data.full_name, email=email, password_hash=passwords.hash(password))
            db.add(user)
            try:
                db.flush()
            except IntegrityError:
                return page(request, "auth", 409, error="This email is already registered.")
        else:
            user = db.scalar(select(User).filter_by(email=email, is_active=True))
            valid = passwords.verify(password, user.password_hash if user and user.password_hash else state.dummy)
            if not user or user.role in ("demo", "service") or not user.password_hash or not valid:
                return page(request, "auth", 401, error="Invalid email or password.")
        sign_in(request, db, user, "remember" in form)
    return redirect("/dashboard")


@router.post("/logout")
def logout(request: Request, form=Depends(checked)):
    with request.app.state.db.begin() as db:
        revoke(request, db)
    return redirect("/")


@router.get("/auth/google")
async def google(request: Request):
    client = request.app.state.google
    if client is None:
        raise HTTPException(503, "Google sign-in is not configured.")
    return await client.authorize_redirect(request, request.app.state.settings.google_redirect_uri)


def google_login(request, claims):
    email = str(claims.get("email", "")).strip().lower()
    subject = claims.get("sub")
    if not subject or claims.get("email_verified") is not True or not email or email in (DEMO, SERVICE):
        raise HTTPException(403, "A verified Google account is required.")
    with request.app.state.db() as db:
        user = db.scalar(select(User).filter_by(google_sub=subject))
        if not user:
            user = db.scalar(select(User).filter_by(email=email))
            if not user:
                user = User(email=email, full_name=(claims.get("name") or email)[:100], is_active=True, role="user")
                db.add(user)
            if user.google_sub:
                raise HTTPException(403, "Google account conflict.")
            user.google_sub = subject
            user.avatar_url = claims.get("picture")
            user.auth_provider = "linked" if user.password_hash else "google"
        if not user.is_active or user.role in ("demo", "service"):
            raise HTTPException(403, "Account unavailable.")
        db.flush()
        sign_in(request, db, user)
    return redirect("/dashboard")


@router.get("/auth/google/callback")
async def callback(request: Request):
    client = request.app.state.google
    if client is None:
        raise HTTPException(503, "Google sign-in is not configured.")
    try:
        token = await client.authorize_access_token(request)
        return await run_in_threadpool(google_login, request, token.get("userinfo", {}))
    except (OAuthError, HTTPError, ValueError, IntegrityError):
        return page(request, "auth", 400, error="Google sign-in failed. Please try again.")


@router.get("/profile", dependencies=[Depends(member)])
def profile(request: Request):
    return page(request, "profile")


@router.post("/profile", dependencies=[Depends(member)])
@router.post("/profile/password", dependencies=[Depends(member)])
@router.post("/profile/logout-all", dependencies=[Depends(member)])
def update_profile(request: Request, form=Depends(checked)):
    if request.state.user.role == "demo":
        raise HTTPException(403, "Demo profiles cannot be changed.")
    with request.app.state.db.begin() as db:
        user = db.get(User, request.state.user.id)
        if request.url.path == "/profile":
            name = form.get("full_name", "").strip()
            if not 1 <= len(name) <= 100:
                return page(request, "profile", 422, error="Enter a name of up to 100 characters.")
            user.full_name = name
            return redirect("/profile?saved=1")
        if request.url.path.endswith("/password"):
            password = form.get("password", "")
            if not user.password_hash or not passwords.verify(form.get("current_password", ""), user.password_hash):
                return page(request, "profile", 403, error="Check your current password.")
            if not 10 <= len(password) <= 256 or password != form.get("confirm_password"):
                return page(request, "profile", 422, error="Use matching passwords of 10–256 characters.")
            user.password_hash = passwords.hash(password)
        db.execute(update(Login).where(Login.user_id == user.id).values(revoked_at=now()))
        request.session.clear()
    return redirect("/login")
