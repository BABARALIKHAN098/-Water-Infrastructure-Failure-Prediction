import csv
import io
import re
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from app.database import Base, Job, Login, Prediction, User, connect, now
from app.main import create_app
from app.security import cleanup, passwords
from app.settings import Settings


@pytest.fixture(scope="module")
def web():
    root = Path("logs") / uuid4().hex
    url = f"sqlite:///{root.as_posix()}/web.db"
    engine = connect(url)
    Base.metadata.create_all(engine)
    engine.dispose()
    settings = Settings(database_url=url, session_secret=uuid4().hex, demo_enabled=True,
                        demo_password=uuid4().hex, google_client_id="", cookie_secure=False,
                        app_env="development", api_key="", max_csv_rows=3,
                        prediction_log_dir=root, prediction_output_dir=root)
    with TestClient(create_app(settings), follow_redirects=False) as client:
        yield client
    for path in root.iterdir():
        path.unlink()
    root.rmdir()


@pytest.fixture
def web_client(web):
    web.cookies.clear()
    web.headers.pop("X-CSRF-Token", None)
    with web.app.state.db.begin() as db:
        from app.database import Attempt
        db.query(Attempt).delete()
    return web


def csrf(client, path="/"):
    res = client.get(path)
    assert res.status_code == 200, res.text[:400]
    return re.search('name="csrf" content="([^"]+)"', res.text)[1]


def post(client, path, **data):
    return client.post(path, data={"csrf": csrf(client), **data})


def register(client, name):
    response = post(client, "/signup", full_name=name, email=name+"@example.org",
                    password="GoodPassword58", confirm_password="GoodPassword58")
    assert response.status_code == 303
    client.headers["X-CSRF-Token"] = csrf(client, "/dashboard")


def test_accounts(web_client):
    c = web_client
    register(c, "Mina")
    with c.app.state.db() as db:
        user = db.scalar(select(User).filter_by(email="mina@example.org"))
        assert user.password_hash.startswith("$argon2id") and passwords.verify("GoodPassword58", user.password_hash)
    old = c.cookies.get("waterpump_session")
    assert post(c, "/logout").status_code == 303
    c.cookies.set("waterpump_session", old, domain="testserver.local", path="/")
    assert c.get("/dashboard").status_code == 303
    assert post(c, "/signup", email="MINA@example.org", full_name="Mina", password="GoodPassword58",
                confirm_password="GoodPassword58").status_code == 409
    for email in ["mina@example.org", "absent@example.org"]:
        assert "Invalid email or password." in post(c, "/login", email=email, password="invalid").text
    assert post(c, "/login", email="mina@example.org", password="GoodPassword58", remember="on").status_code == 303
    with c.app.state.db() as db:
        assert db.scalar(select(Login).order_by(Login.id.desc())).expires_at > now()+timedelta(days=29)
    assert post(c, "/profile", full_name="Updated").status_code == 303
    assert "Updated" in c.get("/profile").text
    assert post(c, "/profile/logout-all").status_code == 303
    assert c.get("/profile").status_code == 303


def test_login_limit(web_client):
    for i in range(6):
        assert post(web_client, "/login", email="test@example.org", password="bad").status_code == (429 if i==5 else 401)


def test_public(web_client):
    assert 'name="full_name"' in web_client.get("/signup").text
    for path in ["/", "/login", "/signup"]:
        res = web_client.get(path)
        assert res.status_code == 200 and "frame-ancestors" in res.headers["content-security-policy"]
    assert web_client.get("/dashboard").headers["location"] == "/login"
    assert web_client.post("/predict", json={}).status_code == 401
    assert web_client.post("/demo").status_code == 403
    assert web_client.get("/missing", headers={"Accept":"text/html"}).status_code == 404


def test_demo(web_client):
    c = web_client
    assert post(c, "/demo").status_code == 303
    assert post(c, "/profile", full_name="Someone").status_code == 403
    assert c.post("/predict", json={"region":"Iringa"}).status_code == 403
    c.headers["X-CSRF-Token"] = csrf(c)
    pk = c.post("/predict", json={"region":"Iringa"}).headers["X-Prediction-ID"]
    assert c.get("/predictions/"+pk).is_success
    post(c, "/demo")
    assert c.get("/predictions/"+pk).status_code == 404
    with c.app.state.db.begin() as db:
        db.execute(update(Prediction).where(Prediction.id==int(pk)).values(created_at=now()-timedelta(days=2)))
    cleanup(c.app.state)
    with c.app.state.db() as db:
        assert db.get(Prediction, int(pk)) is None


def test_records(web_client):
    c = web_client
    register(c, "Ada")
    for path in ["/dashboard", "/profile", "/model", "/predict-page","/history","/batch","/batch/template"]:
        assert c.get(path).is_success, path
    pk = c.post("/predict", json={"id": 19, "region":"Iringa"}).headers["X-Prediction-ID"]
    assert c.get("/predictions/"+pk).is_success
    assert "Iringa" in c.get("/dashboard").text
    assert c.post("/predict/batch", json={"records":[{"population":10}]}).is_success
    res = c.post("/predict/csv", files={"file":("file.csv","id,region\n12,Alpha\n13,Beta")})
    job = res.headers["X-Batch-ID"]
    assert c.get("/batch/"+job+"/download").content == res.content
    assert c.get("/batch/"+job).is_success
    assert c.post("/predict/csv",files={"file":("x.csv","region\na\nb\nc\nd")}).status_code == 413
    assert len(list(csv.DictReader(io.StringIO(c.get("/history/export").text)))) == 4
    assert "Alpha" in c.get("/history?q=Alpha").text
    with c.app.state.db() as db:
        owner = db.get(Job, int(job)).user_id
        assert db.get(User, owner).email == "ada@example.org"
        assert db.get(Prediction, int(pk)).user_id == owner
    register(c, "Don")
    assert "Iringa" not in c.get("/history/export").text
    for path in ["/predictions/"+pk, "/batch/"+job, "/batch/"+job+"/download"]:
        assert c.get(path).status_code == 404


def test_google(web_client, monkeypatch):
    c = web_client
    claims = dict(email="google@example.org", sub="abc", email_verified=True, name="Liam")
    mock = AsyncMock()
    mock.authorize_access_token.return_value = {"userinfo": claims}
    monkeypatch.setitem(c.app.state._state, "google", mock)
    for _ in range(2):
        assert c.get("/auth/google/callback").status_code == 303
        assert claims["email"] in c.get("/profile").text
    claims["email_verified"] = False
    assert c.get("/auth/google/callback").status_code == 403


def test_password_and_expiration(web_client):
    c = web_client
    register(c, "Theo")
    assert post(c, "/profile/password", current_password="incorrect",
                password="NewPassword64", confirm_password="NewPassword64").status_code == 403
    assert post(c, "/profile/password", current_password="GoodPassword58",
                password="NewPassword64", confirm_password="NewPassword64").status_code == 303
    assert c.get("/profile").status_code == 303
    assert post(c, "/login", email="theo@example.org", password="NewPassword64").status_code == 303
    with c.app.state.db.begin() as db:
        login = db.scalar(select(Login).order_by(Login.id.desc()))
        login.expires_at = now() - timedelta(seconds=1)
    assert c.get("/dashboard").status_code == 303


def test_link_and_disable(web_client, monkeypatch):
    c = web_client
    register(c, "Lin")
    post(c, "/logout")
    mock = AsyncMock()
    mock.authorize_access_token.return_value = {"userinfo": {
        "email": "lin@example.org", "sub": "verified-lin", "email_verified": True}}
    monkeypatch.setitem(c.app.state._state, "google", mock)
    assert c.get("/auth/google/callback").status_code == 303
    with c.app.state.db() as db:
        assert db.scalar(select(User).filter_by(email="lin@example.org")).auth_provider == "linked"
    monkeypatch.setattr(c.app.state.settings, "demo_enabled", False)
    assert post(c, "/demo").status_code == 404


def test_invalid_registration(web_client):
    for name, password, confirm in [("", "StrongPassword", "StrongPassword"),
                                    ("Lee", "short", "short"), ("Lee", "StrongPassword", "wrong")]:
        assert post(web_client, "/signup", full_name=name, email="lee@example.org",
                    password=password, confirm_password=confirm).status_code == 422


def test_failed_job(web_client, monkeypatch):
    c = web_client
    register(c, "Drew")
    def fail(_):
        raise RuntimeError("private detail")
    monkeypatch.setattr(c.app.state.model, "predict_proba", fail)
    response = c.post("/predict/csv", files={"file": ("bad.csv", "id,region\n1,Iringa")})
    assert response.status_code == 500 and "private detail" not in response.text
    with c.app.state.db() as db:
        job = db.scalar(select(Job).order_by(Job.id.desc()))
        assert job.status == "failed"
        assert not db.scalar(select(Prediction).filter_by(batch_job_id=job.id))
