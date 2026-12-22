from pathlib import Path
from secrets import token_urlsafe

from fastapi import HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from app.security import identify
from waterpump.constant.serving import CLASSES

ROOT = Path(__file__).resolve().parents[1]
templates = Jinja2Templates(directory=ROOT / "templates")
templates.env.globals.update(classes=CLASSES, statuses=["Functional", "Needs repair", "Non functional"])


def page(request, name, status=200, **values):
    settings = request.app.state.settings
    return templates.TemplateResponse(request=request, name=name+".html", status_code=status, context={
        "user": getattr(request.state, "user", None), "csrf": request.session.setdefault("csrf", token_urlsafe(32)),
        "settings": settings, "meta": request.app.state.metadata, **values})


def redirect(path):
    return RedirectResponse(path, status_code=303)


def member(request: Request):
    if not identify(request):
        raise HTTPException(303, headers={"Location": "/login"})
