from time import perf_counter
from uuid import uuid4

from fastapi.responses import JSONResponse
from waterpump.logging import get_logger
from app import metrics
from app.schemas import ErrorResponse


def error(request, code, message):
    body = ErrorResponse(request_id=request.state.request_id, error={
        401: "Unauthorized", 413: "UploadTooLarge", 422: "ValidationError",
        500: "InternalError", 503: "ModelUnavailable"
    }.get(code, "RequestError"), message=message)
    return JSONResponse(body.model_dump(), status_code=code)


async def monitor(request, call_next):
    request.state.request_id = str(uuid4())
    request.state.start = perf_counter()
    logger = get_logger()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Request %s failed", request.state.request_id)
        if "text/html" in request.headers.get("accept", ""):
            from app.views import page
            response = page(request, "error", 500, code=500, message="Please try again later.")
        else:
            response = error(request, 500, "Request processing failed")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    if not request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    policy = "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'"
    if request.url.path in ("/docs", "/docs/oauth2-redirect", "/redoc"):
        policy += " https://cdn.jsdelivr.net; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net"
    response.headers["Content-Security-Policy"] = policy
    elapsed = perf_counter() - request.state.start
    route = getattr(request.scope.get("route"), "path", "other")
    status = response.status_code
    metrics.requests.labels(route, str(status)).inc()
    metrics.latency.labels(route).observe(elapsed)
    if status >= 400:
        metrics.errors.labels(route).inc()
    response.headers["X-Request-ID"] = request.state.request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed * 1000:.3f}"
    logger.info("%s %s %s %d %.2fms classes=%s", request.state.request_id, request.method,
                route, status, elapsed * 1000, getattr(request.state, "counts", {}))
    return response
