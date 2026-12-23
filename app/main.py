import asyncio
from secrets import token_urlsafe
import csv
import io
import json
from itertools import batched
import os
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import ValidationError

from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.sessions import SessionMiddleware
from starlette.middleware.gzip import GZipMiddleware
from app import auth, records
from app.database import Job, connect, sessions, now
from app.security import cleanup, passwords, seed
from app.views import ROOT, page
from app import metrics
from app.middleware import error, monitor
from app.schemas import (BatchRequest, BatchPredictionResponse, ExplainResponse, HealthResponse,
                         ModelInfoResponse, PredictionResponse, PumpRecord)
from app.security import authorize
from app.settings import Settings
from waterpump.exception import WaterPumpException
from waterpump.logging import get_logger
from waterpump.pipeline.prediction_pipeline import PredictionPipeline

log_lock = Lock()


def ready(request: Request):
    state = request.app.state
    pipeline = getattr(state, "prediction_pipeline", None)
    if pipeline is None or getattr(state, "model", None) is None or pipeline.model is None:
        raise HTTPException(503, "The prediction model is unavailable")
    return pipeline


def record_predictions(request, records, results):
    settings = request.app.state.settings
    now = datetime.now(timezone.utc)
    path = settings.prediction_log_dir / f"predictions-{now:%Y-%m-%d}-{os.getpid()}.jsonl"
    elapsed = (perf_counter() - request.state.start) * 1000
    with log_lock, path.open("a", encoding="utf8") as stream:
        for record, result in zip(records, results, strict=True):
            stream.write(json.dumps(dict(timestamp=now.isoformat(), input=record,
                                         latency_ms=elapsed, **result.model_dump())) + "\n")
            metrics.predictions.labels(result.prediction).inc()
            request.state.counts[result.prediction] += 1


def infer(request, pumps):
    pipeline = ready(request)
    records = [pump.model_dump(mode="json") for pump in pumps]
    outputs = pipeline.predict(records)
    results = [PredictionResponse(request_id=request.state.request_id, id=pump.id, prediction=label,
                                  probabilities=probs, model_version=pipeline.metadata["model_version"])
               for pump, (label, probs) in zip(pumps, outputs, strict=True)]
    if not hasattr(request.state, "counts"):
        request.state.counts = Counter()
    record_predictions(request, records, results)
    return results


@asynccontextmanager
async def lifespan(app):
    state = app.state
    settings = state.settings
    get_logger().setLevel(settings.log_level.upper())
    pipeline = PredictionPipeline(settings.model_dir)
    info = ModelInfoResponse.model_validate(pipeline.metadata)
    if set(info.features) - (PumpRecord.model_fields.keys() - {"id"}):
        raise ValueError("Unsupported features in metadata.json")
    pipeline.predict([{"region": "Iringa", "date_recorded": "2013-01-01"}])
    for directory in (settings.prediction_output_dir, settings.prediction_log_dir):
        directory.mkdir(parents=True, exist_ok=True)
    state.db_engine = connect(settings.database_url)
    state.db = sessions(state.db_engine)
    state.dummy = passwords.hash(token_urlsafe(32))
    state.google = auth.google_client(settings)
    try:
        if os.environ.get("WATERPUMP_SEEDED") != "1":
            seed(state)
    except Exception:
        state.db_engine.dispose()
        raise
    state.model = pipeline.model
    state.preprocessor = pipeline.preprocessor
    state.label_encoder = pipeline.label_encoder
    state.metadata = pipeline.metadata
    state.prediction_pipeline = pipeline

    async def expire():
        while True:
            await asyncio.sleep(600)
            try:
                await asyncio.to_thread(cleanup, state)
            except Exception:
                get_logger().exception("Session and demo cleanup failed")
    task = asyncio.create_task(expire())
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        state.db_engine.dispose()
        state.model = state.prediction_pipeline = state.preprocessor = state.label_encoder = None


def create_app(settings=None):
    settings = settings or Settings()
    api = FastAPI(title="Water Pump Prediction API", lifespan=lifespan)
    api.state.settings = settings
    secret = settings.session_secret.get_secret_value()
    if len(secret) < 32:
        raise RuntimeError("Set SESSION_SECRET to a random value of at least 32 characters")
    api.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    api.include_router(auth.router)
    api.include_router(records.router)
    api.add_middleware(GZipMiddleware, minimum_size=1024)
    api.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key", "X-CSRF-Token"])
    api.middleware("http")(monitor)
    api.add_middleware(SessionMiddleware, secret_key=secret, session_cookie="waterpump_session",
                       max_age=max(settings.session_expire_days, settings.remember_me_days)*86400,
                       same_site="lax", https_only=settings.cookie_secure)
    secured = [Depends(authorize)]

    @api.exception_handler(StarletteHTTPException)
    async def http_error(request, exc):
        if exc.status_code == 303:
            return Response(status_code=303, headers=exc.headers)
        if "text/html" in request.headers.get("accept", ""):
            return page(request, "error", exc.status_code, code=exc.status_code, message=exc.detail)
        return error(request, exc.status_code, exc.detail)

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        problem = exc.errors()[0]
        location = ".".join(map(str, problem["loc"]))
        return error(request, 422, f"{location}: {problem['msg']}")

    @api.exception_handler(WaterPumpException)
    async def failed(request, exc):
        get_logger().exception("Inference failed %s", request.state.request_id)
        return error(request, 500, "Model inference failed")

    @api.get("/health")
    def health(request: Request) -> HealthResponse:
        info = ready(request).metadata
        return HealthResponse(status="ok", model_name=info["model_name"], model_version=info["model_version"])

    @api.get("/model/info", response_model_exclude_none=True)
    def info(request: Request) -> ModelInfoResponse:
        return ModelInfoResponse.model_validate(ready(request).metadata)

    @api.get("/metrics")
    def monitoring(request: Request):
        if settings.production:
            authorize(request, request.headers.get("X-API-Key"))
            if request.state.user.role != "service":
                raise HTTPException(403, "Monitoring key required")
        return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @api.post("/predict", dependencies=secured)
    def predict(request: Request, record: PumpRecord, response: Response) -> PredictionResponse:
        result = infer(request, [record])
        with api.state.db.begin() as db:
            pk = records.persist(db, request, [record.model_dump(mode="json")], result, "form")
        response.headers["X-Prediction-ID"] = str(pk)
        return result[0]

    @api.post("/predict/batch", dependencies=secured)
    def batch(request: Request, body: BatchRequest) -> BatchPredictionResponse:
        if len(body.records) > settings.max_batch_size:
            raise HTTPException(422, "Batch exceeds configured limit")
        results = infer(request, body.records)
        with api.state.db.begin() as db:
            records.persist(db, request, [r.model_dump(mode="json") for r in body.records], results, "batch")
        return BatchPredictionResponse(results=results)

    @api.post("/predict/csv", dependencies=secured, response_class=FileResponse)
    def predict_csv(request: Request, file: UploadFile):
        limit = settings.max_csv_size_mb * 1024**2
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, "CSV exceeds configured size limit")
        try:
            reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
            fields = reader.fieldnames or []
            if (not set(fields).intersection(ready(request).features) or "predicted" in fields
                    or len(set(fields)) != len(fields)):
                raise HTTPException(422, "Invalid CSV header")
            def validate(row):
                if None in row or None in row.values():
                    raise HTTPException(422, f"Invalid CSV row {reader.line_num}")
                return PumpRecord.model_validate({k: v or None for k, v in row.items()}, strict=False)

            # Validate before inference so a bad last row leaves no partial predictions.
            count = 0
            for row in reader:
                validate(row)
                count += 1
                if count > settings.max_csv_rows:
                    raise HTTPException(413, "CSV exceeds the configured row limit")
            if not count:
                raise HTTPException(422, "Empty CSV")
        except ValidationError as exc:
            field = exc.errors()[0]["loc"][0]
            raise HTTPException(422, f"Invalid {field} on row {reader.line_num}") from exc
        except (UnicodeError, csv.Error) as exc:
            raise HTTPException(422, "Expected a UTF-8 CSV file") from exc
        path = settings.prediction_output_dir / f"predictions_{request.state.request_id}.csv"
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        with api.state.db.begin() as db:
            job = Job(**records.owner(request), file_name=Path(file.filename or "upload.csv").name[:255],
                      row_count=count)
            db.add(job)
        try:
            with api.state.db.begin() as db, path.open("x", newline="", encoding="utf8") as stream:
                writer = csv.writer(stream)
                writer.writerow([records.safe_cell(k) for k in fields] + ["predicted"])
                for rows in batched(reader, settings.max_batch_size):
                    pumps = [validate(row) for row in rows]
                    results = infer(request, pumps)
                    records.persist(db, request, [r.model_dump(mode="json") for r in pumps], results, "csv", job)
                    for row, result in zip(rows, results, strict=True):
                        writer.writerow([records.safe_cell(row[k]) for k in fields] + [result.prediction])
                db.add(job)
                job.status, job.completed_at, job.output_path = "completed", now(), path.name
        except Exception:
            path.unlink(missing_ok=True)
            with api.state.db.begin() as db:
                failed = db.get(Job, job.id)
                failed.status, failed.completed_at = "failed", now()
                failed.error_message = "Processing failed"
            raise
        return FileResponse(path, filename=path.name, media_type="text/csv", headers={"X-Batch-ID": str(job.id)})

    @api.post("/explain", dependencies=secured)
    def explain(request: Request, record: PumpRecord) -> ExplainResponse:
        label, values = ready(request).explain(record.model_dump(mode="json"))
        request.state.counts = {label: 1}
        return ExplainResponse(request_id=request.state.request_id, prediction=label, contributions=values)

    return api


app = create_app()
