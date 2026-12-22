import csv
import json
from pathlib import Path
import io
from datetime import date, timedelta
from time import perf_counter

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from sqlalchemy import func, insert, select, String

from app.database import Job, Prediction, now
from app.views import member, page
from waterpump.constant.serving import CLASSES

OPTIONS = json.loads(Path(__file__).with_name("options.json").read_text())
router = APIRouter(dependencies=[Depends(member)], include_in_schema=False)


def owner(request):
    return dict(user_id=request.state.user.id, visitor=request.state.visitor)


def owned(request, table=Prediction):
    query = select(table).filter_by(**owner(request))
    if request.state.visitor:
        query = query.where(table.created_at >= now().date())
    return query


def get_owned(db, request, table, pk):
    row = db.scalar(owned(request, table).where(table.id == pk))
    if row is None:
        raise HTTPException(404, "Record not found.")
    return row


def persist(db, request, records, results, source, job=None):
    elapsed = (perf_counter() - request.state.start)*1000
    rows = []
    for record, result in zip(records, results, strict=True):
        probs = result.probabilities
        rows.append(dict(**owner(request), request_id=result.request_id, input_json=record,
                         predicted_label=result.prediction, prob_functional=probs[CLASSES[0]],
                         prob_needs_repair=probs[CLASSES[1]], prob_non_functional=probs[CLASSES[2]],
                         model_version=result.model_version, source=source, latency_ms=elapsed,
                         batch_job_id=job.id if job else None))
    if source == "form":
        row = Prediction(**rows[0])
        db.add(row)
        db.flush()
        return row.id
    db.execute(insert(Prediction), rows)


def safe_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        try:
            float(value)
        except ValueError:
            return "'" + value
    return value


def counts(db, query):
    field = Prediction.predicted_label
    totals = dict(db.execute(query.with_only_columns(field, func.count()).group_by(field)).all())
    return [totals.get(c, 0) for c in CLASSES]


@router.get("/dashboard")
def dashboard(request: Request):
    with request.app.state.db() as db:
        query = owned(request)
        day = func.date(Prediction.created_at)
        days = [now().date()-timedelta(days=i) for i in reversed(range(14))]
        series = {str(k): v for k, v in db.execute(query.where(Prediction.created_at >= days[0])
                  .with_only_columns(day, func.count()).group_by(day))}
        return page(request, "dashboard", totals=counts(db, query),
                    labels=[d.strftime("%d %b") for d in days], activity=[series.get(str(d), 0) for d in days],
                    rows=db.scalars(query.order_by(Prediction.id.desc()).limit(10)).all())


@router.get("/predict-page")
def prediction_form(request: Request):
    return page(request, "predict", options=OPTIONS)


@router.get("/model")
def model(request: Request):
    return page(request, "model")


@router.get("/predictions/{pk}")
def detail(request: Request, pk: int):
    with request.app.state.db() as db:
        return page(request, "result", row=get_owned(db, request, Prediction, pk))


@router.get("/batch")
def batches(request: Request):
    with request.app.state.db() as db:
        return page(request, "batch", jobs=db.scalars(owned(request, Job).order_by(Job.id.desc()).limit(20)).all())


@router.get("/batch/template")
def template(request: Request):
    return Response(",".join(["id", *request.app.state.metadata["features"]])+"\n", media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=pump-template.csv"})


@router.get("/batch/{pk}/download")
def download(request: Request, pk: int):
    with request.app.state.db() as db:
        job = get_owned(db, request, Job, pk)
        if job.status != "completed" or not job.output_path:
            raise HTTPException(404, "No download is available.")
        root = request.app.state.settings.prediction_output_dir.resolve()
        path = (root / job.output_path).resolve()
        if path.parent != root or not path.is_file():
            raise HTTPException(404, "The output has expired.")
        return FileResponse(path, filename=path.name, media_type="text/csv")


def filtered(request):
    p = request.query_params
    query = owned(request)
    term = p.get("q", "").strip()[:120]
    if term:
        query = query.where(Prediction.input_json.cast(String).icontains(term, autoescape=True) |
                            Prediction.request_id.contains(term, autoescape=True))
    for key, col in (("status", Prediction.predicted_label), ("source", Prediction.source)):
        if p.get(key):
            query = query.where(col == p[key])
    try:
        if p.get("start"):
            query = query.where(Prediction.created_at >= date.fromisoformat(p["start"]))
        if p.get("end"):
            query = query.where(Prediction.created_at < date.fromisoformat(p["end"])+timedelta(days=1))
    except (ValueError, OverflowError):
        raise HTTPException(422, "Enter a valid date range.")
    order = {"old": Prediction.id.asc(), "class": Prediction.predicted_label}.get(p.get("sort"), Prediction.id.desc())
    return query.order_by(order, Prediction.id.desc())


@router.get("/history/export")
def export(request: Request):
    query = filtered(request)
    def stream():
        with request.app.state.db() as db:
            output = io.StringIO()
            writer = csv.writer(output)
            keys = ["id", *request.app.state.metadata["features"]]
            writer.writerow([*keys, "predicted", *CLASSES, "source", "date_utc", "version"])
            for row in db.scalars(query.execution_options(yield_per=250)):
                writer.writerow([*(safe_cell(row.input_json.get(k)) for k in keys), row.predicted_label,
                                 *row.probabilities, row.source, row.created_at, row.model_version])
                if output.tell() >= 16384:
                    yield output.getvalue()
                    output.seek(0)
                    output.truncate()
            yield output.getvalue()
    return StreamingResponse(stream(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=history.csv"})


@router.get("/history")
@router.get("/batch/{pk}")
def history(request: Request, pk: int | None = None, p: int = 1):
    with request.app.state.db() as db:
        job = get_owned(db, request, Job, pk) if pk is not None and request.url.path.startswith("/batch/") else None
        query = filtered(request)
        if job:
            query = query.where(Prediction.batch_job_id == pk).order_by(None).order_by(Prediction.id)
        totals = counts(db, query.order_by(None))
        pages = max(1, (sum(totals)+19)//20)
        current = max(1, min(p, pages))
        rows = db.scalars(query.offset((current-1)*20).limit(20)).all()
        return page(request, "history", rows=rows, totals=totals, job=job, pages=pages, current=current)
