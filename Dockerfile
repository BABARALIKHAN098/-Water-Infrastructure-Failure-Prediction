FROM python:3.14.6-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus \
    DATABASE_URL=sqlite:////app/data/waterpump.db PREDICTION_LOG_DIR=/app/data/prediction_logs \
    PREDICTION_OUTPUT_DIR=/app/data/prediction_output APP_ENV=production
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser \
    && install -d -o appuser -g appuser /app/data /app/logs

COPY requirements-serve.txt .
RUN python -m pip install --only-binary=:all: -r requirements-serve.txt
COPY setup.py .
COPY waterpump/ waterpump/
RUN python -m pip install --no-deps .
COPY app/ app/
COPY templates/ templates/
COPY static/ static/
COPY migrations/ migrations/
COPY alembic.ini .
COPY final_model/ final_model/
COPY --chmod=755 scripts/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=30s --timeout=5s --retries=3 \
    CMD ["python", "-c", "import json,urllib.request; exit(json.load(urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4))['status'] != 'ok')"]
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
