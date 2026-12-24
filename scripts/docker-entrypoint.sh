#!/bin/sh
set -eu
export PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus
mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
rm -f "$PROMETHEUS_MULTIPROC_DIR"/*.db
python -m app.bootstrap
export WATERPUMP_SEEDED=1
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
