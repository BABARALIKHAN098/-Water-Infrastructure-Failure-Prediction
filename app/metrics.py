import os
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest, multiprocess

registry = CollectorRegistry()
requests = Counter("waterpump_requests", "HTTP requests", ["route", "status"], registry=registry)
errors = Counter("waterpump_errors", "Failed requests", ["route"], registry=registry)
latency = Histogram("waterpump_request_duration_seconds", "Request duration", ["route"], registry=registry)
predictions = Counter("waterpump_predictions", "Pump predictions", ["class"], registry=registry)


def render():
    if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
        shared = CollectorRegistry()
        multiprocess.MultiProcessCollector(shared)
        return generate_latest(shared)
    return generate_latest(registry)
