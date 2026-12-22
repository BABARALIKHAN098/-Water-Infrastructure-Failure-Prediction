"""Backfill the historical notebook's MLflow metrics and settings, without model or data files."""
import argparse
import json
import math
import re
import sqlite3
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "pump-status"


def now():
    return int(time.time() * 1000)


class Tracking:
    def __init__(self):
        env = dotenv_values(ROOT / ".env")
        base = env["MLFLOW_TRACKING_URI"].rstrip("/")
        parsed = urlsplit(base)
        if (parsed.scheme != "https" or parsed.netloc != "dagshub.com"
                or not parsed.path.endswith(".mlflow") or parsed.query or parsed.fragment):
            raise ValueError("Expected a DagsHub repository tracking URI")
        self.url = base + "/api/2.0/mlflow/"
        self.session = requests.Session()
        self.session.auth = (env["MLFLOW_TRACKING_USERNAME"], env["MLFLOW_TRACKING_PASSWORD"])
        exp = self.api("experiments/get-by-name", experiment_name=EXPERIMENT)["experiment"]
        assert exp["name"] == EXPERIMENT and exp["lifecycle_stage"] == "active"
        self.experiment = str(exp["experiment_id"])

    def api(self, endpoint, **data):
        get = endpoint in ("experiments/get-by-name", "runs/get")
        for attempt in range(4):
            response = self.session.request(
                "GET" if get else "POST", self.url + endpoint,
                params=data if get else None, json=None if get else data,
                timeout=45, allow_redirects=False,
            )
            if response.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            if response.status_code != 200:
                code = response.json().get("error_code") if "json" in response.headers.get("Content-Type", "") else ""
                raise RuntimeError(f"{endpoint} HTTP {response.status_code} {code}")
            return response.json()
        raise RuntimeError("DagsHub rate limit reached. Resume by rerunning the script.")

    def existing(self):
        runs = {}
        query = dict(experiment_ids=[self.experiment], max_results=500)
        while True:
            page = self.api("runs/search", **query)
            for run in page.get("runs", []):
                tags = {item["key"]: item["value"] for item in run["data"].get("tags", [])}
                if "notebook_run_id" in tags:
                    runs[tags["notebook_run_id"]] = run["info"]
            if not page.get("next_page_token"):
                return runs
            query["page_token"] = page["next_page_token"]

    def upload(self, name, tags, params, metrics, info):
        if not info:
            info = self.api("runs/create", experiment_id=self.experiment, run_name=name,
                            start_time=now(), tags=[dict(key=k, value=v) for k, v in tags.items()])["run"]["info"]
        uid = info["run_id"]
        if info["status"] != "FINISHED":
            entries = [dict(key=k, value=str(v)) for k, v in params.items()]
            measures = [dict(key=k, value=float(v), timestamp=now(), step=0) for k, v in metrics.items()]
            for start in range(0, max(len(entries), len(measures)), 90):
                self.api("runs/log-batch", run_id=uid, params=entries[start:start+90],
                         metrics=measures[start:start+90])
            self.api("runs/update", run_id=uid, status="FINISHED", end_time=now())
        run = self.api("runs/get", run_id=uid)["run"]
        actual = {x["key"]: x["value"] for x in run["data"].get("metrics", [])}
        settings = {x["key"]: x["value"] for x in run["data"].get("params", [])}
        missing = [k for k, v in metrics.items() if k not in actual or not math.isclose(v, actual[k], abs_tol=1e-10)]
        missing += [k for k, v in params.items() if settings.get(k) != str(v)]
        if missing or run["info"]["status"] != "FINISHED":
            raise RuntimeError(f"{name}: mismatch in {missing[:5]}")
        return run["info"]


def sync(limit):
    db = sqlite3.connect((ROOT / "artifacts/mlflow.db").as_uri() + "?mode=ro", uri=True)
    report = json.loads((ROOT / "artifacts/metrics.json").read_text(encoding="utf8"))
    remote = Tracking()
    existing = remote.existing()
    print("Experiment", remote.experiment, "previous imports", len(existing))
    rows = db.execute("""SELECT run_uuid,runs.name,start_time FROM runs JOIN experiments USING(experiment_id)
                         WHERE status='FINISHED' AND experiments.name='pump-status'
                         ORDER BY runs.name LIKE '%trial%', runs.name LIKE 'Final %' DESC, start_time""").fetchall()
    total_metrics = total_params = 0
    for i, (source, name, timestamp) in enumerate(rows[:limit], 1):
        def values(table):
            return dict(db.execute(f"SELECT key,value FROM {table} WHERE run_uuid=?", (source,)))
        old = values("tags")
        tags = {"mlflow.runName": name, "notebook_run_id": source, "source": "notebooks/model.ipynb",
                "stage": "historical_notebook", "original_start_ms": str(timestamp),
                "role": old.get("role", "research")}
        if "mlflow.parentRunId" in old:
            tags["mlflow.parentRunId"] = existing[old["mlflow.parentRunId"]]["run_id"]
        metrics, params = values("latest_metrics"), values("params")
        detail = report["details"].get(name)
        if detail and source == detail["run"]:
            for fold, scores in enumerate(detail["cv"], 1):
                metrics.update({f"fold_{fold}_{k}": v for k, v in scores.items()})
        if name == "Final " + report["best_model"]:
            params.update(model=report["best_model"], refit_rows=report["refit_rows"])
            params.update(report["settings"])
            for label, scores in report["classification_report"].items():
                if isinstance(scores, dict):
                    metrics.update({f"{label}_{k}".replace(" ", "_"): v for k, v in scores.items()})
            for a, row in enumerate(report["confusion_matrix"]):
                for b, count in enumerate(row):
                    metrics[f"confusion_{a}_{b}"] = count
        params.update(seed=report["seed"], train_rows=report["train_rows"],
                      validation_rows=report["validation_rows"])
        if any(re.search(r"password|secret|token|https?://|[a-z]:[\\/]|@", str(v), re.I)
               for v in params.values()):
            raise ValueError("Unexpected private or path-like parameter")
        info = remote.upload(name, tags, params, metrics, existing.get(source))
        existing[source] = info
        total_metrics += len(metrics)
        total_params += len(params)
        print(i, name, info["run_id"], len(metrics), len(params), flush=True)
    print("Verified", total_metrics, "metric values and", total_params, "parameters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    sync(parser.parse_args().limit)
