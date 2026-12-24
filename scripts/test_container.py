"""Run against the local Compose service. Recreates api, preserving the volume."""
import csv
import io
import json
import sys
import re
import secrets
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from dotenv import dotenv_values

IMAGE = "waterpump-api:1.0.0"
URL = "http://127.0.0.1:8000"
ROW = {"region": "Iringa", "population": 109, "date_recorded": "2011-03-14"}


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def wait_ready():
    start = time.monotonic()
    while time.monotonic() - start < 120:
        try:
            if httpx.get(URL + "/health", timeout=2).json()["status"] == "ok":
                print(f"Ready after {time.monotonic()-start:.1f}s")
                return
        except (httpx.HTTPError, ValueError, KeyError):
            pass
        time.sleep(.4)
    raise AssertionError("Startup exceeded 120 seconds")


def reject(message, *args):
    proc = subprocess.run(["docker", "run", "--rm", "--env-file", ".env.serve",
                           *args, IMAGE], capture_output=True, text=True, timeout=40)
    assert proc.returncode and message in proc.stderr, message


def post(client, path, **data):
    csrf = re.search('name="csrf" content="([^"]+)"', client.get("/").text)[1]
    assert client.post(path, data=dict(data, csrf=csrf)).status_code == 303


LOCAL_NAME = "waterpump-spec9"
LOCAL_VOLUME = "waterpump-spec9-data"


def start_local():
    return docker("run", "-d", "--name", LOCAL_NAME, "--env-file", ".env.serve",
                  "-p", "127.0.0.1:8000:8000", "-v", LOCAL_VOLUME + ":/app/data",
                  "waterpump-api:local")


def check_logs():
    result = subprocess.run(["docker", "logs", LOCAL_NAME], capture_output=True, check=True)
    assert not re.search(rb"(?im)traceback|\b(error|critical|fatal)\b", result.stdout + result.stderr), (
        "Container errors detected. Raw logs withheld.")
    assert docker("inspect", "-f", "{{.RestartCount}}", LOCAL_NAME) == "0"


def run(local=False):
    global URL
    if local:
        URL = "http://localhost:8000"
        start_local()
        wait_ready()
        assert httpx.get(URL + "/health").json()["model_version"] == "c3668f5e76e4"

    # Desktop reference from the notebook Anaconda environment.
    label = "non functional"
    probs = {"functional": 0.4549809834808867,
             "functional needs repair": 0.08370236252395695,
             "non functional": 0.4613166539951563}
    if not local:
        reject("SESSION_SECRET", "-e", "SESSION_SECRET=")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "metadata.json"
            meta = json.loads(Path("final_model/metadata.json").read_text())
            meta["library_versions"]["numpy"] = "0"
            path.write_text(json.dumps(meta))
            reject("version mismatch for numpy", "-v", f"{path}:/app/final_model/metadata.json:ro")
    account = dict(email=secrets.token_hex(8)+"@example.org", password="A7"+secrets.token_hex(12))
    with httpx.Client(base_url=URL) as client:
        for page in ("/", "/login", "/signup", "/docs"):
            assert client.get(page).is_success
        post(client, "/demo")
        for page in ("/dashboard", "/predict-page", "/batch", "/history", "/model", "/profile"):
            assert client.get(page).is_success, page
    headers = {"X-API-Key": dotenv_values(".env.serve")["API_KEY"]}
    with httpx.Client(base_url=URL, headers=headers, timeout=20) as api:
        result = api.post("/predict", json=ROW).raise_for_status().json()
        assert result["model_version"] == "c3668f5e76e4"
        assert result["prediction"] == label
        assert result["probabilities"].keys() == probs.keys()
        assert all(abs(result["probabilities"][k]-v) < 1e-6 for k, v in probs.items())
        batch = api.post("/predict/batch", json={"records": [ROW, ROW]}).raise_for_status()
        assert len(batch.json()["results"]) == 2
        sample = Path("tests/fixtures/sample_input.csv").read_text()
        response = api.post("/predict/csv", files={"file": ("pumps.csv", sample, "text/csv")})
        predictions = list(csv.DictReader(io.StringIO(response.raise_for_status().text)))
        assert [row["id"] for row in predictions] == [row["id"] for row in csv.DictReader(io.StringIO(sample))]
        assert all(row["predicted"] in probs for row in predictions)
        assert api.post("/explain", json=ROW).is_success
    print("Demo login and prediction checks passed.")
    with httpx.Client(base_url=URL) as client:
        post(client, "/signup", full_name="Docker Test", confirm_password=account["password"], **account)
    if local:
        check_logs()
        docker("stop", LOCAL_NAME)
        docker("rm", LOCAL_NAME)
        start_local()
    else:
        docker("compose", "up", "-d", "--no-build", "--force-recreate", "api")
    wait_ready()
    with httpx.Client(base_url=URL) as client:
        post(client, "/login", **account)
        assert client.get("/dashboard").is_success
    execute = ("exec", LOCAL_NAME) if local else ("compose", "exec", "-T", "api")
    assert docker(*execute, "whoami") == "appuser"
    time.sleep(2)
    for _ in range(24):
        httpx.get(URL + "/health").raise_for_status()
    check = """
from pathlib import Path
import sqlite3
from prometheus_client import multiprocess
db = sqlite3.connect('/app/data/waterpump.db')
assert db.execute("select count(*) from users where role='demo'").fetchone() == (1,)
assert db.execute('pragma journal_mode').fetchone() == ('wal',)
assert any(Path('/app/data/prediction_output').glob('*.csv'))
assert any(Path('/app/data/prediction_logs').glob('*.jsonl'))
files = list(Path('/tmp/prometheus').glob('counter_*.db'))
def count(paths):
    return sum(s.value for metric in multiprocess.MultiProcessCollector.merge(paths, True)
               for s in metric.samples if s.name=='waterpump_requests_total' and s.labels['route']=='/health')
assert len(files)==1 and all(count([str(f)]) for f in files), files
print(count(list(map(str,files))))
"""
    count = float(docker(*execute, "python", "-c", check))
    metrics = httpx.get(URL + "/metrics", headers=headers).raise_for_status().text
    combined = float(re.search(r'waterpump_requests_total\{route="/health",status="200"\} (\S+)', metrics)[1])
    assert count <= combined <= count+1
    if local:
        for _ in range(45):
            if docker("inspect", "-f", "{{.State.Health.Status}}", LOCAL_NAME) == "healthy":
                break
            time.sleep(2)
        else:
            raise AssertionError("Docker health check did not pass")
        check_logs()
    print("Container checks passed, including single-worker metrics and prediction parity.")


if __name__ == "__main__":
    run(local="--local" in sys.argv)
