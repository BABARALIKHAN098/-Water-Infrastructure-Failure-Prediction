# Waterpump API 1.0.0

Use Docker Desktop with Linux containers on x86-64. The notebook bundle uses Python 3.14.6.
Its pins come from the Anaconda notebook environment plus .model-deps, matching
notebooks/requirements-model.txt. CI and training also use Python 3.14.6. The API computes permutation contributions with NumPy.
SHAP is used for training reports only.

## Local configuration

Create .env.serve from .env.serve.example once. Keep it private and outside Git.
Generate distinct random SESSION_SECRET (at least 32 characters), DEMO_PASSWORD
and API_KEY values, for example with Python secrets.token_urlsafe(48) for each.
Set the other fields as follows.

```dotenv
APP_ENV=production
COOKIE_SECURE=false
ALLOWED_ORIGINS=["http://localhost:8000"]
LOG_LEVEL=INFO
DATABASE_URL=sqlite:////app/data/waterpump.db
PREDICTION_LOG_DIR=/app/data/prediction_logs
PREDICTION_OUTPUT_DIR=/app/data/prediction_output
GOOGLE_REDIRECT_URI=http://localhost:8000/auth/google/callback
```

Leave both Google credentials empty to disable Google login. To enable it, set
GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET and register the exact redirect URI
with Google. Behind HTTPS set COOKIE_SECURE=true, use the public HTTPS origin
and register its matching callback. Keep MLflow, DagsHub and AWS credentials out
of this file. Compose reads only serving settings for api.

## Run

```powershell
docker compose config --quiet
docker compose build --no-cache api
docker compose up -d
docker compose ps
docker compose logs -f api
```

On Windows, if BuildKit reports an invalid file request for a OneDrive reparse
point, use `python -m scripts.build_image --no-cache` from the project root.
This copies the serving context to a temporary directory outside OneDrive.
Start the resulting image with `docker compose up -d --no-build`.
For later builds omit --no-cache to reuse the dependency layer.

Open http://localhost:8000 and /docs. Check /health for the model version.
Use X-API-Key for /metrics and API requests. For subsequent edits run
`docker compose up -d --build`. Stop with `docker compose down`.
The named volume preserves users, prediction logs and CSV files across recreation.
Adding -v deletes that volume. Back up /app/data before changing database versions.

The entrypoint validates versions and secrets, initializes a fresh metrics directory,
migrates the database and seeds reserved identities once before launching one worker.
SQLite WAL and a 30-second busy timeout reduce contention. SQLite still serializes
writes. Move to PostgreSQL with a matching driver before scaling write traffic.

## Verify a release

From the root, create a clean Python 3.14.6 virtual environment with
requirements-serve.txt and pytest. With that environment active run

```powershell
python -m pytest tests/test_serving.py tests/test_api.py tests/test_web.py
python -m scripts.test_container
python -m scripts.check_image
docker image inspect waterpump-api:1.0.0 --format '{{.Size}}'
docker history waterpump-api:1.0.0
```

The container test creates a temporary test identity in the local database,
leaves its account in the volume and recreates api. Use a dedicated Compose
project for isolated testing. The scanner checks local secret values, common
credential markers and environment files across layers. Keep enough temporary
disk space for a saved image. Target at most 1.5 GB.

The original desktop parity fixture is in scripts/test_container.py. Refresh it
from the training environment whenever the model version changes. The browser test starts a disposable local server unless WEB_TEST_URL
points to a separate test instance.

## Local release checks

Use Python 3.14.6 in a clean checkout without Pump_Data. Install the test
dependencies and browser, then run each check in order. Stop on any failure.

```powershell
python -m pip install -r requirements-test.txt
python -m playwright install chromium
python -m pytest -q
docker build -t waterpump-api:local .
python -m scripts.test_container --local
```

For the last step, supply a private .env.serve with the settings above.
Keep port 8000 free and reserve the name waterpump-spec9 for testing.
The script creates and replaces that container using the named volume
waterpump-spec9-data. It leaves the replacement and its test account in
place for inspection. Stop and remove the test container before restarting
another service on port 8000.

For a model release, export in the training environment, review metadata and
update serving pins and the base Python version together. Build a new version
tag and rerun parity and layer checks before publishing.
