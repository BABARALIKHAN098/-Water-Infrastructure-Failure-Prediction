# WaterPump AI

WaterPump AI helps maintenance teams prioritize inspections of water points in Tanzania.
Enter a single field record or upload a CSV to estimate whether each pump is **functional**,
**needs repair**, or is **non functional**. Confirm the condition on site before scheduling repairs.

[Quick start](#quick-start) · [API](#prediction-api) · [Training](docs/training.md) · [Docker](docs/docker.md) · [EC2 deployment](docs/deployment.md)

![Prediction history showing a pump in Kigoma, status and date filters, and CSV export](project-ui-screenshot/Screenshot%202026-12-24%20174323.png)

## From field record to inspection

1. **Enter observations.** In **New prediction**, enter the location and available measurements. Leave unknown values blank. For multiple pumps, download the template from **Batch upload**.
2. **Review the estimate.** Compare all three probabilities and inspect the optional feature contributions. Decision weights can change the selected status without changing the probabilities.
3. **Plan follow-up.** Filter **History** by pump, region, status, source, or date. Export the matching records as a CSV or open a result for closer review.

![New prediction form with region, district, coordinates, elevation, and basin fields](project-ui-screenshot/Screenshot%202026-12-24%20174053.png)

**Reading a result.** In the sample assessment for pump #3525, the model assigns 43.4% to
functional and 36.7% to non functional. The gap is only 6.7 percentage points. Review the
field record before relying on the functional label.

[View the sample assessment](project-ui-screenshot/Screenshot%202026-12-24%20174254.png) · [Dashboard with demo data](docs/dashboard.png) · [Mobile dashboard](docs/dashboard-mobile.png)

## Quick start

Use **Python 3.14.6** in a fresh virtual environment. Run the following from the repository
root. The bundled model uses the inference libraries pinned in [requirements-serve.txt](requirements-serve.txt).
Experiment tracking credentials are optional for inference.

### 1. Install dependencies and generate credentials

```sh
python -m pip install -r requirements-serve.txt
python -c "import secrets; print(secrets.token_urlsafe(36)); print(secrets.token_urlsafe(36))"
```

If `.env` does not exist, copy [.env.example](.env.example) to `.env`.
Assign the first generated value to `SESSION_SECRET` (minimum 32 characters) and the
second to `DEMO_PASSWORD`. Keep both values private.

### 2. Apply migrations and start the app

```sh
python -m alembic upgrade head
python -m uvicorn app.main:app --reload --no-access-log
```

### 3. Run a sample prediction

Open [WaterPump AI](http://localhost:8000/) and select **Try the demo** or
[create an account](http://localhost:8000/signup). Choose **New prediction → Fill example → Predict status**.
Open **History** to verify that the prediction was saved. Use sample data only in demo mode.

<details>
<summary>Preview the workspace</summary>

[Landing page](project-ui-screenshot/Screenshot%202026-12-24%20173824.png) · [Account registration](project-ui-screenshot/Screenshot%202026-12-24%20173907.png) · [First sign-in](project-ui-screenshot/Screenshot%202026-12-24%20174008.png) · [Dashboard after one prediction](project-ui-screenshot/Screenshot%202026-12-24%20174359.png)

</details>

## Prediction API

Open [Swagger UI](http://localhost:8000/docs) to explore the request schemas.
For the shell examples, set `API_KEY` on the server before startup and export the same
value in the calling shell. A blank key disables API key access.

| Endpoint | Purpose |
| --- | --- |
| `POST /predict` | Return the request ID, optional pump ID, status, three probabilities, and model version. |
| `POST /predict/batch` | Return results in input order for up to 1,000 records by default. |
| `POST /predict/csv` | Append a `predicted` column to a UTF-8 CSV with headers. Default limits are 10 MiB and 20,000 rows. |
| `POST /explain` | Estimate the ten largest contributions to the selected class probability using 16 permutation SHAP paths and an all-missing baseline. |
| `GET /health` | Check service readiness. |
| `GET /model/info` | Inspect input fields and validation results. |

```sh
curl -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"id":1,"region":"Iringa","population":109,"date_recorded":"2011-03-14"}' \
  http://localhost:8000/predict
```

For JSON batches, send `{"records":[{"id":1,"population":200},{"id":2,"region":"Iringa"}]}`.
For CSV predictions, save a completed upload template as `pumps.csv` and run

```sh
curl -H "X-API-Key: $API_KEY" -F "file=@pumps.csv" \
  http://localhost:8000/predict/csv -o predictions.csv
```

API key requests use an isolated service identity. Browser prediction and explanation
requests require a signed-in session and an `X-CSRF-Token` matching the page's `csrf` meta tag.
Set `ALLOWED_ORIGINS` as a JSON array. Configure an upload limit at the reverse proxy
because multipart parsing precedes file validation.

### Diagnostics and monitoring

Invalid input returns 422, oversized files 413, unavailable models 503 and inference errors 500.
Use X-Request-ID to locate failures in logs/waterpump.log. X-Process-Time-Ms measures
time until response headers. Protect and periodically clean prediction_output and
prediction_logs, which contain raw records. JSONL logs rotate daily per worker in UTC.

Run `python -m pytest tests/test_api.py -q` for serving checks.
For production use `uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 --no-access-log`.
Set PROMETHEUS_MULTIPROC_DIR to a fresh empty writable directory before launching
multiple workers so GET /metrics aggregates their counters and latency histograms.


## Accounts and sessions

The app uses SQLAlchemy, Alembic, signed HttpOnly cookies and revocable database sessions.
Email addresses are normalized to lowercase. Passwords have a ten-character minimum and
are hashed with Argon2id. Sessions last seven days or thirty with Remember me.
A password change ends all active sessions. Login, registration and demo access each allow
five requests per address per minute by default. Configure trusted proxy addresses explicitly
when using a reverse proxy. Keep query strings and authentication data out of proxy logs.

The demo account is seeded at startup. Each visitor gets a separate history. At UTC midnight
previous demo records stop appearing. A ten-minute cleanup task removes expired records and
download files. Operational JSONL logs have separate retention, so use sample data only.
Set DEMO_ENABLED=false to turn off demo access. Use APP_ENV=production with HTTPS for
secure cookies. In production the metrics endpoint requires the configured API key.

### Google sign-in

Configure a web OAuth client, consent screen and test users in Google Cloud. Register
`http://localhost:8000/auth/google/callback` as the local redirect URI. Set GOOGLE_CLIENT_ID
and GOOGLE_CLIENT_SECRET in the environment and restart. Use localhost throughout the flow
so the callback receives the cookie. Set GOOGLE_REDIRECT_URI and register an exact HTTPS
callback when deploying. Use deployment secrets for credentials. Without these settings
Google sign-in stays disabled. A verified Google identity can link to a matching local account.

## Storage and deployment

The default DATABASE_URL is `sqlite:///./database/waterpump.db`. Run Alembic once before
starting workers. Persist the database directory and prediction_output on writable volumes.
Mount the trusted model bundle separately. The database, outputs, logs and .env are excluded
from the Docker build context. For PostgreSQL set DATABASE_URL to a SQLAlchemy psycopg URL
such as `postgresql+psycopg://user:password@host:5432/waterpump` and run migrations.
Move existing SQLite data separately if needed. Back up data before upgrading.

The Jinja pages share local CSS, JavaScript, Inter, Lucide and Chart.js. Third-party
licenses are in static/vendor. The browser needs no frontend development server.

## Model serving

The [bundled Voting model](final_model/metadata.json) (version `c3668f5e76e4`) achieved a validation macro F1 of **0.708**. This score summarizes performance across the three classes.

The service needs only trusted model files from MODEL_DIR (default `final_model`).
Each worker loads model.pkl, preprocessor.pkl, label_encoder.pkl and metadata.json
at startup. Startup failures identify missing files in the logs. Restart workers after
publishing a new bundle. The training pipeline publishes metadata with the trained model.
To reproduce the initial Voting release from the original notebook artifacts and datasets,
run `python -m scripts.export_notebook`. This replaces the active bundle after checking
the cleaned training rows and sample probabilities. Its version comes from the original
model file hash and its approximate training time comes from the file modification time.

## Tests

Install `python -m pip install -r requirements-test.txt` for the full suite. Run `python -m pytest tests -q` for API, account, data pipeline and training checks.
For browser coverage install `python -m pip install -r requirements-web-test.txt` and
`python -m playwright install chromium` or set WEB_BROWSER=msedge for installed Edge.
Start a separate local instance with a disposable DATABASE_URL, PREDICTION_LOG_DIR
and PREDICTION_OUTPUT_DIR, applying migrations to that database first. Enable demo mode.
Set WEB_TEST_URL to its base URL without a trailing slash, then run
`python -m pytest tests/test_ui.py -q`. This test creates a temporary user and demo
predictions. The Google callback tests use mocked identity claims.

## Automated EC2 deployment

See [EC2 deployment and recovery](docs/deployment.md) for setup, checks and rollback.
