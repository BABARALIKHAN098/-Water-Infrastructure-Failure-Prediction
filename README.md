# WaterPump AI

WaterPump AI estimates whether a Tanzanian water point is functional, needs repair
or is non functional. Use the results to prioritize inspections. Confirm conditions on site.

![Dashboard with demo predictions](docs/dashboard.png)

[Landing page](docs/landing.png) | [Mobile dashboard in dark mode](docs/dashboard-mobile.png)

## Start locally

Use Python 3.14.6 and `requirements-serve.txt` for the bundled model. See [Docker instructions](docs/docker.md). Use the same Python version with requirements-test.txt for the full test suite. Install the requirements from the repository root.
For a fresh checkout, copy `.env.example` to `.env` if the file does not already exist.
Generate two independent random values with `python -c "import secrets; print(secrets.token_urlsafe(36))"`
and set SESSION_SECRET and DEMO_PASSWORD privately. A session secret of at least 32 characters
is required. Keep secrets in the environment or the ignored local file. Leave the tracking
credentials empty for inference.

```sh
python -m pip install -r requirements.txt
python -m alembic upgrade head
python -m uvicorn app.main:app --reload --no-access-log
```

Open [WaterPump AI](http://localhost:8000/) and choose **Try the demo** or
[create an account](http://localhost:8000/signup). In **New prediction** choose
**Fill example**, then **Predict status**. The result includes probabilities and an
optional explanation. **History** filters and exports your own records. **Batch upload**
provides a template and results download. **Model** shows validation results.
[Swagger](http://localhost:8000/docs) supports API key authentication.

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

The service needs only trusted model files from MODEL_DIR (default `final_model`).
Each worker loads model.pkl, preprocessor.pkl, label_encoder.pkl and metadata.json
at startup. Startup failures identify missing files in the logs. Restart workers after
publishing a new bundle. The training pipeline publishes metadata with the trained model.
To reproduce the initial Voting release from the original notebook artifacts and datasets,
run `python -m scripts.export_notebook`. This replaces the active bundle after checking
the cleaned training rows and sample probabilities. Its version comes from the original
model file hash and its approximate training time comes from the file modification time.

### Requests

```sh
curl -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" -d '{"id":1,"region":"Iringa","population":109,"date_recorded":"2011-03-14"}' http://127.0.0.1:8000/predict
curl -H "X-API-Key: $API_KEY" -F "file=@Pump_Data/raw/test.csv" http://127.0.0.1:8000/predict/csv -o predictions.csv
```

POST /predict returns a request ID, optional pump ID, status, three probabilities and
model version. Decision weights can change the winning class without changing probabilities.
POST /predict/batch accepts `{"records":[{"id":1,"population":200},{"id":2,"region":"Iringa"}]}`
and returns an ordered results array. POST /predict/csv accepts a UTF-8 CSV with headers,
preserves the rows and appends predicted. Files are retained in prediction_output.
POST /explain estimates the top ten contributions to the selected class probability
using 16 permutation SHAP paths and a baseline with all input fields missing.
GET /health reports readiness. GET /model/info lists raw fields and validation results.

Prediction and explanation requests require a valid API key or a signed-in session
with an X-CSRF-Token matching the page's csrf meta tag. API-key predictions use an isolated
service identity. A blank API_KEY disables key access. Set API_KEY in both the server and
the calling shell to use the examples above. Configure ALLOWED_ORIGINS as a JSON array. The default limits
are 1000 records per JSON batch and 10 MiB and 20,000 rows per CSV. Configure an upload limit on
the reverse proxy as well, since multipart parsing occurs before file validation.
Invalid input returns 422, oversized files 413, unavailable models 503 and inference errors 500.
Use X-Request-ID to locate failures in logs/waterpump.log. X-Process-Time-Ms measures
time until response headers. Protect and periodically clean prediction_output and
prediction_logs, which contain raw records. JSONL logs rotate daily per worker in UTC.

Run `python -m pytest tests/test_api.py -q` for serving checks.
For production use `uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 --no-access-log`.
Set PROMETHEUS_MULTIPROC_DIR to a fresh empty writable directory before launching
multiple workers so GET /metrics aggregates their counters and latency histograms.


## Tests

Run `python -m pytest tests -q` for API, account, data pipeline and training checks.
For browser coverage install `python -m pip install -r requirements-web-test.txt` and
`python -m playwright install chromium` or set WEB_BROWSER=msedge for installed Edge.
Start a separate local instance with a disposable DATABASE_URL, PREDICTION_LOG_DIR
and PREDICTION_OUTPUT_DIR, applying migrations to that database first. Enable demo mode.
Set WEB_TEST_URL to its base URL without a trailing slash, then run
`python -m pytest tests/test_ui.py -q`. This test creates a temporary user and demo
predictions. The Google callback tests use mocked identity claims.

## Automated EC2 deployment

See [Spec 8 deployment and recovery](docs/deployment.md) for setup, checks and rollback.
