# Spec 9 verification

On 2026-12-24, Python 3.14.6 matched the model metadata, Docker base,
CI and manual training workflow. All three tracked pickle files and
metadata matched the previous commit.

- An isolated environment with requirements-test.txt and matching Playwright
  Chromium passed all 40 tests with five warnings. The source copy excluded
  Pump_Data, historical artifacts and private environment files.
- Docker built waterpump:spec9 locally (1,481,718,736 bytes). The new
  container returned status ok from /health and became healthy.
- Port 8000 already served the existing Compose project. The health check
  used host port 18000. A temporary copy of scripts/test_container.py used
  port 18001, the new image tag and separate container and volume names.
  Login, prediction parity, persistence after recreation, non-root execution,
  single-worker metrics and log checks passed.
- Git Bash accepted scripts/deploy.sh. The nine GitHub secret names matched
  the workflow. EC2 login uses only the ECR registry hostname.

The three raw inputs remain locally and in Git history. Historical generated
CSVs under artifacts remain tracked. The isolated test run did not use them.
