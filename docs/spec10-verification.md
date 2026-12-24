# Spec 10 local verification

Branch `feature/spec10-ci-cd` starts from the Spec 9 release. That release
passed 40 tests, a Docker build and local health checks. This change leaves
the serving image and model unchanged.

- Parsed the workflow with PyYAML and checked the main trigger, job order,
  SHA output, timeouts and deployment concurrency. Checked workflow shell
  snippets and scripts/deploy.sh with Git Bash.
- Confirmed Python 3.14.6 across model metadata, Docker and both workflows,
  plus one Uvicorn worker.
- Scanned 223 tracked and unignored files before adding this report for
  known local credential values and common token and key patterns. No
  matches appeared. This check does not cover Git history or unknown values.
- Five mocked deployment tests passed, covering first start, upgrade,
  rollback, unhealthy first start and failed pull. No live AWS calls were made.

Human approval is pending. The earlier main run failed at ECR authorization.
Confirm IAM access before merging. The two live deployments, remote health,
SSH rule removal and persistence checks remain pending.
