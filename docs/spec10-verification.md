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

## Spec 11 release checks, 2026-12-24

- Actionlint 1.7.12 initially exited 1. Lines 47 and 91 passed
  `allowed-account-ids` to `aws-actions/configure-aws-credentials@v4`,
  which lacks that input. The initial fix moved both jobs to v6.
  The follow-up removed both account restrictions at the operator's
  request. Both steps remain on v6 and no longer check the caller's
  account against an allowlist. Actionlint exited 0 with no output.
- On Python 3.14.6 the full suite passed with 45 tests and five warnings
  in 159.09 seconds on the follow-up run. The temporary source copy excluded raw training
  data, historical artifacts and private environment files.
- The A3 rerun rebuilt `waterpump-api:spec11` from commit `5e7cdf1` with
  image ID prefix `370eebe84654`. The container used the local serving
  environment file. Docker reported healthy and
  `http://127.0.0.1:18011/health` returned HTTP 200 with status ok.
  The test container was stopped and its removal verified.
- Confirmed the previously deleted IAM draft remains absent. The five-file
  release diff against main had zero matches for known local secrets,
  common credential patterns and private key or environment file paths.
  This scan excludes historical commits and may miss unknown credentials.

Human approval is pending. The earlier main run failed at ECR authorization.
The operator reported updating permissions. Verify both policies, the EC2
instance, host address and personal SSH rule before approving the merge.
No AWS access was used for these local checks. Both live deployments,
remote health, SSH rule removal and persistence checks remain pending.
