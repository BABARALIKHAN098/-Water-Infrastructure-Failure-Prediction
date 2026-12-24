# Deploy WaterPump to EC2

Every push to main runs test, build-and-push and deploy in order. Tests, training and Docker use Python 3.14.6 because the committed
model checks exact runtime versions. The browser journey uses a disposable local server. Manual training restores only the raw CSV
snapshot from the last dataset commit. Keep that commit reachable. A fresh local
checkout can restore those inputs with
`git restore --source=36b90547d392032e5af83f6d7c631de7c6271727 --worktree -- Pump_Data/raw`.
The CSVs remain in repository history.

## Before pushing

1. Follow [Docker verification](docker.md). Confirm /health returns status ok
   and check login, prediction and persistence using scripts/test_container.py.
2. Verify the whatpumpapi ECR repository in account 928967252458 in us-east-1.
   Give the CI principal ECR login and push access and permission to authorize
   and revoke ingress on the dedicated deployment security group only.
3. Launch Amazon Linux 2023 x86_64 in us-east-1 with a t3.medium or larger,
   20 GB gp3, public address, dedicated key pair and a role trusted by EC2 with
   AmazonEC2ContainerRegistryReadOnly. Store the private key outside the project.
   Allow TCP 22 from your own IP only and TCP 8000 from anywhere for the demo.
4. Connect as the default Amazon Linux account. Run these commands on EC2.

```sh
sudo dnf install -y docker
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
```

Reconnect to apply group membership. Run the following once.

```sh
docker version
aws --version
mkdir -p "$HOME/app/data"
chmod 700 "$HOME/app"
sudo chown 10001:10001 "$HOME/app/data"
touch "$HOME/app/.env"
chmod 600 "$HOME/app/.env"
```

Edit the server file privately. Set SESSION_SECRET (at least 32 random characters),
API_KEY and DEMO_PASSWORD. For a temporary HTTP demo use COOKIE_SECURE=false
and disposable demo credentials only. HTTP exposes requests and session cookies.
Keep Google OAuth disabled until HTTPS and a domain are configured. Then enable
secure cookies and set both Google credentials and the redirect URI.
Omit DATABASE_URL and prediction paths to inherit the image defaults under
/app/data. Keep all training, AWS and SSH credentials out of this file.

## GitHub Actions configuration

Keep AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION and ECR_REPOSITORY
as repository secrets. Add EC2_HOST, EC2_USER and EC2_SSH_KEY through the GitHub
secret editor. Add EC2_HOST_FINGERPRINT as the SHA256 fingerprint of the
server ED25519 host key from a trusted console using
`ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` (second field only).
Set EC2_SECURITY_GROUP_ID as a repository secret.
The workflow temporarily permits the runner IPv4 address on port 22.
Check for a leftover rule if a run crashes or cleanup fails.

## Verify and recover

Run `python -m pytest -q tests/test_deployment.py` locally with Bash (Git
for Windows on Windows). The tests simulate AWS, Docker and HTTP calls.
Review all changes on the feature branch and wait for explicit approval
before merging to main. Confirm the CI user can obtain an ECR authorization
token before the first release.

Only the published commit SHA passes from build to deploy. The server
reconstructs the image reference and checks local health before deleting
unused older commit tags from whatpumpapi. It keeps the previous image ID
for rollback. A failed rollback requires manual recovery. A failed external
probe after local success requires investigation of public connectivity.

For the separately approved second release, record the container ID and
create a disposable account with a sample prediction before pushing.
Verify the container ID changes and the same account and prediction remain.
After each deployment verify the temporary SSH rule is gone and the
operator's original SSH rule remains.

Check all three jobs, the ECR commit tag, docker ps and /health on port 8000
from outside EC2. Verify a disposable demo account survives a second deployment.
The script pulls before stopping the running container. Expect brief downtime.
A failed container start or local health check triggers restoration of the
previous image if one exists. The public check reports networking failures
separately. Rollback does not reverse migrations. Back up SQLite before schema
changes. To redeploy a known good SHA manually, feed scripts/deploy.sh to
`bash -s -- FULL_COMMIT_SHA` on the server. Monitor disk space and expire old
ECR and local image tags while retaining recovery images. Remove temporary demo
access and rotate CI keys after the project.
