#!/usr/bin/env bash
set -euo pipefail

registry=928967252458.dkr.ecr.us-east-1.amazonaws.com
[[ ${1:-} =~ ^[0-9a-f]{40}$ ]] || exit 2
image="$registry/whatpumpapi:$1"
name=waterpump-api
cd "$HOME/app"
test -r .env
test -d data
if grep -Eq '^(AWS_|DAGSHUB_|MLFLOW_)' .env; then
    echo "Remove training and AWS settings from the serving environment."
    exit 1
fi
export DOCKER_CONFIG
DOCKER_CONFIG=$(mktemp -d)
trap 'rm -f "$DOCKER_CONFIG/config.json"; rmdir "$DOCKER_CONFIG"' EXIT
aws ecr get-login-password --region us-east-1 |
    docker login --username AWS --password-stdin "$registry"
docker pull "$image"

ready() {
    for attempt in {1..45}; do
        [[ $(docker inspect -f '{{.State.Running}}' "$name") == true ]] || return 1
        if curl -fsS --max-time 3 http://127.0.0.1:8000/health 2>/dev/null |
            python3 -c 'import json,sys; sys.exit(json.load(sys.stdin)["status"] != "ok")' 2>/dev/null; then
            return 0
        fi
        sleep 2
    done
    return 1
}

previous=""
if docker inspect --type container "$name" >/dev/null 2>&1; then
    previous=$(docker inspect -f '{{.Image}}' "$name")
fi
start() {
    docker run -d --name "$name" --restart unless-stopped -p 8000:8000 \
        --env-file .env -e DATABASE_URL=sqlite:////app/data/waterpump.db \
        -v "$PWD/data:/app/data" "$1" && ready
}
if [[ -n $previous ]]; then
    docker stop "$name"
    docker rm "$name"
fi
if ! start "$image"; then
    echo "Deployment failed health verification."
    docker rm -f "$name" || true
    if [[ -n $previous ]]; then
        start "$previous"
        echo "Previous image restored."
    fi
    exit 1
fi
