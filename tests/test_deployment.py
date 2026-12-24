"""Exercise the deployment script with Bash functions standing in for external services."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


MOCKS = r"""
set -eu
export HOME="$PWD"
mkdir -p app/data
touch app/.env
aws() { :; }
sleep() { :; }
python3() { "$PYTHON_BIN" "$@"; }
curl() {
    if [[ $scenario == unhealthy* && $active != old ]]; then
        echo '{"status":"error"}'
    else
        echo '{"status":"ok"}'
    fi
}
docker() {
    echo "$*" >> "$HOME/calls"
    case "$1 $2" in
        "inspect --type") [[ $scenario != *first ]] ;;
        "inspect -f")
            case $3 in
                *Running*) echo true ;;
                *Config*) echo "$repository:$old_tag" ;;
                *) echo old ;;
            esac ;;
        "pull "*) [[ $scenario != pull_failure ]] ;;
        "run -d") active=${!#} ;;
        "image ls")
            printf '%s\n' "$sha current" "$(printf %040d 3) unused" "$(printf %040d 4) busy" "manual other"
            if [[ $scenario != *first ]]; then echo "$old_tag old"; fi ;;
        "ps -aq") if [[ $* == *busy ]]; then echo another; fi ;;
    esac
}
old_tag=$(printf '%040d' 2)
source ./deploy.sh "$sha"
"""


@pytest.mark.parametrize("scenario", ["first", "upgrade", "unhealthy", "unhealthy_first", "pull_failure"])
def test_deploy(tmp_path, scenario):
    script = Path(__file__).resolve().parents[1] / "scripts/deploy.sh"
    (tmp_path / "deploy.sh").write_bytes(script.read_bytes().replace(b"\r\n", b"\n"))
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
    sha = "1" * 40
    result = subprocess.run(
        [bash, "-c", MOCKS], cwd=tmp_path, timeout=60,
        env=dict(os.environ, sha=sha, scenario=scenario, PYTHON_BIN=Path(sys.executable).as_posix()),
    )
    calls = (tmp_path / "calls").read_text().splitlines()
    registry = "928967252458.dkr.ecr.us-east-1.amazonaws.com"
    image = f"{registry}/whatpumpapi:"
    assert calls[0] == f"login --username AWS --password-stdin {registry}"
    pull = calls.index("pull " + image + sha)
    runs = [line for line in calls if line.startswith("run ")]
    if scenario == "pull_failure":
        assert result.returncode and not runs and not any(c.startswith("stop ") for c in calls)
        return
    if scenario.endswith("first"):
        assert "stop waterpump-api" not in calls
    else:
        assert pull < calls.index("stop waterpump-api") < calls.index("rm waterpump-api")
    assert runs[0].endswith(image + sha)
    assert all("/data:/app/data" in run and "--env-file .env" in run for run in runs)
    removed = [line for line in calls if line.startswith("image rm ")]
    if scenario.startswith("unhealthy"):
        assert result.returncode and not removed
        assert "rm -f waterpump-api" in calls
        if scenario == "unhealthy":
            assert len(runs) == 2 and runs[1].endswith(" old")
        else:
            assert len(runs) == 1
    else:
        assert result.returncode == 0
        assert removed == [f"image rm {image}{3:040d}"]
