"""Inspect the local image history and every saved layer, including deleted files."""
import json
import subprocess
import tarfile
from tempfile import TemporaryFile
from pathlib import Path

from dotenv import dotenv_values

IMAGE = "waterpump-api:1.0.0"
tokens = {b"MLFLOW_TRACKING_PASSWORD=", b"DAGSHUB_USER_TOKEN=", b"DAGSHUB_TOKEN="}
for path in (".env", ".env.serve"):
    for key, value in dotenv_values(path, interpolate=False).items():
        if value and len(value) >= 8 and any(label in key for label in ("SECRET", "PASSWORD", "TOKEN", "API_KEY")):
            tokens.add(value.encode())


def check(data, name):
    if any(value in data for value in tokens):
        raise SystemExit(f"Secret detected in {name}")


def scan():
    history = subprocess.check_output(["docker", "history", "--no-trunc", IMAGE])
    check(history, "image history")
    with TemporaryFile() as saved:
        subprocess.run(["docker", "image", "save", IMAGE], stdout=saved, check=True)
        saved.seek(0)
        with tarfile.open(fileobj=saved) as archive:
            manifest = json.load(archive.extractfile("manifest.json"))[0]
            check(archive.extractfile(manifest["Config"]).read(), "image config")
            for index, name in enumerate(manifest["Layers"]):
                size = 0
                with tarfile.open(fileobj=archive.extractfile(name), mode="r|*") as layer:
                    for member in layer:
                        if Path(member.name).name.startswith(".env"):
                            raise SystemExit(f"Environment file in layer {index}: {member.name}")
                        if not member.isfile():
                            continue
                        size += member.size
                        stream = layer.extractfile(member)
                        tail = b""
                        while block := stream.read(1024 * 1024):
                            data = tail + block
                            check(data, member.name)
                            tail = data[-max(map(len, tokens)):]
                print(f"Layer {index}: {size / 1e6:.1f} MB")
    print("History, config and all layers passed the local secret checks.")


if __name__ == "__main__":
    scan()
