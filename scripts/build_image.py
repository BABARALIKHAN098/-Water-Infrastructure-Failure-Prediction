"""Stage ordinary files when OneDrive reparse points break BuildKit on Windows."""
from pathlib import Path
from shutil import copyfile
from subprocess import run
from sys import argv
from tempfile import TemporaryDirectory

FILES = ("Dockerfile", ".dockerignore", "requirements-serve.txt", "setup.py", "alembic.ini",
         "scripts/docker-entrypoint.sh", "final_model/metadata.json", "final_model/model.pkl",
         "final_model/label_encoder.pkl", "final_model/preprocessor.pkl",
         "app/options.json", "app/**/*.py", "waterpump/**/*.py", "migrations/**/*.py", "templates/**/*", "static/**/*")


def build():
    with TemporaryDirectory() as directory:
        for pattern in FILES:
            for source in Path(".").glob(pattern):
                if source.is_file() and not source.is_symlink():
                    target = Path(directory) / source
                    target.parent.mkdir(parents=True, exist_ok=True)
                    copyfile(source, target)
        run(["docker", "build", "--progress=plain", *argv[1:], "-t", "waterpump-api:1.0.0", directory],
            check=True)


if __name__ == "__main__":
    build()
