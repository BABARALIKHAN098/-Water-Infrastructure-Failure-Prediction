import json

from dotenv import load_dotenv

from waterpump.pipeline.training_pipeline import TrainingPipeline
from waterpump.utils.main_utils.utils import logged_step


@logged_step
def main():
    load_dotenv(override=False)
    artifact = TrainingPipeline().run_pipeline()
    print("Winner:", json.loads(artifact.metrics_file_path.read_text(encoding="utf-8"))["winner"])
    print(f"Model: {artifact.trained_model_file_path}")
    print(f"Validation macro F1: {artifact.validation_metric_artifact.macro_f1:.4f}")
    print(f"Report: {artifact.metrics_file_path}")
    print(f"MLflow run: {artifact.run_id}, registry version {artifact.registered_version}")
    return artifact


if __name__ == "__main__":
    main()
