from waterpump.pipeline.training_pipeline import TrainingPipeline
from waterpump.utils.main_utils.utils import logged_step


@logged_step
def main():
    artifact = TrainingPipeline().run_pipeline()
    print(f"Training array: {artifact.transformed_train_file_path}")
    print(f"Test array:     {artifact.transformed_test_file_path}")
    print(f"Preprocessor:   {artifact.transformed_object_file_path}")
    return artifact


if __name__ == "__main__":
    main()
