from sklearn.metrics import balanced_accuracy_score, classification_report

from waterpump.constant.training_pipeline import CLASS_MAPPING
from waterpump.entity.artifact_entity import ClassificationMetricArtifact
from waterpump.utils.main_utils.utils import logged_step


@logged_step
def classification_metrics(actual, predicted):
    report = classification_report(actual, predicted, labels=list(CLASS_MAPPING.values()),
                                   target_names=list(CLASS_MAPPING), output_dict=True,
                                   zero_division=0)
    return ClassificationMetricArtifact(
        macro_f1=report["macro avg"]["f1-score"],
        weighted_f1=report["weighted avg"]["f1-score"],
        accuracy=report["accuracy"],
        balanced_accuracy=float(balanced_accuracy_score(actual, predicted)),
        repair_recall=report["functional needs repair"]["recall"],
        precision={k: report[k]["precision"] for k in CLASS_MAPPING},
        recall={k: report[k]["recall"] for k in CLASS_MAPPING},
    )
