"""Evaluation plots use held-out predictions. SHAP describes the refitted model."""
import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from waterpump.constant.training_pipeline import CLASS_MAPPING, RANDOM_SEED
from waterpump.utils.main_utils.utils import logged_step


@logged_step
def evaluation_plots(folder, table, truth, pred, probabilities):
    folder.mkdir(parents=True, exist_ok=True)
    for key, title in [("macro_f1", "Validation macro F1"), ("repair_recall", "Repair recall")]:
        fig = Figure(figsize=(9, 7), layout="constrained")
        ax = fig.subplots()
        bars = ax.barh(table.model, table[key], color="#227a85")
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.invert_yaxis()
        ax.set(title=title, xlim=(0, 1.1))
        fig.savefig(folder / f"{key}.png")
    fig = Figure(figsize=(8, 5), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(truth, pred, display_labels=list(CLASS_MAPPING),
                                            cmap="Blues", ax=fig.subplots(), xticks_rotation=20)
    fig.savefig(folder / "confusion_matrix.png")
    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    for name, code in CLASS_MAPPING.items():
        PrecisionRecallDisplay.from_predictions(truth == code, probabilities[:, code],
                                                name=name, ax=ax)
    fig.savefig(folder / "precision_recall.png")


@logged_step
def explain_model(folder, bundle, train, validation, truth):
    import matplotlib.pyplot as plt
    import shap

    rng = np.random.default_rng(RANDOM_SEED)
    size = min(10, int(np.bincount(truth, minlength=3).min()))
    if size == 0:
        raise ValueError("SHAP needs examples of all classes")
    ids = np.concatenate([rng.choice(np.flatnonzero(truth == i), size, replace=False)
                          for i in range(3)])
    background = bundle.preprocessor.transform(train.sample(min(12, len(train)), random_state=RANDOM_SEED))
    sample = bundle.preprocessor.transform(validation.iloc[ids])
    names = bundle.preprocessor["columns"].get_feature_names_out().tolist()
    explainer = shap.PermutationExplainer(bundle.model.predict_proba, background,
                                         feature_names=names, seed=RANDOM_SEED)
    values = explainer(sample, max_evals=3 * (2 * len(names) + 1), silent=True)
    for name, code in CLASS_MAPPING.items():
        for kind, render in (("summary", shap.plots.beeswarm), ("bar", shap.plots.bar)):
            render(values[:, :, code], show=False, max_display=12)
            plt.title(name)
            plt.savefig(folder / f"shap_{kind}_{code}.png", bbox_inches="tight")
            plt.close()
    importance = np.abs(values.values).mean(axis=(0, 2))
    return [names[i] for i in importance.argsort()[::-1][:10]]
