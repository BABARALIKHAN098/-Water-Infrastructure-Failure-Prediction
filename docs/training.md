# Running pump model training

Use Python 3.12 in a separate training environment. The profiling notebook and DagsHub client depend on different versions of dacite. Keep the training runner isolated from the notebook environment.

## Local checks

From the repository root, with the training environment active, run

```sh
python -m pip install -r requirements-trainer.txt
python -m pip check
python -m pytest -q tests
```

The integration test uses synthetic data, five candidates, two folds, two Optuna trials, a temporary SQLite MLflow server and a temporary release directory. It never needs DagsHub credentials.

## Production

Supply the three settings listed in `.env.example` through the environment or a local ignored `.env`. Set the password to a DagsHub token with access to the repository's experiments and model registry. Never commit the token.

Run `python main.py` from the project root. This starts a real training run and sends models, parameters, reports and evaluation plots to the configured DagsHub project. Check that its access controls are appropriate for the training data. Use a runner where all native libraries are permitted. Windows Application Control blocked xgboost.dll in the original development environment.

Alternatively, configure the three matching repository secrets and manually dispatch **Train pump classifier** in GitHub Actions from the default branch. This workflow is opt-in. It runs tests without the secrets and provides credentials only to the training step. A successful run uploads a downloadable bundle containing the three files under `final_model/`. Downloading it does not automatically deploy it to an API.

## Interpreting a run

- The pipeline uses the raw CSVs under `Pump_Data/raw`. The labeled 20% split supports model selection. The unlabeled competition rows never enter model fitting.
- Training arrays contain original rows only. The trainer refits preprocessing on each fitting fold. Voting selects members by CV, and stacking trains its logistic meta-model from out-of-fold predictions.
- Expect one setup run, 15 candidate runs, one tuning parent with 30 child trials and one final run in `pump-status`. Check the setup run's `step` tag for early failures. Trial zero is the baseline. The decision uses validation macro F1, repair recall and prediction time in that order.
- Runs tagged `stage=historical_notebook` came from the original notebook's SQLite store. To resume that import, run `python scripts/sync_notebook_runs.py`. It matches by source run ID and verifies remote values before counting a run as imported.
- A validation macro F1 below 0.70 or a training minus validation gap above 0.15 blocks publication. Find the reason in `logs/waterpump.log` and `Artifacts/<timestamp>/model_trainer/reports/metrics.json`. A backend failure can occur before that file exists.
- Selection metrics describe the pre-refit model. The published model learns from all original labeled records. Its SHAP plots explain class probabilities before decision weighting.
- Registry version checks and local prediction parity must pass before replacing the existing local bundle. Load only artifacts from trusted runs.

## Inference

```python
import joblib
import pandas as pd

model = joblib.load("final_model/model.pkl")
pump = pd.read_csv("Pump_Data/raw/test.csv", nrows=1).iloc[0].to_dict()
label = model.predict(pump)[0]
probabilities = dict(zip(model.classes_, model.predict_proba(pump)[0]))
```

The model already contains its fitted preprocessor. Predict on a raw record directly. Decision weights can make the selected label differ from the highest unweighted probability.
