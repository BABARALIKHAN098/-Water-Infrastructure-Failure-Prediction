# Spec 4 implementation plan — Water pump model training

## Objective and scope

Extend the existing ingestion → validation → transformation pipeline with a repeatable model training stage. One invocation of `main.py` should compare 15 candidates, tune exactly one winner, evaluate it against fixed release criteria, and publish a verified raw-input model to DagsHub and `final_model/`. Keep `notebooks/model.ipynb` as the research record.

This is an implementation plan. No training, credential changes, remote logging, or deployment is required to review it.

## 1. Decisions to make before training

| Finding from this project | Planned response | Verification |
|---|---|---|
| The current split has 47,520 original training rows and 11,880 held-out labeled rows. | Treat the existing labeled test split as validation, as in the research notebook. Do not split the training array again. | Record the split identities and class counts. Keep the unlabeled competition CSV outside model selection. |
| Spec 3 currently expands training to 77,421 rows with SMOTE. Synthetic neighbors can span future folds. | Set `use_smote=False` for the trainer path. Apply optional SMOTE only inside each fitting partition. | Assert that array row counts match the corresponding validated CSVs before training. Reject previously oversampled arrays. |
| Even without SMOTE, saved arrays contain preprocessing fitted across the training partition. | Load and check both arrays. Use original validated rows and fresh clones of the preprocessing pipeline for CV. Use the arrays for full-split evaluation only after verifying alignment and preprocessing provenance. | A category or outlier present only in a held-out fold must never affect the fitted fold. |
| The EDA CSV was cleaned before splitting, including label-informed feature selection. | Treat scores from that input as provisional. For a leakage-controlled release, implement the raw-input path below before publication. | Persist input provenance and prevent an EDA-only run from being labeled leakage-free. |
| Notebook voting scored 0.707861 macro F1 with a 0.172791 gap. | Enforce both gates even if the previous winner fails. Never lower the threshold or substitute a runner-up silently. | A replay of these two scores must fail the gap check. |
| Windows previously blocked the XGBoost DLL. | Check imports and run a tiny fit for every backend before launching the full search. If still blocked, use a permitted compatible runner, such as Linux CI. | A partial comparison cannot count as a complete Spec 4 run. |

**Evaluation limit.** Validation is used to rank candidates and choose between tuned and untuned versions. Its score is a selection estimate. No independent labeled test score is available under this design. If a separate final test estimate becomes necessary, reserve it from original labeled rows before any selection or fitting.

### Raw-input path for a leakage-controlled run

1. Reuse the existing raw ingestion option with `clean_file_path=None`. Perform the checked one-to-one ID merge. Split before calculating any summary or category statistics. Preserve pump IDs in a split manifest for disjointness checks and exclude them from model inputs.
2. Add a separate raw schema and validation configuration. The current cleaned schema requires derived columns that raw records lack. Keep the cleaned schema for backward compatibility. Validate raw feature names, types, ID uniqueness, target and dates. Leave sentinel handling to the transformer.
3. Keep deterministic domain rules in the transformer. Review the feature list chosen using full-data mutual information. Freeze independently justified domain exclusions or fit any supervised selector inside each fold. Do not use prior full-data rankings as fold-local measurements.
4. Fit clipping, category lists, regional statistics, age and missing features, encoding and scaling on each fitting partition. Keep the current out-of-fold frequency encoding for training. Use the fitted mappings for holdout and serving. Recreate the arrays and pipeline together under the same timestamp.
5. Test raw and cleaned modes separately. Carry the selected schema, input mode, hashes and split identifiers into the training report. Never recover raw rows by assuming the EDA CSV preserved row order.

## 2. Configuration and contracts

### 2.1 Tracking and dependency preparation

- `.env` already declares `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`. Git ignores the file. Keep existing values intact. Add a placeholder-only `.env.example` if needed. Use the same names in GitHub Actions secrets.
- Add `dagshub` beside `mlflow` in `requirements.txt`. Verify compatibility with Python 3.12, the installed sklearn 1.9.0 artifacts, Optuna, SHAP and the tracking server. Run `pip check` and backend smoke fits.
- At startup call `load_dotenv(override=False)`. Validate that all three variables are nonempty without printing them. The password field stores the access token. Reject credentials embedded in URLs. Never upload environment files, raw CSVs, array files or secrets as run artifacts.
- Use one initialization path in the trainer. Call `mlflow.set_tracking_uri(...)`, then `mlflow.set_experiment("pump-status")`. Use explicit local tracking only for tests. Remote failures must be visible.
- Before costly training, verify authenticated experiment access, artifact round-trip and registry access in an integration test. Check the [DagsHub MLflow guide](https://dagshub.com/docs/integration_guide/mlflow_tracking/) against the installed client. A successful metric log alone does not verify model registration.

### 2.2 Files and responsibilities

| File | Planned implementation |
|---|---|
| `waterpump/constant/training_pipeline/__init__.py` | Add trainer path names, report names, experiment and registry names, 0.70 score floor, 0.15 maximum gap, 5 folds, 30 trials. Reuse seed 42 and the existing class mapping. |
| `waterpump/entity/config_entity.py` | Add `ModelTrainerConfig` derived from the existing timestamp. Include trained model directory and path, reports, plots, final model paths, thresholds, seed, folds, trial count, tracking mode, worker limit and imbalance policy. Keep secrets out of config serialization. |
| `waterpump/entity/artifact_entity.py` | Add frozen `ClassificationMetricArtifact` with macro F1, weighted F1, accuracy, balanced accuracy, repair recall, and dictionaries of per-class precision and recall. Add `ModelTrainerArtifact` with trained model path, train metrics and validation metrics. Include report path, run ID and registered version for traceability. |
| `waterpump/utils/ml_utils/metric/classification_metric.py` | Implement one metric function shared by CV, comparison, tuning and final evaluation. Serialize native Python floats. Use fixed class order 0, 1, 2 and zero-division handling. |
| `waterpump/utils/ml_utils/model/estimator.py` | Implement importable `WaterPumpModel` with fitted preprocessor, estimator, label encoder, input schema and decision weights. Reuse or consolidate `AdjustedClassifier` from `waterpump/modeling.py` so decision weights are applied exactly once. |
| `waterpump/components/model_trainer.py` | Own orchestration, model registry dictionary, folds, comparison, tuning, gates, reporting, refit and publication. Keep constructors lazy so backend failures identify the affected candidate. |
| `waterpump/components/model_explainer.py` | Isolate SHAP computation and chart generation. The trainer supplies the model, sample and report paths. |
| `waterpump/pipeline/training_pipeline.py` | Add `start_model_trainer` after successful transformation. Pass the validation and transformation artifacts from the same run. Return `ModelTrainerArtifact`. |
| `main.py` | Load environment, start the pipeline, print the winner, selection metrics, model path, report path and remote run ID. Propagate a nonzero exit on failure. |

Keep `DataTransformationArtifact` backward compatible by passing the validation artifact alongside it. Reuse the existing `logged_step`, `load_numpy_array_data`, `load_object` and `save_object` utilities. Preserve source filenames and line numbers in `WaterPumpException`. Log the stage, candidate, fold or trial number, timings and reason for each failure.

## 3. Training workflow

### 3.1 Load and verify inputs

Implement `load_training_data()`. Load `train.npy`, `test.npy`, `preprocessing.pkl`, `feature_names.json` and the corresponding validated CSVs. Reject failed validation, missing files, mixed run IDs, empty inputs, mismatched widths, nonfinite values, duplicate feature names, nonintegral labels or invalid class codes. Check feature count against the names file and target vectors against encoded CSV labels in order. Compare split manifests and verify each training class supports five folds.

Separate the final column as the target. Use the encoder stored on the preprocessor. Confirm functional = 0, functional needs repair = 1, non functional = 2. Drop target and ID before feature creation. Clone estimators and preprocessors for every fit. Keep the fitted label encoder explicitly when rebuilding pipelines because sklearn cloning discards fitted attributes.

### 3.2 Candidate dictionary and initial settings

Use one `MODEL_SPECS` dictionary keyed by stable model name. Each entry references a factory, initial parameters, imbalance strategy, search-space builder and ensemble eligibility. Set seed 42 where supported. Start with modest defaults and log the actual resolved parameters. These settings are proposals for the first reproducible run.

| Candidate | Initial settings | Winner-specific search |
|---|---|---|
| Dummy | Most frequent | Strategy, including prior and seeded stratified |
| Logistic Regression | C=1, max_iter=1000 | C, class weights |
| KNN | 11 neighbors, distance weighting | Neighbor count, weights, Manhattan or Euclidean |
| Decision Tree | min_samples_leaf=5 | Depth, leaf size, split criterion |
| Gaussian Naive Bayes | var_smoothing=1e-9 | Log-scale smoothing |
| Random Forest | 150 trees, min_samples_leaf=2 | Trees, depth, leaf size, max features |
| Weighted Random Forest | Same forest, balanced weights | Forest settings and balanced weighting modes |
| Extra Trees | 150 trees, min_samples_leaf=2 | Trees, depth, leaf size, max features |
| AdaBoost | 50 estimators, learning_rate=0.5 | Estimators, learning rate, weak tree depth |
| Gradient Boosting | 100 estimators, depth 3 | Learning rate, depth, estimators, subsample |
| XGBoost | 150 trees, depth 6, multiclass probabilities | Learning rate, depth, trees, sampling, L1/L2 |
| LightGBM | 150 trees, 31 leaves | Leaves, depth, trees, active subsampling, regularization |
| CatBoost | 150 iterations, depth 6, MultiClass | Iterations, learning rate, depth, L2, compatible sampling |
| Soft Voting | Equal weights over the three highest CV-ranked singles | Positive member weights and bounded member settings |
| Stacking | Fixed tree, extra trees and logistic base learners, logistic meta-learner | Meta C, base settings and passthrough if supported |

Apply the same original rows to every candidate. Keep weighted and unweighted forests distinct. Default to original training rows for the comparison; enable any SMOTE configuration explicitly per candidate and log it. Do not combine balancing and class weights accidentally. KNN may predict in chunks to limit memory. Do not silently reduce its evaluation sample. Limit parallelism to one level to avoid exhausting the current machine.

### 3.3 Compare candidates fairly

1. Generate and persist a single set of five shuffled stratified fold assignments using seed 42. Use the same outer indices for every candidate and every trial.
2. For each single model, fit preprocessing on the four fitting folds, optionally resample those rows, fit the estimator and score the fifth fold. Cache only fold-specific transformed matrices keyed by input hash, row indices, configuration and seed. Never share fitted objects between different folds.
3. Record fold scores and mean and standard deviation of macro F1. Fit each candidate on the full training split and predict the original training rows and validation rows. Score original, unresampled rows for the gap. Keep seconds for full training, validation prediction and total CV separate. Use the same timing boundaries and hardware for all candidates.
4. Rank the 13 single models by mean CV macro F1 with deterministic tie-breaking. Select the top three probability-capable candidates by code. Align probability columns using `classes_` and calculate soft voting. Record member names and weights.
5. For unbiased voting CV, select members using inner folds within each outer training partition. Reuse the full-training CV ranking only for the actual validation fit. Fit stacking meta-features from inner out-of-fold predictions with preprocessing and any resampling inside the inner fits. Never train the meta-learner on predictions from base models fitted on those same rows.
6. Save one comparison table with all 15 rows. Sort by descending validation macro F1, descending repair recall, ascending prediction seconds, then model name for exact ties. Store unrounded values for selection. Include run ID, fold scores, train macro F1, validation metrics, gap and timings. Fail a complete run if any required model is missing.

### 3.4 Tune only the first-ranked candidate

- Start one parent MLflow run and a seeded Optuna study maximizing mean five-fold macro F1. Use 30 trials total, including trial zero with the original configuration and neutral class weights. Verify that trial zero reproduces the baseline CV score within numerical tolerance.
- Suggested ranges for applicable estimators include 75–400 trees, depth 3–16, learning rate 0.01–0.3 on a log scale, 15–127 leaves, subsample 0.6–1.0 and L1/L2 regularization. Keep model-specific constraints in the search builder. Use a narrower subset for expensive ensembles.
- For voting, keep the member selection protocol fixed and tune the three voting weights plus member settings. Refit whenever structural parameters change. Reuse cached probabilities only for identical fitted configurations. For stacking, regenerate inner predictions whenever base settings change.
- Use functional as the reference weight 1.0. Search repair weights 0.3–4.0 and nonfunctional weights 0.5–1.8. Predict the class with the largest weighted probability. Keep estimator probabilities separate from decision scores for curves and explanations.
- Each trial logs parameters, fold metrics, mean score, duration and completion state as a nested run. Stop and surface infrastructure failures. Export `optuna_trials.csv`, best parameters and CV gain. Keep validation data outside the objective.
- Fit the best trial on full training data, then compare it with the untuned winner on validation using the same ranking rules. Keep the original on an exact tie. Save both rows and a written reason for the decision.

## 4. Release gates, evaluation and refit

Compute all selection metrics before fitting on validation rows. Use full precision.

| Check | Pass | Failure action |
|---|---|---|
| Validation macro F1 | ≥ 0.70 | Save diagnostics and fail |
| Train macro F1 minus validation macro F1 | ≤ 0.15 | Save diagnostics and fail |
| All candidates and tuning complete | 15 candidates and 30 completed trials | Mark incomplete and block publication |
| Serving parity | Saved and reloaded predictions match | Block publication |
| Tracking and registry | Verified final run and registered version | Preserve the existing deployed bundle on remote failure |

Use the specification's “above the limit” rule for the boundary at 0.15. Log the exact gap. Do not recompute these gates on the combined-data refit.

1. Write `metrics.json` with class mapping, input provenance, folds, seeds, candidate comparison, chosen parameters, train and validation metrics, classification report, confusion matrix, thresholds, gate decisions and MLflow run IDs. On failure, log diagnostics and raise the custom exception before changing production files.
2. Generate validation confusion matrix, macro F1 and repair recall charts, and one-vs-rest precision–recall curves for each class. Use actual validation probabilities. Label plots with the candidate and evaluation split.
3. If gates pass, refit a fresh copy of the entire selected pipeline on original training plus validation rows. Relearn all preprocessing and encoding statistics, then apply the selected training-only imbalance policy. Do not concatenate transformed matrices from different fits. Attach the final label encoder and feature order.
4. Compute three SHAP summary plots and three bar plots from a reproducible balanced sample of validation-origin rows. Use tree explainers only for supported estimators. For a voting or stacking winner use a model-agnostic explanation of the combined probabilities. State that these rows participated in the final refit. Keep predictive evaluation tied to the pre-refit model. Save top ten features by mean absolute SHAP and a short limitations summary.
5. Package `WaterPumpModel` with the matching final preprocessor and trained estimator. Accept a raw dictionary, list of records or DataFrame. Normalize input shape, enforce required fields, ignore display IDs, transform exactly once, apply decision weights once and return decoded status labels. Expose probabilities in saved class order. Test unseen regions, unseen categories and missing sentinel values.
6. Write the timestamped bundle first. Reload it in a fresh Python process and compare single-row, batch, and direct predictions. Save the matching standalone preprocessor and encoder. Never combine the previous notebook model with the new transformer.

## 5. MLflow on DagsHub and publication

Use one experiment, `pump-status`, and tag all runs with the shared pipeline timestamp, stage, seed, data fingerprint, dependency versions and Git revision. Keep local test runs separate.

| Run type | Count on successful run | Content |
|---|---:|---|
| Candidate | 15 including voting and stacking | Resolved parameters, fold scores, train and validation metrics, timings, fitted model and preprocessing reference |
| Tuning parent | 1 | Winner identity, baseline, best parameters, gain, comparison CSV, trials table |
| Nested trials | 30 | Trial number, search parameters, objective and fold scores |
| Final | 1 | Selection rationale, gates, metrics, plots, summary, final raw-input model and environment |

Log the final wrapper using a supported MLflow model flavor with a raw-record signature, dependencies and importable project code. Use a synthetic input example. Store the joblib bundle as an additional download. Register the logged model under a stable name such as `waterpump-status`. Record the exact run ID, model URI and version. Reload the registered version and compare predictions before promotion.

Stage all three output files together, verify matching hashes and replace the previous bundle with rollback protection. If registry or publication fails, keep the previous local version usable and mark the run incomplete. On retry, use the run ID to avoid duplicate registration. Have CI inject secrets only into authorized training jobs. Keep PR tests offline.

### Expected files

```text
Artifacts/<timestamp>/model_trainer/
  trained_model/
    model.pkl
    preprocessor.pkl
    label_encoder.pkl
  reports/
    model_comparison.csv
    tuned_vs_untuned.csv
    optuna_trials.csv
    metrics.json
    summary.md
    feature_names.json
    split_manifest.json
    plots/
      confusion_matrix.png
      macro_f1.png
      repair_recall.png
      precision_recall.png
      shap_summary_{0,1,2}.png
      shap_bar_{0,1,2}.png
final_model/
  model.pkl
  preprocessor.pkl
  label_encoder.pkl
```

## 6. Test plan and delivery sequence

| Milestone | Deliverable | Exit check |
|---|---|---|
| 1. Contracts and preflight | Config, entities, dependency checks, dotenv loading and tracking adapter | Missing secrets and unavailable backends produce actionable redacted errors. Local tests make no network requests. |
| 2. Data integrity | Raw schema, split manifests and fold-safe preprocessing | No overlap, no synthetic validation examples, no test-only value affects a fitted statistic. Existing ingestion, validation and transformation tests pass. |
| 3. Metrics and serving | Metric utility and wrapper | Known multiclass fixture verifies repair recall and missing predictions. Joblib round-trip preserves labels, probability order and one-record behavior. |
| 4. Comparison | Candidate factory and ensemble selection | Exactly 15 unique rows, shared outer folds, correct top-three membership, deterministic ranking and timed predictions. |
| 5. Tuning and checks | Study, trial logging and release gates | Only one winner searched, trial zero matches baseline, worse tuned version rejected. Boundary tests at 0.70 and 0.15 plus failing cases preserve the old model. |
| 6. Reports and publication | Plots, summary, bundle, registry and rollback tests | Six SHAP plots, valid JSON/CSV, matching model hashes and registered-version prediction parity. Simulated upload failures leave existing files intact. |
| 7. Integration | Full pipeline and DagsHub review | Run all tests, run production settings, inspect all 47 successful-run records including nested trials, compare scores and verify the registry version. |

Add tests in `tests/test_classification_metric.py`, `tests/test_estimator.py`, `tests/test_model_trainer.py` and `tests/test_training_pipeline.py`. Use a small deterministic fixture and a reduced test configuration for rapid checks. Keep five folds, thirty trials and the complete model dictionary mandatory in the production acceptance run.

### Planned Windows verification commands

```powershell
.\venv\python.exe -m pip install -r requirements.txt
.\venv\python.exe -m pip check
.\venv\python.exe -m pytest -q
.\venv\python.exe main.py
```

Review `logs/waterpump.log`, the timestamped reports and the DagsHub experiment and registry. Confirm the run IDs match. A correctly blocked model is a successful test of the gates, but it is not a completed model release.
