# Pump maintenance classifier

Voting led on validation macro F1 (0.708). Accuracy was 80.6%,
repair recall was 46.1% and mean five-fold macro F1 was 0.703.
The training minus validation macro F1 gap was 0.173.

The ten most influential features by mean absolute SHAP were quantity, waterpoint_type, extraction_type, source, payment, longitude, latitude, construction_year, region, district_code.

These scores supported model selection. The exported model was subsequently refit on all 59,400 labels.
Cleaning statistics and feature selection were derived before splitting, so performance may be optimistic.
Random splits may also overstate performance in new locations or years. The cleaned data includes
13 negative ages. KNN used sampled training folds. SHAP estimates use
60 examples and eight background draws per example. Correlated fields can share attribution.
Unavailable libraries during this run include xgboost.
