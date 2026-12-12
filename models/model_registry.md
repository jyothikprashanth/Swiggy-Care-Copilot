# Model registry

| version | file | training data | model type | key hyperparameters | test ROC AUC | test F1 | date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% train split) | Logistic regression (best untuned baseline by CV ROC AUC) | C=1.0 | 0.7939 | 0.3429 (threshold 0.5) | 2026-12-12 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% train split) | Tuned XGBoost (champion) | n_estimators=200, max_depth=2, learning_rate=0.05, subsample=1.0, colsample_bytree=0.8, min_child_weight=1 | 0.7817 | 0.3980 (threshold 0.2) | 2026-12-12 |
