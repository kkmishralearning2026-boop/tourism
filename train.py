"""Step 3 - Model building with experiment tracking (MLflow).

Loads the train/test splits (workflow artifact), tunes Random Forest and
XGBoost with GridSearchCV, logs every tuned parameter combination to MLflow,
evaluates on the held-out test set and saves the best model (chosen on
cross-validated F1) to tourism_project/deployment/ for the pipeline to commit.
"""
import json
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
THRESHOLD = 0.5
OUT_DIR = Path("tourism_project/deployment")

Xtrain, Xtest = pd.read_csv("Xtrain.csv"), pd.read_csv("Xtest.csv")
ytrain, ytest = pd.read_csv("ytrain.csv").squeeze("columns"), pd.read_csv("ytest.csv").squeeze("columns")

numeric = Xtrain.select_dtypes("number").columns.tolist()
categorical = Xtrain.select_dtypes(exclude="number").columns.tolist()
print("numeric    :", numeric)
print("categorical:", categorical)

preprocessor = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
    (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical),
)

spw = (ytrain == 0).sum() / (ytrain == 1).sum()   # class-imbalance weight (~4:1)
candidates = {
    "RandomForest": (
        RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1),
        {"randomforestclassifier__n_estimators": [150, 300],
         "randomforestclassifier__max_depth": [8, 14, None],
         "randomforestclassifier__min_samples_leaf": [1, 3]}),
    "XGBoost": (
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", scale_pos_weight=spw, n_jobs=-1),
        {"xgbclassifier__n_estimators": [150, 300],
         "xgbclassifier__max_depth": [3, 5, 7],
         "xgbclassifier__learning_rate": [0.05, 0.1],
         "xgbclassifier__subsample": [0.8, 1.0]}),
}


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba)}


mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("tourism-wellness-package")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

best_name, best_model, best_cv, summary = None, None, -1.0, {}
for name, (clf, grid) in candidates.items():
    pipe = make_pipeline(preprocessor, clf)
    search = GridSearchCV(pipe, grid, cv=cv, n_jobs=-1, refit="f1",
                          scoring={"f1": "f1", "recall": "recall", "roc_auc": "roc_auc"})
    with mlflow.start_run(run_name=name):
        search.fit(Xtrain, ytrain)
        res = search.cv_results_
        for i, params in enumerate(res["params"]):          # log ALL tuned parameter sets
            with mlflow.start_run(run_name=f"{name}-trial-{i}", nested=True):
                mlflow.log_params({k.split("__")[1]: v for k, v in params.items()})
                mlflow.log_metrics({"cv_f1": res["mean_test_f1"][i], "cv_recall": res["mean_test_recall"][i],
                                    "cv_roc_auc": res["mean_test_roc_auc"][i]})
        best_params = {k.split("__")[1]: v for k, v in search.best_params_.items()}
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_cv_f1", search.best_score_)
        tr, te = evaluate(search.best_estimator_, Xtrain, ytrain), evaluate(search.best_estimator_, Xtest, ytest)
        mlflow.log_metrics({**{f"train_{k}": v for k, v in tr.items()}, **{f"test_{k}": v for k, v in te.items()}})
    print(f"\n=== {name} ===\nbest params: {best_params}\nCV F1: {search.best_score_:.4f}")
    print("test:", {k: round(v, 4) for k, v in te.items()})
    summary[name] = {"best_params": best_params, "cv_f1": search.best_score_,
                     **{f"train_{k}": v for k, v in tr.items()}, **{f"test_{k}": v for k, v in te.items()}}
    if search.best_score_ > best_cv:
        best_name, best_model, best_cv = name, search.best_estimator_, search.best_score_

print(f"\nBest model by CV F1: {best_name}")
print(classification_report(ytest, (best_model.predict_proba(Xtest)[:, 1] >= THRESHOLD).astype(int),
                            target_names=["No purchase", "Purchase"]))

OUT_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(best_model, OUT_DIR / "best_model.joblib")
(OUT_DIR / "metrics.json").write_text(json.dumps(
    {"best_model": best_name, "threshold": THRESHOLD, "candidates": summary}, indent=2, default=float))
print(f"Saved {OUT_DIR / 'best_model.joblib'}")
