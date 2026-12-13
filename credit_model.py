"""Credit approval: impute, encode, tune, calibrate, then apply a capacity policy.

The model ranks applications. The business sets the approval rate. A person
still sees the top reasons behind each decision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["income", "employment_years", "loan_amount", "loan_term_months",
           "existing_debt", "credit_history_months"]
CATEGORICAL = ["purpose", "housing"]
TARGET = "approved"


def build_pipeline() -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return Pipeline([
        ("prepare", ColumnTransformer([("num", numeric, NUMERIC),
                                       ("cat", categorical, CATEGORICAL)])),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])


def approval_threshold(probabilities: np.ndarray, capacity: float) -> float:
    """Threshold that approves roughly `capacity` share of applications."""
    return float(np.quantile(probabilities, 1 - capacity))


def reason_codes(pipeline: Pipeline, row: pd.DataFrame, top: int = 3) -> list[dict]:
    prepared = pipeline.named_steps["prepare"]
    model: LogisticRegression = pipeline.named_steps["model"]
    names = prepared.get_feature_names_out()
    values = prepared.transform(row)[0]
    contributions = model.coef_[0] * values
    order = np.argsort(np.abs(contributions))[::-1][:top]
    return [
        {
            "feature": str(names[i]).split("__", 1)[-1],
            "contribution": round(float(contributions[i]), 4),
            "direction": "supports approval" if contributions[i] > 0 else "supports rejection",
        }
        for i in order
    ]


def train(frame: pd.DataFrame, capacity: float = 0.80, seed: int = 11) -> dict:
    x_train, x_test, y_train, y_test = train_test_split(
        frame.drop(columns=["applicant_id", TARGET]), frame[TARGET],
        test_size=0.25, random_state=seed, stratify=frame[TARGET],
    )
    search = GridSearchCV(
        build_pipeline(),
        {"model__C": [0.05, 0.2, 1.0, 5.0], "model__solver": ["lbfgs"]},
        scoring="roc_auc",
        cv=StratifiedKFold(3, shuffle=True, random_state=seed),
        n_jobs=1,
    )
    search.fit(x_train, y_train)
    calibrated = CalibratedClassifierCV(search.best_estimator_, method="sigmoid", cv=3)
    calibrated.fit(x_train, y_train)
    base = calibrated.calibrated_classifiers_[0].estimator

    validation = calibrated.predict_proba(x_train)[:, 1]
    threshold = approval_threshold(validation, capacity)
    test_probabilities = calibrated.predict_proba(x_test)[:, 1]
    approved = test_probabilities >= threshold

    metrics = {
        "rows": int(len(frame)),
        "approval_rate_raw": round(float(frame[TARGET].mean()), 4),
        "missing_income": round(float(frame["income"].isna().mean()), 4),
        "best_params": search.best_params_,
        "cv_auc": round(float(search.best_score_), 4),
        "test_auc": round(float(roc_auc_score(y_test, test_probabilities)), 4),
        "capacity": capacity,
        "threshold": round(threshold, 4),
        "validation_approval_rate": round(float((validation >= threshold).mean()), 4),
        "test_approval_rate": round(float(approved.mean()), 4),
        "test_bad_rate_approved": round(float(1 - y_test[approved].mean()), 4),
        "test_bad_rate_all": round(float(1 - y_test.mean()), 4),
        "reasons_example": reason_codes(base, x_test.iloc[[0]]),
    }
    return {"metrics": metrics, "model": calibrated,
            "validation_probabilities": validation, "test_probabilities": test_probabilities}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/credit_apps.csv")
    parser.add_argument("--capacity", type=float, default=0.80)
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()
    result = train(pd.read_csv(args.data), args.capacity)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result["metrics"], indent=2), encoding="utf-8")
    print(json.dumps({k: result["metrics"][k] for k in
                      ["test_auc", "threshold", "test_approval_rate", "test_bad_rate_approved"]},
                     indent=2))


if __name__ == "__main__":
    main()
