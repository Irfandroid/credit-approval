from pathlib import Path

import pandas as pd
import pytest

from credit_model import TARGET, approval_threshold, train


@pytest.fixture(scope="module")
def result():
    frame = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "credit_apps.csv")
    return train(frame)


def test_metrics_are_within_the_policy(result):
    metrics = result["metrics"]
    assert metrics["test_auc"] > 0.80
    assert 0.74 <= metrics["test_approval_rate"] <= 0.84
    assert metrics["test_bad_rate_approved"] < metrics["test_bad_rate_all"]
    assert metrics["best_params"]["model__C"] in {0.05, 0.2, 1.0, 5.0}


def test_reason_codes_are_explainable(result):
    reasons = result["metrics"]["reasons_example"]
    assert len(reasons) == 3
    assert all({"feature", "contribution", "direction"} == set(item) for item in reasons)
    assert all(item["direction"] in {"supports approval", "supports rejection"} for item in reasons)


def test_threshold_matches_capacity():
    assert approval_threshold(pd.Series([0.1, 0.2, 0.9]).to_numpy(), 0.5) == pytest.approx(0.2)


def test_missing_income_is_handled(result):
    frame = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "credit_apps.csv")
    assert frame["income"].isna().any()
    scored = result["model"].predict_proba(frame.drop(columns=["applicant_id", TARGET]))
    assert scored.shape[0] == len(frame)
