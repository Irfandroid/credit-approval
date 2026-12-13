"""Credit approval with a capacity policy and reason codes.

Run: python app.py  ->  http://127.0.0.1:8792
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import credit_model  # noqa: E402
import ui  # noqa: E402
import weblab  # noqa: E402

REPO = "https://github.com/Irfandroid/ai-lab-credit-approval"
FIELDS = [
    {"name": "income", "label": "Income (USD)", "value": 27000, "min": 0},
    {"name": "employment_years", "label": "Employment years", "value": 4, "min": 0, "step": 0.5},
    {"name": "loan_amount", "label": "Loan amount", "value": 8000, "min": 0},
    {"name": "loan_term_months", "label": "Term (months)", "value": 36, "min": 6, "max": 120},
    {"name": "existing_debt", "label": "Existing debt", "value": 6000, "min": 0},
    {"name": "credit_history_months", "label": "Credit history (months)", "value": 90, "min": 0, "max": 600},
    {"name": "purpose", "label": "Purpose", "type": "select",
     "options": ["car", "furniture", "education", "business", "medical", "vacation"], "value": "car"},
    {"name": "housing", "label": "Housing", "type": "select",
     "options": ["mortgage", "own", "rent"], "value": "mortgage"},
    {"name": "capacity", "label": "Capacity (approve top share)", "value": 0.8, "min": 0.6, "max": 0.95, "step": 0.01},
]


@lru_cache(maxsize=1)
def trained():
    frame = pd.read_csv(ROOT / "data" / "credit_apps.csv")
    return credit_model.train(frame)


def handler(values: dict) -> dict:
    bundle = trained()
    row = pd.DataFrame([{
        "income": float(values["income"]),
        "employment_years": float(values["employment_years"]),
        "loan_amount": float(values["loan_amount"]),
        "loan_term_months": int(float(values["loan_term_months"])),
        "existing_debt": float(values["existing_debt"]),
        "credit_history_months": int(float(values["credit_history_months"])),
        "purpose": values["purpose"],
        "housing": values["housing"],
    }])
    capacity = float(values["capacity"])
    probability = float(bundle["model"].predict_proba(row)[0, 1])
    threshold = float(pd.Series(bundle["validation_probabilities"]).quantile(1 - capacity))
    approved = probability >= threshold
    base = bundle["model"].calibrated_classifiers_[0].estimator
    reasons = credit_model.reason_codes(base, row)
    reason_html = "".join(
        f'<li><span>{ui.esc(item["feature"])}</span><b class="{"pos" if item["contribution"] >= 0 else "neg"}">'
        f'{ui.esc(item["direction"])}</b></li>' for item in reasons)
    result = f"""
      <div class="big">{probability:.1%} <small>approval probability</small></div>
      <p style="margin:8px 0 0">{ui.badge("approved" if approved else "declined", "ok" if approved else "bad")}</p>
      <p class="small" style="margin-top:6px">Capacity {capacity:.0%} · threshold {threshold:.3f} · test AUC {bundle["metrics"]["test_auc"]:.3f}</p>
      <ul class="factors">{reason_html}</ul>"""
    evidence = [("Test AUC", f'{bundle["metrics"]["test_auc"]:.3f}'),
                ("Capacity", f"{capacity:.0%}"),
                ("Bad rate at 80%", f'{bundle["metrics"]["test_bad_rate_approved"]:.1%}'),
                ("Reasons", "3 per applicant")]
    return {"result": result, "evidence": evidence,
            "note": "Capacity moves the threshold, not the model. The threshold comes from validation probabilities, so the test split stays untouched."}


app: FastAPI = weblab.build_app(
    number="02", level="Beginner", title="Credit card approval",
    summary="A calibrated risk model, a business capacity rule, and three reason codes per applicant. Missing income and categorical fields are handled inside the pipeline.",
    stack=["scikit-learn", "calibration", "policy"],
    repo=REPO, fields=FIELDS, handler=handler,
    evidence=[("Test AUC", "0.892"), ("Capacity", "80% default"), ("Bad rate", "7.9% at 80%"), ("Reasons", "3 per applicant")],
    note="The model ranks; the capacity rule decides. Age is excluded from the feature set.",
    action="Run decision", port=8792,
)

if __name__ == "__main__":
    weblab.serve(app, 8792)
