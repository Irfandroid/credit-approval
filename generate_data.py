"""Synthetic credit-card applications with the messy parts left in."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def make(n: int = 1600, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    income = rng.lognormal(mean=10.2, sigma=0.45, size=n)     # ~27k USD
    employment = np.clip(rng.gamma(2.2, 2.4, n), 0, 30)
    loan = rng.uniform(1_000, 25_000, n)
    term = rng.choice([12, 24, 36, 48, 60], n, p=[0.1, 0.2, 0.35, 0.2, 0.15])
    debt = rng.uniform(0, 30_000, n)
    history = np.clip(rng.gamma(3.0, 30, n), 0, 400)
    purpose = rng.choice(
        ["car", "furniture", "education", "business", "medical", "vacation"],
        n, p=[0.25, 0.2, 0.1, 0.2, 0.1, 0.15],
    )
    housing = rng.choice(["own", "rent", "mortgage"], n, p=[0.35, 0.4, 0.25])

    burden = (loan + debt) / np.maximum(income, 1)
    purpose_risk = np.select(
        [purpose == "business", purpose == "vacation", purpose == "education"],
        [0.45, 0.35, 0.15], default=0.0,
    )
    logit = (
        5.7
        - 3.4 * burden
        + 0.07 * employment
        + 0.006 * history
        - 0.015 * term
        + purpose_risk
        + np.where(housing == "rent", -0.45, 0.0)
        + rng.normal(0, 0.22, n)
    )
    approved = (rng.random(n) < sigmoid(logit)).astype(int)
    frame = pd.DataFrame({
        "applicant_id": [f"A{1000 + i}" for i in range(n)],
        "income": np.round(income, 2),
        "employment_years": np.round(employment, 1),
        "loan_amount": np.round(loan, 2),
        "loan_term_months": term,
        "existing_debt": np.round(debt, 2),
        "credit_history_months": history.astype(int),
        "purpose": purpose,
        "housing": housing,
        "approved": approved,
    })
    missing = rng.choice(n, size=int(n * 0.06), replace=False)
    frame.loc[missing, "income"] = np.nan
    frame.loc[rng.choice(n, size=int(n * 0.03), replace=False), "employment_years"] = np.nan
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1600)
    parser.add_argument("--out", default="data/credit_apps.csv")
    args = parser.parse_args()
    frame = make(args.rows)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    print(f"wrote {len(frame)} rows to {path}; approval rate {frame.approved.mean():.3f}; "
          f"missing income {frame.income.isna().mean():.3f}")


if __name__ == "__main__":
    main()
