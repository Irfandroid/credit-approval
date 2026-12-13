# Credit card approval

A calibrated approval model with a capacity policy and three reason codes per applicant.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py          # http://127.0.0.1:8792
pytest -q
```

## What it shows

- Grid-searched logistic regression with class balancing.
- Median and most-frequent imputation fitted inside the pipeline.
- Threshold from validation probabilities, so the test split is untouched.
- Top three reason codes per applicant, with direction.

## Result

| Metric | Value |
|---|---|
| Test ROC AUC | 0.892 |
| Approval rate | 78.8% at 80% capacity |
| Rejected rate among approved | 7.9% |
| Missing income | 6% of rows |

Part of [AI Portfolio Lab](https://github.com/Irfandroid/ai-portfolio-lab). MIT licensed.
