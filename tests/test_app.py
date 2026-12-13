from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "Credit card approval" in response.text

def test_decision_has_reasons():
    response = client.post("/run", data={
        "income": 27000, "employment_years": 4, "loan_amount": 8000,
        "loan_term_months": 36, "existing_debt": 6000, "credit_history_months": 90,
        "purpose": "car", "housing": "mortgage", "capacity": 0.8,
    })
    assert response.status_code == 200
    assert "approval probability" in response.text
    assert "supports approval" in response.text or "supports rejection" in response.text
