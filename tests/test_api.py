import pytest
from fastapi.testclient import TestClient

from creditguard.api import Client, app

http = TestClient(app)
EXAMPLE = Client.model_config["json_schema_extra"]["example"]


def test_predict_explains_its_score():
    body = http.post("/api/predict", json=EXAMPLE).json()
    assert 0 < body["probability"] < 1
    assert body["flagged"] == (body["probability"] >= body["threshold"])
    by_group = sum(g["shap"] for g in body["groups"])
    assert by_group == pytest.approx(sum(r["shap"] for r in body["reasons"]))


@pytest.mark.parametrize("change", [
    {"limit_bal": 0}, {"pay_status": [9, 0, 0, 0, 0, 0]}, {"pay_amt": [-1, 0, 0, 0, 0, 0]},
    {"bill_amt": [1, 2]}, {"sex": "Male"},
])
def test_bad_input_is_rejected(change):
    assert http.post("/api/predict", json=EXAMPLE | change).status_code == 422


def test_portfolio_filters():
    everyone = http.get("/api/portfolio").json()
    women = http.get("/api/portfolio", params={"sex": "Female"}).json()
    men = http.get("/api/portfolio", params={"sex": "Male"}).json()
    assert everyone["clients"] == women["clients"] + men["clients"]
    assert http.get("/api/portfolio", params={"sex": "x"}).status_code == 422


def test_small_segments_hide_their_rate():
    narrow = {"sex": "Male", "marriage": "Other", "age": "50+", "education": "Other"}
    body = http.get("/api/portfolio", params=narrow).json()
    assert body["clients"] < 30 and body["default_rate"] is None


def test_only_holdout_clients_can_be_loaded():
    loaded = http.get("/api/clients/random", params={"band": "Very high"}).json()
    again = http.get(f"/api/clients/{loaded['id']}").json()
    assert again == loaded
    assert http.get("/api/clients/999999").status_code == 404


def test_dashboard_and_results_are_served():
    assert "CreditGuard" in http.get("/").text
    assert http.get("/api/results").json()["model"]["threshold"] > 0
    assert http.get("/api/health").json()["status"] == "ok"
