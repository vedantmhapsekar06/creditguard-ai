"""FastAPI app: JSON endpoints plus the static dashboard."""

import json
from functools import lru_cache
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from . import config as c
from .service import Portfolio, Scorer

Status = Annotated[int, Field(ge=-2, le=8)]
Bill = Annotated[float, Field(ge=-1_000_000, le=10_000_000, allow_inf_nan=False)]
Paid = Annotated[float, Field(ge=0, le=10_000_000, allow_inf_nan=False)]


class Client(BaseModel):
    """Six months of account history. Month 1 is the latest statement. Amounts in NT$."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "limit_bal": 120000, "pay_status": [2, 0, 0, 0, 0, 0],
        "bill_amt": [60000, 58000, 55000, 52000, 50000, 48000],
        "pay_amt": [0, 2500, 2500, 2500, 2500, 2500],
    }})

    limit_bal: float = Field(ge=1_000, le=10_000_000, allow_inf_nan=False)
    pay_status: list[Status] = Field(
        min_length=6, max_length=6,
        description="-2 no spending, -1 paid in full, 0 carried a balance, 1-8 months overdue",
    )
    bill_amt: list[Bill] = Field(min_length=6, max_length=6)
    pay_amt: list[Paid] = Field(min_length=6, max_length=6)

    def to_row(self) -> dict:
        row = {"limit_bal": self.limit_bal}
        for prefix in ("pay_status", "bill_amt", "pay_amt"):
            row |= {f"{prefix}_{i}": v for i, v in enumerate(getattr(self, prefix), start=1)}
        return row


@lru_cache
def scorer() -> Scorer:
    return Scorer()


@lru_cache
def portfolio() -> Portfolio:
    return Portfolio(scorer())


@lru_cache
def results() -> dict:
    return json.loads((c.REPORTS / "results.json").read_text())


app = FastAPI(
    title="CreditGuard AI", version=__version__,
    description="Credit card default risk with explanations. A portfolio demo, not credit advice.",
)
app.add_middleware(GZipMiddleware, minimum_size=2000)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "model_trained_on": scorer().meta["trained_on"]}


@app.get("/api/results")
def get_results() -> dict:
    """Cross-validation, hold-out, SHAP and fairness numbers from the last training run."""
    return results() | {"model": {k: scorer().meta[k] for k in
                                  ("threshold", "cost_ratio", "bands", "trained_on", "monotone")}}


@app.get("/api/portfolio/options")
def portfolio_options() -> dict:
    return portfolio().options()


@app.get("/api/portfolio")
def get_portfolio(sex: str = "", education: str = "", marriage: str = "", age: str = "",
                  limit: str = "") -> dict:
    filters = {"sex": sex, "education": education, "marriage": marriage, "age": age,
               "limit": limit}
    options = portfolio().options()
    for name, value in filters.items():
        if value and value not in options[name]:
            raise HTTPException(422, f"Unknown {name}: use one of {options[name]}")
    return portfolio().summary(filters)


@app.get("/api/clients/random")
def random_client(band: str = "") -> dict:
    if band and band not in {b["band"] for b in scorer().meta["bands"]}:
        raise HTTPException(422, "Unknown risk band")
    return portfolio().random_client(band or None)


@app.get("/api/clients/{client_id}")
def get_client(client_id: int) -> dict:
    try:
        return portfolio().client(client_id)
    except KeyError:
        raise HTTPException(404, "Not a hold-out client") from None


@app.post("/api/predict")
def predict(client: Client) -> dict:
    """Calibrated default probability for next month, with SHAP reasons."""
    return scorer().assess(client.to_row())


app.mount("/", StaticFiles(directory=c.WEB, html=True), name="web")
