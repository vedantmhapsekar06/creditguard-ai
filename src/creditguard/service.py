"""Scoring and portfolio queries behind the API. Needs only the slim runtime dependencies."""

import json

import numpy as np
import pandas as pd
import xgboost as xgb

from . import config as c
from .data import load
from .features import FEATURE_NAMES, FEATURES, GROUPS, build_features
from .segments import add_segments

MIN_SEGMENT = 30  # smaller groups are too noisy to show a default rate for


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


class Scorer:
    def __init__(self) -> None:
        self.meta = json.loads((c.MODELS / "metadata.json").read_text())
        if self.meta["features"] != FEATURE_NAMES:
            raise RuntimeError("models/ was trained with different features; retrain.")
        self.booster = xgb.Booster(model_file=c.MODELS / "model.json")
        self.slope = self.meta["platt"]["slope"]
        self.intercept = self.meta["platt"]["intercept"]

    def contributions(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Base value and exact TreeSHAP values, in calibrated log-odds.

        XGBoost's built-in TreeSHAP gives the same numbers as shap.TreeExplainer (checked in
        tests/test_model.py) without shipping the shap package to production.
        """
        X = build_features(df)
        raw = self.booster.predict(xgb.DMatrix(X), pred_contribs=True).astype(float)
        return raw[:, -1] * self.slope + self.intercept, raw[:, :-1] * self.slope, X

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        margin = self.booster.predict(xgb.DMatrix(build_features(df)), output_margin=True)
        return sigmoid(self.slope * margin + self.intercept)

    def band(self, probability: float) -> str:
        return next(b["band"] for b in self.meta["bands"]
                    if probability < b["to"] or b["to"] >= 1)

    def assess(self, client: dict) -> dict:
        base, shap_values, X = self.contributions(pd.DataFrame([client]))
        values, row = shap_values[0], X.iloc[0]
        probability = float(sigmoid(base[0] + values.sum()))
        groups = dict.fromkeys(GROUPS, 0.0)
        for name, value in zip(FEATURE_NAMES, values, strict=True):
            groups[FEATURES[name].group] += float(value)
        reasons = [
            {"feature": n, "label": FEATURES[n].label, "group": FEATURES[n].group,
             "value": float(row[n]), "shap": float(v)}
            for n, v in zip(FEATURE_NAMES, values, strict=True)
        ]
        reasons.sort(key=lambda r: -abs(r["shap"]))
        percentile = int(np.searchsorted(self.meta["test_probabilities"], probability))
        return {
            "probability": probability,
            "band": self.band(probability),
            "flagged": probability >= self.meta["threshold"],
            "threshold": self.meta["threshold"],
            "percentile": min(percentile, 100),
            "base_probability": float(sigmoid(base[0])),
            "base_log_odds": float(base[0]),
            "groups": [{"group": g, "shap": v}
                       for g, v in sorted(groups.items(), key=lambda kv: -abs(kv[1]))],
            "reasons": reasons,
        }


class Portfolio:
    FILTERS = {"sex": "sex", "education": "education", "marriage": "marriage",
               "age": "age_band", "limit": "limit_band"}
    CHARTS = {"status": "status_band", "limit": "limit_band", "use": "use_band",
              "paid": "paid_band"}

    def __init__(self, scorer: Scorer) -> None:
        self.df = add_segments(load())
        self.test = self.df[self.df["split"] == "test"].set_index("id")
        self.test = self.test.assign(risk=scorer.predict(self.test))
        self.scorer = scorer

    def options(self) -> dict:
        out = {}
        for name, col in self.FILTERS.items():
            values = self.df[col]
            out[name] = (list(values.cat.categories) if hasattr(values, "cat")
                         else sorted(values.unique()))
        return out

    def _filter(self, df: pd.DataFrame, filters: dict) -> pd.DataFrame:
        for name, value in filters.items():
            if value:
                df = df[df[self.FILTERS[name]] == value]
        return df

    @staticmethod
    def _rate(group: pd.Series) -> float | None:
        return float(group.mean()) if len(group) >= MIN_SEGMENT else None

    def summary(self, filters: dict) -> dict:
        df = self._filter(self.df, filters)
        held_out = self._filter(self.test, filters)
        charts = {}
        for name, col in self.CHARTS.items():
            grouped = df.groupby(col, observed=False)[c.TARGET]
            charts[name] = [{"label": str(k), "clients": len(g), "rate": self._rate(g)}
                            for k, g in grouped]
        cells = [
            {"row": str(r), "col": str(k), "clients": len(g), "rate": self._rate(g)}
            for (r, k), g in df.groupby(["limit_band", "status_band"], observed=False)[c.TARGET]
        ]
        months = [
            {"month": c.MONTH_NAMES[m],
             "late": float((df[f"pay_status_{m}"] >= 1).mean()) if len(df) else 0.0,
             "late2": float((df[f"pay_status_{m}"] >= 2).mean()) if len(df) else 0.0}
            for m in reversed(c.MONTHS)
        ]
        band = held_out["risk"].map(self.scorer.band)
        return {
            "clients": len(df),
            "defaults": int(df[c.TARGET].sum()),
            "default_rate": self._rate(df[c.TARGET]),
            "overall_rate": float(self.df[c.TARGET].mean()),
            "median_limit": float(df["limit_bal"].median()) if len(df) else 0.0,
            "owed": float(df["bill_amt_1"].clip(lower=0).sum()),
            "owed_by_defaulters": float(
                df.loc[df[c.TARGET] == 1, "bill_amt_1"].clip(lower=0).sum()),
            "charts": charts, "heatmap": cells, "months": months,
            "holdout_clients": len(held_out),
            "bands": [
                {"band": b["band"], "clients": int((band == b["band"]).sum()),
                 "rate": self._rate(held_out.loc[band == b["band"], c.TARGET])}
                for b in self.scorer.meta["bands"]
            ],
        }

    def client(self, client_id: int) -> dict:
        """A hold-out client: inputs plus what really happened. KeyError if not held out."""
        row = self.test.loc[client_id]
        return {"id": client_id, "inputs": {k: int(row[k]) for k in c.RAW_INPUTS},
                "defaulted": bool(row[c.TARGET])}

    def random_client(self, band: str | None = None) -> dict:
        pool = self.test
        if band:
            pool = pool[pool["risk"].map(self.scorer.band) == band]
        return self.client(int(pool.sample(1).index[0]))
