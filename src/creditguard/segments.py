"""Bands used by the exploratory analysis, the fairness audit and the dashboard."""

import pandas as pd

from .features import build_features

STATUS_LABELS = {-2: "No spending", -1: "Paid in full", 0: "Carried balance", 1: "1 month late",
                 2: "2 months late", 3: "3+ months late"}
LIMIT_LABELS = ["Up to 50K", "50-100K", "100-200K", "200-300K", "Over 300K"]
USE_LABELS = ["None", "0-25%", "25-50%", "50-75%", "75-100%", "Over 100%"]
PAID_LABELS = ["Up to 3%", "3-6%", "6-20%", "20-60%", "Over 60%"]
AGE_LABELS = ["21-29", "30-39", "40-49", "50+"]


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, [20, 29, 39, 49, 120], labels=AGE_LABELS)


def add_segments(df: pd.DataFrame) -> pd.DataFrame:
    X = build_features(df)
    status = df["pay_status_1"].clip(upper=3).map(STATUS_LABELS)
    return df.assign(
        status_band=pd.Categorical(status, list(STATUS_LABELS.values()), ordered=True),
        limit_band=pd.cut(df.limit_bal / 1000, [0, 50, 100, 200, 300, 1e6], labels=LIMIT_LABELS),
        use_band=pd.cut(X.util_now, [-2, 0, 0.25, 0.5, 0.75, 1, 4], labels=USE_LABELS),
        paid_band=pd.cut(X.pay_ratio_avg, [-1, 0.03, 0.06, 0.2, 0.6, 1], labels=PAID_LABELS),
        age_band=age_band(df.age),
    )
