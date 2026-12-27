"""Turn six months of raw account history into model features.

Two properties of the raw data shape this file:

* The repayment status is not a scale. -2 is "no spending", -1 "paid in full", 0 "carried a
  balance", and only 1-8 count months of delay. Fed in as one number, -2 looks safer than 0,
  yet those clients default more often than the -1 group. So delay and account state are split.
* A payment made in month m settles the bill of month m+1 (the previous statement).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as c


@dataclass(frozen=True)
class Feature:
    label: str
    group: str
    money: bool = False  # log-scaled for the linear and kernel models
    trend: int = 0  # +1: may only raise risk, -1: may only lower it, 0: learned freely


DELAY, USE, PAID, LIMIT, STATE = (
    "Repayment delays", "Balances and credit use", "Payments made", "Credit limit",
    "Account activity",
)

FEATURES: dict[str, Feature] = {
    "limit_bal": Feature("Credit limit", LIMIT, money=True, trend=-1),
    **{f"delay_{m}": Feature(f"Months overdue in {c.MONTH_NAMES[m]}", DELAY, trend=1)
       for m in c.MONTHS},
    "max_delay": Feature("Longest delay in 6 months", DELAY, trend=1),
    "months_delayed": Feature("Number of months with a delay", DELAY, trend=1),
    "inactive_now": Feature("No spending in latest month", STATE),
    "paid_full_now": Feature("Paid in full in latest month", STATE),
    "months_inactive": Feature("Months without spending", STATE),
    "months_paid_full": Feature("Months paid in full", STATE),
    **{f"bill_amt_{m}": Feature(f"{c.MONTH_NAMES[m]} bill", USE, money=True) for m in c.MONTHS},
    "util_now": Feature("Share of limit used, latest", USE),
    "util_avg": Feature("Share of limit used, 6-month average", USE),
    "util_change": Feature("Change in limit use since April", USE),
    **{f"pay_amt_{m}": Feature(f"Payment made in {c.MONTH_NAMES[m]}", PAID, money=True, trend=-1)
       for m in c.MONTHS},
    "pay_total": Feature("Total paid in 6 months", PAID, money=True, trend=-1),
    "pay_ratio_now": Feature("Share of last bill paid", PAID, trend=-1),
    "pay_ratio_avg": Feature("Average share of bill paid", PAID, trend=-1),
    "months_unpaid": Feature("Months with a bill but no payment", PAID, trend=1),
}
FEATURE_NAMES = list(FEATURES)
GROUPS = [DELAY, USE, PAID, LIMIT, STATE]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Every feature uses only its own row, so nothing can leak between clients."""
    status = df[c.STATUS].to_numpy(float)
    bills = df[c.BILLS].to_numpy(float)
    paid = df[c.PAYMENTS].to_numpy(float)
    limit = df["limit_bal"].to_numpy(float)

    delay = np.clip(status, 0, None)
    use = np.clip(bills / limit[:, None], -1, 3)
    owed, settled = bills[:, 1:], paid[:, :5]
    has_bill = owed > 0
    # Nothing owed counts as fully paid.
    ratio = np.where(has_bill, np.clip(settled / np.where(has_bill, owed, 1), 0, 1), 1.0)

    out = {"limit_bal": limit}
    out |= {f"delay_{m}": delay[:, m - 1] for m in c.MONTHS}
    out |= {
        "max_delay": delay.max(axis=1),
        "months_delayed": (delay > 0).sum(axis=1),
        "inactive_now": status[:, 0] == -2,
        "paid_full_now": status[:, 0] == -1,
        "months_inactive": (status == -2).sum(axis=1),
        "months_paid_full": (status == -1).sum(axis=1),
        "util_now": use[:, 0],
        "util_avg": use.mean(axis=1),
        "util_change": use[:, 0] - use[:, 5],
        "pay_total": paid.sum(axis=1),
        "pay_ratio_now": ratio[:, 0],
        "pay_ratio_avg": ratio.mean(axis=1),
        "months_unpaid": (has_bill & (settled == 0)).sum(axis=1),
    }
    out |= {f"bill_amt_{m}": bills[:, m - 1] for m in c.MONTHS}
    out |= {f"pay_amt_{m}": paid[:, m - 1] for m in c.MONTHS}
    return pd.DataFrame(out, index=df.index)[FEATURE_NAMES].astype(float)
