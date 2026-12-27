"""Exploratory analysis. Writes figures to reports/figures and returns the tables behind them."""

import numpy as np
import pandas as pd

from . import config as c
from .data import load
from .features import FEATURES, build_features
from .plots import AXIS, BLUE, MUTED, ORANGE, plt, save
from .segments import add_segments


def rate_by(df: pd.DataFrame, key) -> pd.DataFrame:
    """Client count and default rate with a 95% interval for each value of `key`."""
    out = df.groupby(key, observed=True)[c.TARGET].agg(["size", "mean"])
    out.columns = ["clients", "default_rate"]
    out["ci95"] = 1.96 * np.sqrt(out.default_rate * (1 - out.default_rate) / out.clients)
    return out


def _bars(ax, table: pd.DataFrame, title: str, overall: float) -> None:
    x = np.arange(len(table))
    ax.bar(x, table.default_rate, width=0.5, color=BLUE, yerr=table.ci95,
           error_kw={"ecolor": MUTED, "elinewidth": 1})
    ax.axhline(overall, color=MUTED, lw=1.5, ls=(0, (4, 3)))
    ax.set_xticks(x, [str(v) for v in table.index])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x", visible=False)
    ax.set_title(title)


def run() -> dict[str, pd.DataFrame]:
    """Uses training clients only, so the hold-out stays unseen while features are designed."""
    df = add_segments(load().query("split == 'train'"))
    X = build_features(df)
    overall = df[c.TARGET].mean()
    tables = {}

    counts = df[c.TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 1.9))
    ax.barh(["Paid", "Defaulted"], counts, height=0.45, color=[BLUE, ORANGE])
    for i, n in enumerate(counts):
        ax.text(n + 150, i, f"{n:,} ({n / len(df):.0%})", va="center")
    ax.set_xlim(0, counts.max() * 1.2)
    ax.grid(axis="y", visible=False)
    ax.set_title("About one client in five defaults")
    save(fig, "eda_target_balance")

    tables["status"] = rate_by(df, "status_band")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    _bars(ax, tables["status"], "Default rate jumps at two months late", overall)
    ax.text(0, overall + 0.01, f"All clients {overall:.0%}", color=MUTED, ha="center")
    save(fig, "eda_repayment_status")

    cuts = {"limit_band": "Credit limit (NT$)", "use_band": "Share of limit used",
            "paid_band": "Average share of bill paid"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (name, title) in zip(axes, cuts.items(), strict=True):
        tables[name] = rate_by(df, name)
        _bars(ax, tables[name], title, overall)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    save(fig, "eda_financial_drivers")

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    demo = {"sex": "Sex", "education": "Education", "marriage": "Marital status", "age_band": "Age"}
    for ax, (name, title) in zip(axes, demo.items(), strict=True):
        tables[name] = rate_by(df, name)
        _bars(ax, tables[name], title, overall)
        ax.tick_params(axis="x", labelsize=8, rotation=20 if name == "education" else 0)
    fig.tight_layout()
    save(fig, "eda_demographics")

    corr = X.assign(default=df[c.TARGET]).corr("spearman")["default"].drop("default")
    corr = corr.reindex(corr.abs().sort_values().index)[-15:]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh([FEATURES[n].label for n in corr.index], corr, height=0.55,
            color=[ORANGE if v > 0 else BLUE for v in corr])
    ax.axvline(0, color=AXIS, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_title("Rank correlation with default (orange raises, blue lowers)")
    save(fig, "eda_correlations")
    tables["correlation"] = corr[::-1].to_frame("spearman")

    bills = df[c.BILLS].corr("spearman")
    tables["bill_correlation"] = bills
    return tables


if __name__ == "__main__":
    for name, table in run().items():
        print(f"\n[{name}]\n{table.round(3)}")
