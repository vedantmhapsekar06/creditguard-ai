"""Fit the shipped model, score the hold-out once, and write every number the reports use."""

import json
from datetime import date

import numpy as np
import pandas as pd
import shap
import xgboost

from . import config as c
from .compare import MODELS, OOF_DIR, STRATEGIES, best_strategy
from .data import load
from .evaluate import (
    GRID,
    bootstrap_ci,
    brier,
    cheapest_threshold,
    fit_platt,
    rank_metrics,
    reliability,
    sigmoid,
    threshold_metrics,
)
from .features import FEATURE_NAMES, FEATURES, GROUPS, build_features
from .plots import AQUA, AXIS, BLUE, MUTED, ORANGE, YELLOW, plt, save
from .segments import age_band
from .tune import chosen, cross_validate, make_xgb, summarise

FINAL = "CreditGuard (tuned XGBoost)"


def curves(y, prob) -> dict:
    """ROC and precision-recall points, thinned for the dashboard."""
    from sklearn.metrics import precision_recall_curve, roc_curve

    fpr, tpr, _ = roc_curve(y, prob)
    precision, recall, _ = precision_recall_curve(y, prob)
    grid = np.linspace(0, 1, 101)
    roc = np.interp(grid, fpr, tpr)
    pr = np.interp(grid, recall[::-1], precision[::-1])
    return {"x": grid.round(3).tolist(), "tpr": roc.round(4).tolist(),
            "precision": pr.round(4).tolist()}


def fairness(test: pd.DataFrame, prob: np.ndarray, threshold: float) -> dict:
    y = test[c.TARGET].to_numpy()
    keys = {"sex": test.sex, "age": age_band(test.age), "education": test.education,
            "marriage": test.marriage}
    out = {}
    for name, key in keys.items():
        out[name] = []
        for value in sorted(key.unique()):
            m = (key == value).to_numpy()
            t = threshold_metrics(y[m], prob[m], threshold)
            out[name].append({
                "value": str(value), "clients": int(m.sum()), "default_rate": float(y[m].mean()),
                "mean_risk": float(prob[m].mean()), "flagged": t["flagged"],
                "recall": t["recall"], "false_alarm_rate": t["fp"] / (t["fp"] + t["tn"]),
                "roc_auc": rank_metrics(y[m], prob[m])["roc_auc"],
            })
    return out


def ablation(params: dict, monotone: bool, train: pd.DataFrame, X, y) -> list[dict]:
    """What sensitive attributes, and the engineered features, are worth in cross-validation."""
    demo = pd.get_dummies(train[c.DEMOGRAPHICS], dtype=float)
    raw = [f"bill_amt_{m}" for m in c.MONTHS] + [f"pay_amt_{m}" for m in c.MONTHS]
    raw = ["limit_bal", *raw]
    raw_X = pd.concat([X[raw], train[c.STATUS].astype(float)], axis=1)
    variants = [
        ("Shipped feature set", X, monotone),
        ("Plus sex, age, education, marital status", X.join(demo), False),
        ("Shipped features, no constraints", X, False),
        ("Raw columns only", raw_X, False),
    ]
    return [{"variant": name, **summarise(cross_validate(params, mono, data, y)[1])}
            for name, data, mono in variants]


def explain(model, X: pd.DataFrame, slope: float) -> tuple[dict, np.ndarray]:
    """Global SHAP view on the hold-out. Values are in calibrated log-odds."""
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X) * slope
    order = np.argsort(np.abs(values).mean(0))[::-1]
    group_of = np.array([FEATURES[n].group for n in FEATURE_NAMES])
    grouped = {g: values[:, group_of == g].sum(1) for g in GROUPS}

    rng = np.random.default_rng(c.SEED)
    sample = rng.choice(len(X), 700, replace=False)
    top = [FEATURE_NAMES[i] for i in order[:8]]
    summary = {
        "features": [{"name": FEATURE_NAMES[i], "label": FEATURES[FEATURE_NAMES[i]].label,
                      "group": FEATURES[FEATURE_NAMES[i]].group,
                      "importance": float(np.abs(values[:, i]).mean())} for i in order],
        "groups": [{"group": g, "importance": float(np.abs(v).mean())}
                   for g, v in sorted(grouped.items(), key=lambda kv: -np.abs(kv[1]).mean())],
        "dependence": {n: {"x": X[n].iloc[sample].round(4).tolist(),
                           "shap": values[sample, FEATURE_NAMES.index(n)].round(4).tolist()}
                       for n in top},
    }
    labels = [FEATURES[n].label for n in FEATURE_NAMES]
    shap.summary_plot(values, X, feature_names=labels, max_display=15, show=False,
                      plot_size=(9, 6), cmap=shap.plots.colors.red_blue)
    plt.gca().set_xlabel("SHAP value (push on the log-odds of default)")
    save(plt.gcf(), "shap_beeswarm")
    return summary, values


def draw(y, probs: dict, results: dict, threshold: float) -> None:
    colours = dict(zip(probs, [BLUE, ORANGE, AQUA, YELLOW, MUTED], strict=False))
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    for name in probs:
        curve = results["curves"][name]
        axes[0].plot(curve["x"], curve["tpr"], color=colours[name], label=name)
        axes[1].plot(curve["x"][1:], curve["precision"][1:], color=colours[name], label=name)
    axes[0].plot([0, 1], [0, 1], color=AXIS, lw=1)
    axes[0].set(title="ROC, hold-out clients", xlabel="False alarm rate", ylabel="Recall")
    axes[1].set(title="Precision and recall", xlabel="Recall", ylabel="Precision")
    axes[0].legend(fontsize=8)
    rel = results["calibration"]
    axes[2].plot([0, 0.8], [0, 0.8], color=AXIS, lw=1)
    axes[2].plot([r["predicted"] for r in rel], [r["observed"] for r in rel], "o-", color=BLUE)
    axes[2].set(title="Calibration of the shipped model", xlabel="Predicted risk",
                ylabel="Observed default rate")
    fig.tight_layout()
    save(fig, "model_curves")

    t = results["test"]["at_threshold"]
    cells = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cells / cells.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1.3)
    for (i, j), n in np.ndenumerate(cells):
        share = n / cells[i].sum()
        ax.text(j, i, f"{n:,}\n{share:.0%}", ha="center", va="center",
                color="white" if share > 0.7 else "#191919")
    ax.set_xticks([0, 1], ["Cleared", "Flagged"])
    ax.set_yticks([0, 1], ["Paid", "Defaulted"])
    ax.grid(False)
    ax.set_title(f"Hold-out decisions at {threshold:.0%} risk")
    save(fig, "confusion_matrix")


def main() -> None:
    df = load()
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    X, y = build_features(train), train[c.TARGET].to_numpy()
    X_test, y_test = build_features(test), test[c.TARGET].to_numpy()

    settings, oof, searches = chosen()
    params, monotone = settings["params"], settings["monotone"]
    slope, intercept = fit_platt(y, oof)
    oof_prob = sigmoid(slope * oof + intercept)
    threshold = cheapest_threshold(y, oof_prob, c.COST_RATIO)

    # One thread on purpose: with more, rounding differs and the model changes between machines.
    model = make_xgb(params, monotone).fit(X, y)
    margin = model.predict(X_test, output_margin=True)
    probs = {FINAL: sigmoid(slope * margin + intercept)}
    for name, label in MODELS.items():
        a, b = fit_platt(y, np.load(OOF_DIR / f"{name}_{best_strategy(name)['strategy']}.npy"))
        probs[label] = sigmoid(a * np.load(OOF_DIR / f"{name}_test.npy") + b)

    cv = [row for name in MODELS for row in json.loads((OOF_DIR / f"{name}.json").read_text())]
    rule = (test["pay_status_1"] >= 2).to_numpy().astype(float)
    results = {
        "data": {
            "clients": len(df), "train": len(train), "test": len(test),
            "default_rate": float(df[c.TARGET].mean()), "features": len(FEATURE_NAMES),
        },
        "cv": [{**r, "label": MODELS[r["model"]], "strategy_label": STRATEGIES[r["strategy"]]}
               for r in cv],
        "tuning": searches | {"chosen": "monotone" if monotone else "free"},
        "test": {
            "models": [{"label": label, **rank_metrics(y_test, p), "brier": brier(y_test, p),
                        **{k: v for k, v in threshold_metrics(
                            y_test, p, threshold).items() if k in ("precision", "recall", "f1")}}
                       for label, p in probs.items()],
            "ci": bootstrap_ci(y_test, probs[FINAL]),
            "at_threshold": threshold_metrics(y_test, probs[FINAL], threshold),
            "at_half": threshold_metrics(y_test, probs[FINAL], 0.5),
            "rule_two_months_late": threshold_metrics(y_test, rule, 0.5),
        },
        "thresholds": [threshold_metrics(y_test, probs[FINAL], t) for t in GRID],
        "curves": {label: curves(y_test, p) for label, p in probs.items() if label != "XGBoost"},
        "calibration": reliability(y_test, probs[FINAL]),
        "fairness": fairness(test, probs[FINAL], threshold),
        "ablation": ablation(params, monotone, train, X, y),
    }
    # "Moderate" ends where the review threshold starts, so bands and decisions always agree.
    edges = [("Low", c.LOW_RISK), ("Moderate", threshold), ("High", c.VERY_HIGH_RISK),
             ("Very high", 1.01)]
    bands, low = [], 0.0
    for band, high in edges:
        m = (probs[FINAL] >= low) & (probs[FINAL] < high)
        bands.append({"band": band, "from": low, "to": min(high, 1.0), "clients": int(m.sum()),
                      "default_rate": float(y_test[m].mean())})
        low = high
    results["bands"] = bands
    results["shap"], _ = explain(model, X_test, slope)

    c.MODELS.mkdir(exist_ok=True)
    model.get_booster().save_model(c.MODELS / "model.json")
    (c.MODELS / "metadata.json").write_text(json.dumps({
        "trained_on": date.today().isoformat(), "xgboost": xgboost.__version__,
        "features": FEATURE_NAMES, "params": params, "monotone": monotone,
        "platt": {"slope": slope, "intercept": intercept},
        "threshold": threshold, "cost_ratio": c.COST_RATIO,
        "bands": [{k: b[k] for k in ("band", "from", "to")} for b in bands],
        "test_probabilities": np.quantile(probs[FINAL], np.linspace(0, 1, 101)).round(5).tolist(),
    }, indent=2))
    (c.REPORTS / "results.json").write_text(json.dumps(results, indent=1))
    draw(y_test, {k: v for k, v in probs.items() if k != "XGBoost"}, results, threshold)

    brief = {k: results["test"][k] for k in ("models", "ci", "at_threshold", "at_half",
                                             "rule_two_months_late")}
    print(json.dumps(brief, indent=1))
    for key in ("ablation", "bands", "calibration", "fairness"):
        print(key, json.dumps(results[key]))
    print("platt", slope, intercept, "groups", results["shap"]["groups"])
    print([f["label"] for f in results["shap"]["features"][:10]])


if __name__ == "__main__":
    main()
