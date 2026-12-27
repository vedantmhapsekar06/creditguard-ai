"""Bayesian search over XGBoost settings, with or without monotone constraints.

The constrained search only allows models in which a longer delay can never lower the risk and
a larger payment can never raise it, so that explanations and what-if results stay sensible.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import optuna
from xgboost import XGBClassifier

from . import config as c
from .compare import OOF_DIR, folds, raw_score
from .data import load
from .evaluate import rank_metrics
from .features import FEATURES, build_features

CONSTRAINTS = {name: f.trend for name, f in FEATURES.items() if f.trend}


def make_xgb(params: dict, monotone: bool) -> XGBClassifier:
    return XGBClassifier(
        **params, monotone_constraints=CONSTRAINTS if monotone else None,
        tree_method="hist", random_state=c.SEED, n_jobs=1,
    )


def cross_validate(params: dict, monotone: bool, X, y) -> tuple[np.ndarray, list[dict]]:
    splits = folds(X, y)

    def run(split):
        train, valid = split
        model = make_xgb(params, monotone).fit(X.iloc[train], y[train])
        return raw_score(model, X.iloc[valid])

    with ThreadPoolExecutor(c.N_FOLDS) as pool:
        scores = list(pool.map(run, splits))
    oof = np.zeros(len(y))
    for (_, valid), score in zip(splits, scores, strict=True):
        oof[valid] = score
    return oof, [rank_metrics(y[v], s) for (_, v), s in zip(splits, scores, strict=True)]


def summarise(per_fold: list[dict]) -> dict:
    out = {}
    for metric in per_fold[0]:
        values = [f[metric] for f in per_fold]
        out |= {metric: float(np.mean(values)), f"{metric}_std": float(np.std(values))}
    return out


def tune(monotone: bool, trials: int) -> dict:
    df = load().query("split == 'train'")
    X, y = build_features(df), df[c.TARGET].to_numpy()

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 700, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.1, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 60, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 30, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 3.0),
        }
        return summarise(cross_validate(params, monotone, X, y)[1])["pr_auc"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=c.SEED)
    )
    study.optimize(objective, n_trials=trials)

    oof, per_fold = cross_validate(study.best_params, monotone, X, y)
    tag = "monotone" if monotone else "free"
    np.save(OOF_DIR / f"tuned_{tag}.npy", oof)
    result = {"monotone": monotone, "trials": trials, "params": study.best_params,
              **summarise(per_fold)}
    (OOF_DIR / f"tuned_{tag}.json").write_text(json.dumps(result, indent=1))
    print(tag, json.dumps(result))
    return result


def chosen() -> tuple[dict, np.ndarray, dict]:
    """The model to ship, its out-of-fold scores, and both search results.

    One-standard-error rule: prefer the constrained model unless the free one beats it by more
    than the standard error of the cross-validated PR-AUC.
    """
    both = {t: json.loads((OOF_DIR / f"tuned_{t}.json").read_text()) for t in ("free", "monotone")}
    standard_error = both["free"]["pr_auc_std"] / np.sqrt(c.N_FOLDS)
    keep = both["free"]["pr_auc"] - both["monotone"]["pr_auc"] <= standard_error
    tag = "monotone" if keep else "free"
    return both[tag], np.load(OOF_DIR / f"tuned_{tag}.npy"), both


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monotone", action="store_true")
    parser.add_argument("--trials", type=int, default=40)
    args = parser.parse_args()
    tune(args.monotone, args.trials)
