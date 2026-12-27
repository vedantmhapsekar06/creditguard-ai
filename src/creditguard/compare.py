"""Cross-validated comparison of four model families and three ways to treat imbalance.

Only training clients are used. Out-of-fold scores are saved for calibration later on.
"""

import argparse
import json
import time

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from . import config as c
from .data import load
from .evaluate import rank_metrics
from .features import FEATURES, build_features

MODELS = {"logreg": "Logistic Regression", "rf": "Random Forest", "svm": "SVM (RBF)",
          "xgb": "XGBoost"}
STRATEGIES = {"none": "No treatment", "weights": "Class weights", "smote": "SMOTE"}
OOF_DIR = c.MODELS / "oof"


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def preprocessor() -> ColumnTransformer:
    """Log-scale money, then standardise. SMOTE and the SVM need comparable distances."""
    money = [n for n, f in FEATURES.items() if f.money]
    rest = [n for n, f in FEATURES.items() if not f.money]
    log = FunctionTransformer(signed_log, feature_names_out="one-to-one")
    return ColumnTransformer(
        [("money", make_pipeline(log, StandardScaler()), money), ("rest", StandardScaler(), rest)]
    )


def make_model(name: str, strategy: str, pos_weight: float) -> Pipeline:
    weighted = strategy == "weights"
    cw = "balanced" if weighted else None
    estimator = {
        "logreg": lambda: LogisticRegression(C=1.0, max_iter=2000, class_weight=cw),
        "rf": lambda: RandomForestClassifier(
            n_estimators=400, min_samples_leaf=10, max_features="sqrt", class_weight=cw,
            random_state=c.SEED, n_jobs=1),
        "svm": lambda: SVC(C=1.0, gamma="scale", class_weight=cw, cache_size=800),
        "xgb": lambda: XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight if weighted else 1.0,
            random_state=c.SEED, n_jobs=1),
    }[name]()
    steps = [("prep", preprocessor())]
    if strategy == "smote":  # inside the pipeline: applied to training folds only
        steps.append(("smote", SMOTE(random_state=c.SEED)))
    return Pipeline([*steps, ("model", estimator)])


def raw_score(model, X) -> np.ndarray:
    """Log-odds where the model has probabilities, margin distance for the SVM."""
    if hasattr(model, "predict_proba"):
        p = np.clip(model.predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))
    return model.decision_function(X)


def folds(X, y):
    return list(StratifiedKFold(c.N_FOLDS, shuffle=True, random_state=c.SEED).split(X, y))


def _fit_fold(name, strategy, X, y, train, valid):
    start = time.perf_counter()
    pos_weight = float((y[train] == 0).sum() / (y[train] == 1).sum())
    model = make_model(name, strategy, pos_weight).fit(X.iloc[train], y[train])
    return raw_score(model, X.iloc[valid]), time.perf_counter() - start


def compare(name: str, jobs: int = 4) -> list[dict]:
    df = load().query("split == 'train'")
    X, y = build_features(df), df[c.TARGET].to_numpy()
    splits = folds(X, y)
    work = [(s, k) for s in STRATEGIES for k in range(c.N_FOLDS)]
    done = Parallel(n_jobs=jobs)(
        delayed(_fit_fold)(name, s, X, y, *splits[k]) for s, k in work
    )
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for strategy in STRATEGIES:
        oof, per_fold, seconds = np.zeros(len(y)), [], []
        for (s, k), (score, took) in zip(work, done, strict=True):
            if s == strategy:
                oof[splits[k][1]] = score
                per_fold.append(rank_metrics(y[splits[k][1]], score))
                seconds.append(took)
        np.save(OOF_DIR / f"{name}_{strategy}.npy", oof)
        row = {"model": name, "strategy": strategy, "fit_seconds": float(np.mean(seconds))}
        for metric in per_fold[0]:
            values = [f[metric] for f in per_fold]
            row |= {metric: float(np.mean(values)), f"{metric}_std": float(np.std(values))}
        rows.append(row)
        print(f"{name:7} {strategy:8} ROC {row['roc_auc']:.4f} +/- {row['roc_auc_std']:.4f}  "
              f"PR {row['pr_auc']:.4f} +/- {row['pr_auc_std']:.4f}  {row['fit_seconds']:.1f}s")
    (OOF_DIR / f"{name}.json").write_text(json.dumps(rows, indent=1))
    return rows


def best_strategy(name: str) -> dict:
    rows = json.loads((OOF_DIR / f"{name}.json").read_text())
    return max(rows, key=lambda r: r["pr_auc"])


def score_test(name: str) -> None:
    """Refit a family's best variant on all training clients and score the hold-out once."""
    df = load()
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    y = train[c.TARGET].to_numpy()
    model = make_model(name, best_strategy(name)["strategy"], float((y == 0).sum() / y.sum()))
    model.fit(build_features(train), y)
    np.save(OOF_DIR / f"{name}_test.npy", raw_score(model, build_features(test)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--test-only", action="store_true", help="only score the hold-out")
    args = parser.parse_args()
    if not args.test_only:
        compare(args.model, args.jobs)
    score_test(args.model)
