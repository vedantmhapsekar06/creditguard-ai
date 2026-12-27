import json

import numpy as np
import pytest

from creditguard import config as c
from creditguard.data import load
from creditguard.service import Scorer


@pytest.fixture(scope="module")
def scorer():
    return Scorer()


@pytest.fixture(scope="module")
def test_clients():
    return load().query("split == 'test'")


def test_split_has_no_shared_rows():
    df = load()
    cols = [col for col in df.columns if col not in ("id", "split")]
    train, held = (set(map(tuple, df.loc[df["split"] == s, cols].to_numpy()))
                   for s in ("train", "test"))
    assert not train & held


def test_shipped_model_reproduces_the_reported_score(scorer, test_clients):
    metrics = pytest.importorskip("sklearn.metrics")
    reported = json.loads((c.REPORTS / "results.json").read_text())["test"]["models"][0]
    probability = scorer.predict(test_clients)
    assert metrics.roc_auc_score(test_clients.default, probability) == pytest.approx(
        reported["roc_auc"], abs=1e-6)


def test_contributions_match_shap_package_and_add_up(scorer, test_clients):
    shap = pytest.importorskip("shap")
    clients = test_clients.head(200)
    base, values, X = scorer.contributions(clients)
    expected = shap.TreeExplainer(scorer.booster).shap_values(X) * scorer.slope
    np.testing.assert_allclose(values, expected, atol=1e-3)
    total = 1 / (1 + np.exp(-(base + values.sum(1))))
    np.testing.assert_allclose(total, scorer.predict(clients), atol=1e-4)


def test_more_delay_never_lowers_risk_and_more_payment_never_raises_it(scorer, test_clients):
    clients = test_clients.head(500)
    before = scorer.predict(clients)
    later = clients.assign(pay_status_1=clients.pay_status_1.clip(lower=1) + 1)
    # Start from an already late status so that the account state flags stay equal.
    late = clients.assign(pay_status_1=clients.pay_status_1.clip(lower=1))
    assert (scorer.predict(later) >= scorer.predict(late) - 1e-6).all()
    paid_more = clients.assign(pay_amt_1=clients.pay_amt_1 + 10_000)
    assert (scorer.predict(paid_more) <= before + 1e-6).all()


def test_bands_cover_the_scale_and_agree_with_the_threshold(scorer):
    bands = scorer.meta["bands"]
    assert bands[0]["from"] == 0 and bands[-1]["to"] == 1
    assert all(a["to"] == b["from"] for a, b in zip(bands, bands[1:], strict=False))
    assert bands[2]["from"] == scorer.meta["threshold"]
    assert (scorer.band(0.0), scorer.band(1.0)) == ("Low", "Very high")
