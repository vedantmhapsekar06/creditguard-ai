import numpy as np
import pandas as pd

from creditguard.data import clean
from creditguard.features import FEATURE_NAMES, FEATURES, GROUPS, build_features


def client(**changes) -> pd.DataFrame:
    row = {"limit_bal": 100_000}
    row |= {f"pay_status_{m}": 0 for m in range(1, 7)}
    row |= {f"bill_amt_{m}": 50_000 for m in range(1, 7)}
    row |= {f"pay_amt_{m}": 5_000 for m in range(1, 7)}
    return pd.DataFrame([row | changes])


def test_delay_and_account_state_are_split():
    x = build_features(client(pay_status_1=-2, pay_status_2=-1, pay_status_3=3)).iloc[0]
    assert (x.delay_1, x.delay_2, x.delay_3) == (0, 0, 3)
    assert (x.inactive_now, x.paid_full_now, x.months_paid_full) == (1, 0, 1)
    assert (x.max_delay, x.months_delayed) == (3, 1)


def test_payment_is_matched_to_the_previous_bill():
    x = build_features(client(pay_amt_1=20_000, bill_amt_1=0, bill_amt_2=40_000)).iloc[0]
    assert x.pay_ratio_now == 0.5


def test_no_bill_counts_as_paid_and_never_divides_by_zero():
    x = build_features(client(**{f"bill_amt_{m}": 0 for m in range(1, 7)},
                              **{f"pay_amt_{m}": 0 for m in range(1, 7)})).iloc[0]
    assert x.pay_ratio_avg == 1 and x.months_unpaid == 0
    assert np.isfinite(x).all()


def test_features_have_known_groups_and_no_personal_attributes():
    assert {f.group for f in FEATURES.values()} == set(GROUPS)
    assert not {"sex", "age", "education", "marriage"} & set(FEATURE_NAMES)


def test_clean_maps_undocumented_codes_and_drops_copies():
    raw = pd.DataFrame({"ID": [1, 2, 3], "LIMIT_BAL": [1, 1, 2], "SEX": [1, 1, 2],
                        "EDUCATION": [0, 0, 1], "MARRIAGE": [0, 0, 1], "AGE": [30, 30, 40],
                        "PAY_0": [0, 0, 2], "default payment next month": [0, 0, 1]})
    out = clean(raw)
    assert len(out) == 2
    assert out.education.tolist() == ["Other", "Graduate school"]
    assert out.marriage.tolist() == ["Other", "Married"]
    assert out.pay_status_1.tolist() == [0, 2]
