"""Paths and constants shared by every stage."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("CREDITGUARD_ROOT", Path(__file__).resolve().parents[2]))
RAW_ZIP = ROOT / "data" / "raw" / "uci350.zip"
CLIENTS_CSV = ROOT / "data" / "processed" / "clients.csv.gz"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
WEB = ROOT / "web"

DATA_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
DATA_SHA256 = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
TARGET = "default"

# Month 1 is the most recent statement (September 2005), month 6 the oldest (April 2005).
MONTHS = [1, 2, 3, 4, 5, 6]
MONTH_NAMES = {1: "Sep", 2: "Aug", 3: "Jul", 4: "Jun", 5: "May", 6: "Apr"}

STATUS = [f"pay_status_{m}" for m in MONTHS]
BILLS = [f"bill_amt_{m}" for m in MONTHS]
PAYMENTS = [f"pay_amt_{m}" for m in MONTHS]
RAW_INPUTS = ["limit_bal", *STATUS, *BILLS, *PAYMENTS]

# Kept for the fairness audit and dashboard filters. Never given to the model.
DEMOGRAPHICS = ["sex", "education", "marriage", "age"]

# Assumption, not data: one missed default costs as much as this many false alarms.
COST_RATIO = 5.0

# Outer risk band edges, as calibrated probability. The middle edge is the review threshold.
LOW_RISK = 0.10
VERY_HIGH_RISK = 0.50
