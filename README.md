# CreditGuard AI

[![CI](https://github.com/vedantmhapsekar06/creditguard-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/vedantmhapsekar06/creditguard-ai/actions/workflows/ci.yml)

Predicts whether a credit card client will default next month, explains each prediction with SHAP, and shows the portfolio in an interactive dashboard. Built on the UCI *Default of Credit Card Clients* dataset (30,000 clients, Taiwan, 2005) with free, open-source tools.

![Client assessment page](docs/assess.jpg)

**Contents:** [Results](#results) · [Dashboard](#dashboard) · [Run it](#run-it) · [Exploring the data](#exploring-the-data) · [How it works](#how-it-works) · [API](#api) · [Deploy](#deploy) · [Project layout](#project-layout) · [Limits](#limits)

**Built with:** Python, pandas, scikit-learn, imbalanced-learn, XGBoost, Optuna, SHAP, FastAPI, and a dashboard in plain HTML, CSS and JavaScript.

## Results

Scored once on 5,993 clients held back from the start:

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| **CreditGuard (tuned XGBoost)** | **0.778** | **0.566** | **0.135** |
| XGBoost, default settings | 0.777 | 0.557 | 0.135 |
| Random Forest | 0.776 | 0.555 | 0.136 |
| Logistic Regression | 0.767 | 0.534 | 0.138 |
| SVM (RBF) | 0.695 | 0.496 | 0.144 |

The 95% interval for the shipped model is 0.764 to 0.792 for ROC-AUC and 0.539 to 0.595 for PR-AUC. A random ranking would score 0.50 and 0.22.

- **The top models are close.** Tuned XGBoost, default XGBoost and Random Forest are within each other's margin of error. The data limits the score more than the choice of model.
- **Risk is calibrated.** Clients given about 70% risk defaulted 71% of the time.
- **At the shipped 16% threshold** the model catches 75% of defaults, and 36% of the clients it flags really default. It flags 46% of clients, because the threshold assumes that a missed default costs five times as much as a false alarm. The dashboard lets you change that assumption.
- **A simple rule is a strong baseline.** Flagging everyone who is two or more months late catches 32% of defaults with 69% precision. At a 50% threshold the model does about the same (35% and 68%). Its advantage is ranking the clients who are not yet late.

## Dashboard

### Portfolio

Default rates across all clients. The filters for credit limit, age, sex, education and marital status apply to every number and chart on the page. Each chart can switch to a table.

![Portfolio page](docs/portfolio.jpg)

![Portfolio page, heatmap and credit use](docs/portfolio-2.jpg)

### Assess a client

Enter six months of account history, or load a hold-out client from any risk band. The page shows the default risk, the risk band, a review decision and the SHAP reasons, and updates as you edit. "Show what happened" reveals whether the loaded client really defaulted. The screenshot at the top shows this page.

### Model results

Two sliders set what a missed default costs and where to draw the line, and show how many clients each choice affects.

![Model results page](docs/models.jpg)

![Calibration, model comparison and hold-out results](docs/models-2.jpg)

### Risk drivers

SHAP values averaged over the hold-out clients, by theme and by feature, with a plot of how any of the top eight features moves the risk.

![Risk drivers page](docs/drivers.jpg)

### Fairness

Error rates by sex, age, education and marital status, and what leaving those attributes out of the model costs.

![Fairness page](docs/fairness.jpg)

## Run it

Python 3.11 or newer. The trained model and cleaned data are included, so the dashboard needs no training:

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e .
uvicorn creditguard.api:app --port 8000
```

Open <http://localhost:8000>. API documentation is at `/docs`.

To retrain everything (downloads the data, about 5 MB):

```bash
pip install -e ".[train,dev]"
python -m creditguard.pipeline all    # or one stage: data, eda, compare, tune, train
pytest
```

A full run took about 10 minutes on a 16-thread laptop, most of it spent on the SVM. Repeat runs give the same model and scores.

## Exploring the data

![Default rate by repayment status](reports/figures/eda_repayment_status.png)

- **Repayment status is the strongest signal.** 13% of clients who carried a balance defaulted, against 34% of those one month late and 69% of those two months late.
- **Paying in full is not the safest group.** Those clients default more often (17%) than clients who carried a balance (13%).
- **Low limits and tiny payments go with risk.** Clients with a limit up to NT$50K default at 32%, against 13% above NT$300K. Clients who paid 3% or less of their bills on average default at 58%.

![Default rate by limit, credit use and payments](reports/figures/eda_financial_drivers.png)

These figures use training clients only, so they can differ slightly from the dashboard, which covers everyone. The full exploration is in the [EDA notebook](notebooks/eda.ipynb).

## How it works

```
data.py  ──►  features.py  ──►  compare.py  ──►  tune.py  ──►  train.py  ──►  models/ + reports/
download,     32 features       4 models ×       Optuna,       calibrate,         │
verify,                         3 imbalance      5-fold CV     threshold,         ▼
clean, split                    treatments                     SHAP, fairness   api.py + web/
```

**Cleaning.** Undocumented education and marital codes become "Other". 35 rows that copy another client exactly are dropped before the split, so no copy sits on both sides.

**Features.** The repayment status is not one scale: −2 means no spending, −1 paid in full, 0 carried a balance, and only 1 to 8 count months of delay. The code separates delay from account state. It also compares each payment with the *previous* month's bill, which is the one it settles. The engineered features are worth about +0.003 PR-AUC over the raw columns, which is less than the variation between folds.

**Class imbalance.** 22% of clients default. No treatment, class weights and SMOTE were compared inside cross-validation, with SMOTE applied to training folds only:

| PR-AUC (5-fold CV) | No treatment | Class weights | SMOTE |
|---|---|---|---|
| XGBoost | **0.562** | 0.562 | 0.550 |
| Random Forest | 0.559 | 0.557 | 0.549 |
| Logistic Regression | 0.537 | 0.535 | 0.535 |
| SVM (RBF) | 0.516 | 0.501 | 0.501 |

Neither treatment improved the ranking, so the shipped model trains on the original data and handles imbalance through a calibrated, cost-based threshold. (Class weights do help the SVM's ROC-AUC: 0.767 against 0.721.)

**Constraints.** The model is built so that a longer delay can never lower the risk and a larger payment can never raise it. This costs 0.002 in cross-validated PR-AUC. The first acceptance limit was a fixed 0.002, which the constrained model missed by 0.0001. It was then replaced with the one-standard-error rule (0.009), before the hold-out was scored.

**SHAP.** The dashboard shows each feature's effect as a multiplier on the odds of default. Calibration is a straight line on the log-odds, so the effects still add up exactly to the score shown. The API uses XGBoost's built-in TreeSHAP, and a test checks it against the `shap` package.

![SHAP summary](reports/figures/shap_beeswarm.png)

**Fairness.** Sex, age, education and marital status are never given to the model. Adding them back gains only 0.002 PR-AUC. The dashboard still compares error rates between groups: for example, 40% of men who paid were flagged, against 36% of women.

## API

| Endpoint | Returns |
|---|---|
| `POST /api/predict` | Default probability, risk band, decision and SHAP reasons for one client |
| `GET /api/portfolio` | Default rates, optionally filtered by `sex`, `age`, `education`, `marriage`, `limit` |
| `GET /api/portfolio/options` | Allowed filter values |
| `GET /api/clients/random` | A random hold-out client, optionally from one risk `band` |
| `GET /api/clients/{id}` | One hold-out client with the real outcome |
| `GET /api/results` | Every evaluation number shown in the dashboard |
| `GET /api/health` | Server status |

Lists run from the latest month (September) to the oldest (April). Amounts are in NT$.

```bash
curl -X POST localhost:8000/api/predict -H "Content-Type: application/json" -d '{
  "limit_bal": 120000,
  "pay_status": [2, 0, 0, 0, 0, 0],
  "bill_amt": [60000, 58000, 55000, 52000, 50000, 48000],
  "pay_amt": [0, 2500, 2500, 2500, 2500, 2500]
}'
```

This client is two months late and gets a 63% default risk ("Very high"), so the answer is to refer them for review.

## Deploy

The Docker image contains only what scoring needs.

```bash
docker build -t creditguard .
docker run -p 7860:7860 creditguard
```

- **Render:** create a Blueprint from this repository; `render.yaml` uses the free plan.
- **Hugging Face Spaces:** create a Docker Space and push the repository. The image already listens on port 7860. Spaces also needs a short metadata header at the top of the README (`sdk: docker`).

## Project layout

```
src/creditguard/   pipeline, scoring service and API
web/               dashboard in plain HTML, CSS and JavaScript, no build step
models/            trained model and its metadata
reports/           results.json (every number shown in the dashboard) and figures
notebooks/         EDA
tests/             features, model and API
```

## Limits

- The clients are from one bank in Taiwan in 2005, during a card debt crisis. Expect worse results anywhere else.
- There is no income, employment or credit bureau data, and only one outcome month, so change over time can't be tested.
- SHAP shows what the model reacted to, not what causes someone to default.

The [model card](docs/MODEL_CARD.md) covers intended use, risk bands and fairness results.

## Data and license

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C55S3H>. Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `data/processed/clients.csv.gz` is a cleaned version with renamed columns, relabelled categories, duplicates removed and a train/test column added.

The code is under the MIT license. This is a learning project and must not be used for real credit decisions.
