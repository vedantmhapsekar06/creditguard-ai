# Model card: CreditGuard

| | |
|---|---|
| Model | XGBoost classifier with monotone constraints, Platt-calibrated |
| Predicts | Probability that a client defaults on next month's card payment |
| Trained on | 23,972 clients of one bank in Taiwan, April to September 2005 |
| Tested on | 5,993 clients from the same bank and period |
| Inputs | Credit limit, and six months of repayment status, bills and payments |
| Not used | Sex, age, education, marital status |

## Intended use

Teaching and demonstration. It must not be used to approve, price or refuse real credit.

## Performance on the hold-out

ROC-AUC 0.778 (95% interval 0.764 to 0.792), PR-AUC 0.566 (0.539 to 0.595), Brier score 0.135.

| Risk band | Predicted risk | Clients | Observed default rate |
|---|---|---|---|
| Low | under 10% | 1,879 | 7% |
| Moderate | 10 to 16% | 1,380 | 15% |
| High | 16 to 50% | 2,038 | 26% |
| Very high | 50% and over | 696 | 68% |

"High" and "Very high" clients are referred for review. The 16% line minimises cost on the training clients if a missed default costs as much as five false alarms. That ratio is an assumption; a real lender would have to estimate its own.

## Fairness at the shipped threshold

| Group | Defaults caught | Good clients wrongly flagged |
|---|---|---|
| Women | 76% | 36% |
| Men | 74% | 40% |
| Age 21-29 | 77% | 42% |
| Age 30-39 | 72% | 34% |
| Age 40-49 | 74% | 36% |
| Age 50+ | 78% | 40% |

Leaving personal attributes out does not guarantee equal treatment. Young clients who pay on time are flagged more often than those in their thirties.

## Limits

- One bank, one country, one half-year during a card debt crisis. Expect worse results anywhere else.
- Train and test clients share the same months, so there is no test of how the model ages.
- There is no income, employment or credit bureau data.
- SHAP values describe how the model behaves. They do not show what causes default, and changing an input in the dashboard does not predict what would happen to a real client.
- The data records a one-month delay almost only for September. In earlier months delays start at two, so the same number may not mean quite the same thing in every month.
