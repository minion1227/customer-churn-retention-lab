# Real-data validation: KKBox subset benchmark (protocol, not yet run)

**Status: pending.** Every model result in this repository comes from the synthetic world. The KKBox
adapter (`src/churnlab/data/kkbox.py`) is tested on hand-written records only. No KKBox number has
been produced, and none is quoted anywhere in the project. This page fixes the protocol *before* the
data is opened, so the eventual result cannot be tuned to look good.

KKBox (WSDM Cup 2018) is a consumer music-streaming service, not B2B software. The point of the
benchmark is to check that the pipeline holds up on real dated records, not to predict the synthetic
world's numbers. The retention experiment stays simulated: KKBox has no outreach data.

## 1. Cohort and dates (from `configs/kkbox.yaml`)

| Block | Mondays | Used for |
|---|---|---|
| train | 2015-03-02 to 2016-05-30 | fit models |
| validation | 8 Mondays after a gap longer than the label lag | tune hyperparameters, choose the rule variant and the model family |
| test | next 8 Mondays after a second gap | ranking backtest, reported once |
| data end | 2017-03-31 | last day of the logs; no Monday is scored whose label is not final by then |

Gaps between blocks must exceed the label lag (30-day horizon + 30-day grace = 60 days). The calendar
code derives the exact Mondays and `leakage.split_gap_check` must pass before training.

**Subset.** To run on a laptop, use a fixed, hashed sample of members (for example 10% by
SHA-256 of `msno` with a salt recorded here), drawn before any label is looked at. The sample fraction and
salt are fixed in the config and reported with the results.

## 2. Eligibility and label

* **Eligible on Monday t:** member with an active paid subscription at t, no cancellation already
  recorded before t (a known cancellation is not worth a model, as in the synthetic world).
* **Label:** KKBox's definition: the subscription expires in (t, t + 30 days] and is **not renewed
  within 30 days of expiry**. Labels are final at t + 60 days.
* **Voluntary vs involuntary:** KKBox does not record why a member left (the adapter writes
  `churn_type = 'unknown'`) and has no failed-charge records. The operational label therefore falls back
  to any churn (`models.train.operational`), and the benchmark says so: it is not comparable to the
  synthetic "voluntary churners per 100 call slots".

## 3. Feature availability

| Feature group | KKBox |
|---|---|
| Activity (sessions, minutes, change vs prior 30 days) | available from `user_logs` (raw or Spark pre-aggregation) |
| Subscription history (tenure, plan price, auto-renew, billing cycle, days to expiry) | available from `transactions` |
| Firmographics | replaced by member fields (city, registration channel, age where valid) |
| Support tickets, failed payments | **not available**: constant columns, dropped from the model |

The point-in-time recomputation (`leakage.point_in_time_check`) is run on three test Mondays, exactly as
in the synthetic run, and must match.

## 4. What gets reported

1. **Weekly prevalence:** eligible members and churners per Monday, per block.
2. **Baseline:** the best of the rule variants on validation (usage drop, days to expiry, auto-renew
   off), given the same tuning budget as the models.
3. **Top-k performance:** hits per 100 list slots per Monday for the rule, logistic regression and
   XGBoost (other families if time allows); paired weekly difference with the iid and
   contiguous-week block bootstrap intervals; weeks better / worse.
4. **Secondary:** PR-AUC against the base rate, calibration of the call list (actual vs expected per week).
5. **Failure analysis:** misses by tenure, plan price and auto-renew status; the top false positives and
   the furthest-ranked missed churners, with SHAP reasons.
6. **Comparison with the synthetic world:** which conclusions survived and which did not.

A result that is worse than the synthetic one is still reported. If the model does not beat the
tuned rule on KKBox, that is the headline.

## 5. How to run

```bash
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox   # accept the rules first
uv run python -m churnlab.data.kkbox --kk-dir data/raw/kkbox
CHURNLAB_CONFIG=configs/kkbox.yaml uv run churnlab snapshots
CHURNLAB_CONFIG=configs/kkbox.yaml uv run churnlab train
CHURNLAB_CONFIG=configs/kkbox.yaml uv run churnlab evaluate      # writes reports/kkbox/
```

Kaggle's rules forbid redistributing the data, so raw files and snapshots are never committed; only the
report and its metrics would be.
