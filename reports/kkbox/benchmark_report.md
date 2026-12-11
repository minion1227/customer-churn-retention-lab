# KKBox real-data benchmark: does the pipeline hold up on real dated records?

> **Data:** KKBox WSDM Cup 2018 (Kaggle), a consumer music-streaming service. The raw data is not redistributable and is not in this repository; this report contains only aggregate results. Fixed member sample: 10% by a salted hash of the member id (salt `kkbox-benchmark-2026-12`), drawn before any label was looked at. Protocol, written before the data was opened: `docs/real_data_validation.md`.

## Headline

* **Logistic regression vs the tuned rule (`auto_renew_off`):** 83.8 vs 57.5 churners per 100 list slots on 8 test Mondays (2016-11-21 to 2017-01-09); difference +26.2 per week (95% CI +5.2 to +46.2, widest of the iid and block bootstraps; better in 5 of 8 weeks). Verdict: Logistic regression put more churners on the list than the rule.
* **XGBoost vs the tuned rule (`auto_renew_off`):** 96.8 vs 57.5 churners per 100 list slots on 8 test Mondays (2016-11-21 to 2017-01-09); difference +39.2 per week (95% CI +12.2 to +63.4, widest of the iid and block bootstraps; better in 6 of 8 weeks). Verdict: XGBoost put more churners on the list than the rule.
* **XGBoost vs logistic regression:** +13.0 per week (95% CI +6.4 to +21.5). Verdict: XGBoost put more churners on the list than logistic regression.
* Selected on validation (most churners per 100 on the validation weeks): **XGBoost**.

These count future churners on a weekly list of 100. KKBox has no outreach data, so nothing here says whether contacting them would keep them.

## What differs from the synthetic run

* **Label:** KKBox's own definition: the paid membership expires within the 30 days starting on the Monday and is not renewed within 30 days of expiry. Labels are final 60 days after the Monday, so blocks are separated by more than 60 days. Only a member's first churn counts; a member who churned before the Monday is not scored again.
* **No voluntary / involuntary split, no failed charges, no support tickets.** The 'operational' list falls back to any churn; ticket and payment-failure features are constant zero.
* **Eligibility:** members paid through the Monday. A member whose paid period ended before the Monday is in the 30-day renewal grace window; the raw population keeps them only if they later renew (a churner's end date is already in the past), so they would be selected on the future. Those rows, and members whose period ends on the Monday itself, are excluded. Ended before the Monday: 138,173 rows (label-complete weeks), churn rate 1.71%, against 5.11% for members paid through the Monday: that is the leak in numbers. Ending on the Monday: 151,344 rows, churn rate 18.02%.
* **Auto-renew and cancellations** (amendment 11, added after the first published result, which lacked them; that run is compared below): KKBox-only table `member_events`, read by `sql/kkbox/05_member_flags.sql`. `auto_renew_on` (the flag on the latest payment before the Monday) is a feature for every model and drives the `auto_renew_off` rule variant. A member whose latest transaction before the Monday was a cancellation without a new payment has already said they are leaving: that goes to a save desk, not a prediction model, so those rows are excluded (protocol section 2). Excluded: 50,624 rows (label-complete weeks), churn rate 60.5% against 4.68% for the members kept.
* **No forward block:** the labels of the weeks after the test block are not final by the end of the data (2017-03-31).

## 1. Weekly prevalence

| block   |   mondays |   eligible_per_monday |   churners_per_monday |   churn_rate |   churn_rate_min |   churn_rate_max |
|:--------|----------:|----------------------:|----------------------:|-------------:|-----------------:|-----------------:|
| train   |        66 |             62613.197 |              3425.045 |        0.054 |            0.026 |            0.149 |
| val     |         8 |             71025.375 |              2183.875 |        0.031 |            0.025 |            0.039 |
| test    |         8 |             73760.250 |              2524.625 |        0.034 |            0.024 |            0.061 |

## 2. Baseline: the rule, tuned like the models

Every variant was scored on the validation weeks; the best (`auto_renew_off`) is the rule on test. `soonest_renewal` (fewest days until the paid period ends) was added for KKBox before the data was opened, as the protocol's 'days to expiry' variant; `auto_renew_off` (auto-renew off first, then the soonest expiry) is the protocol's 'auto-renew off' variant, run once the flag was mapped (amendment 11).

| variant                  |   val churners per 100 (precision@100 x 100) |   val PR-AUC |
|:-------------------------|---------------------------------------------:|-------------:|
| usage_pct_drop           |                                        3.125 |        0.031 |
| usage_pct_drop_min_prior |                                        5.500 |        0.028 |
| login_day_drop           |                                        8.750 |        0.031 |
| fewest_login_days        |                                        3.625 |        0.046 |
| soonest_renewal          |                                       18.125 |        0.071 |
| auto_renew_off           |                                       52.875 |        0.270 |

## 3. Top-k performance

| model                 |   val churners per 100 (selection) |   test churners per 100 |   test recall@100 |   test PR-AUC |   test ROC-AUC |   test base rate |
|:----------------------|-----------------------------------:|------------------------:|------------------:|--------------:|---------------:|-----------------:|
| Rule (auto_renew_off) |                             52.875 |                  57.500 |             0.023 |         0.242 |          0.787 |            0.034 |
| Logistic regression   |                             61.375 |                  83.750 |             0.038 |         0.380 |          0.858 |            0.034 |
| XGBoost               |                             87.125 |                  96.750 |             0.044 |         0.437 |          0.873 |            0.034 |

A random list's precision and PR-AUC both equal the base rate (3.40%).

Paired weekly difference against the rule:

| model               |   weeks |   extra churners per 100 vs rule |   iid CI low |   iid CI high |   block CI low |   block CI high |   weeks better |   weeks worse |
|:--------------------|--------:|---------------------------------:|-------------:|--------------:|---------------:|----------------:|---------------:|--------------:|
| Logistic regression |       8 |                            26.25 |         9.12 |         42.25 |           5.25 |           46.25 |              5 |             3 |
| XGBoost             |       8 |                            39.25 |        16.38 |         60.12 |          12.25 |           63.38 |              6 |             0 |

![weekly precision](figures/weekly_precision_at_100.png)

## 4. Calibration of the call list

Raw model probabilities (fitted on train + validation weeks, not recalibrated) summed over each week's list, against the churners actually on it:

| model               |   actual churners per 100 |   expected (sum of probabilities) per 100 |   actual / expected |
|:--------------------|--------------------------:|------------------------------------------:|--------------------:|
| Logistic regression |                     83.75 |                                     84.65 |                0.99 |
| XGBoost             |                     96.75 |                                     92.25 |                1.05 |

## 5. Who does the selected model miss?

### By tenure

XGBoost:

| tenure_bucket   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:----------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| 0-3 months      |      39902 |       3141 |          345 |    339 |        0.079 |               0.156 |           0.431 |               0.983 |    0.108 |
| 3-12 months     |     131251 |       6099 |          275 |    273 |        0.046 |               0.302 |           0.344 |               0.993 |    0.045 |
| 1-2 years       |     109157 |       3475 |           55 |     48 |        0.032 |               0.172 |           0.069 |               0.873 |    0.014 |
| 2+ years        |     309772 |       7482 |          125 |    114 |        0.024 |               0.370 |           0.156 |               0.912 |    0.015 |

Rule:

| tenure_bucket   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:----------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| 0-3 months      |      39902 |       3141 |           96 |     66 |        0.079 |               0.156 |           0.120 |               0.688 |    0.021 |
| 3-12 months     |     131251 |       6099 |          278 |    186 |        0.046 |               0.302 |           0.347 |               0.669 |    0.030 |
| 1-2 years       |     109157 |       3475 |          136 |     77 |        0.032 |               0.172 |           0.170 |               0.566 |    0.022 |
| 2+ years        |     309772 |       7482 |          290 |    131 |        0.024 |               0.370 |           0.362 |               0.452 |    0.018 |

### By plan price (list price per 30 days, NTD)

XGBoost:

| plan_price   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:-------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| < 100        |     218725 |       7520 |          449 |    440 |        0.034 |               0.372 |           0.561 |               0.980 |    0.059 |
| 100-139      |     129187 |       3117 |          121 |    108 |        0.024 |               0.154 |           0.151 |               0.893 |    0.035 |
| 140-179      |     201513 |       6415 |          224 |    222 |        0.032 |               0.318 |           0.280 |               0.991 |    0.035 |
| 180+         |      40657 |       3145 |            6 |      4 |        0.077 |               0.156 |           0.007 |               0.667 |    0.001 |

Rule:

| plan_price   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:-------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| < 100        |     218725 |       7520 |          361 |    339 |        0.034 |               0.372 |           0.451 |               0.939 |    0.045 |
| 100-139      |     129187 |       3117 |           82 |     39 |        0.024 |               0.154 |           0.102 |               0.476 |    0.013 |
| 140-179      |     201513 |       6415 |          187 |     51 |        0.032 |               0.318 |           0.234 |               0.273 |    0.008 |
| 180+         |      40657 |       3145 |          170 |     31 |        0.077 |               0.156 |           0.212 |               0.182 |    0.010 |

### By billing cycle (of the first paid plan)

XGBoost:

| billing_cycle   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:----------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| annual          |      55928 |       1630 |           89 |     80 |        0.029 |               0.081 |           0.111 |               0.899 |    0.049 |
| monthly         |     534154 |      18567 |          711 |    694 |        0.035 |               0.919 |           0.889 |               0.976 |    0.037 |

Rule:

| billing_cycle   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:----------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| annual          |      55928 |       1630 |           54 |     28 |        0.029 |               0.081 |           0.068 |               0.519 |    0.017 |
| monthly         |     534154 |      18567 |          746 |    432 |        0.035 |               0.919 |           0.932 |               0.579 |    0.023 |

### What drives the XGBoost score

![importance](figures/shap_importance.png)

Ranked by mean absolute SHAP value on test weeks: `days_until_renewal`, `auto_renew_on`, `mrr`, `time_of_year`, `acquisition_channel`. `days_until_renewal` dominates (3.4x the next feature). Recent listening ranks lower than in the synthetic world, partly because expiry, auto-renew and plan already separate the clearest cases.

Member-level case files (top false positives, furthest-ranked missed churners, with SHAP reasons) were reviewed locally but are not published: the competition rules forbid making the data available, and a row describing one member is data. Only aggregates appear in this report.

## A leak found in the first run

The first complete run put 85-91 future churners in every weekly list of 100 at a 3.9% base rate, so it was investigated before anything was reported. It had a real leak: on KKBox the members file and the listening logs cover the same members, and that subset leans toward members still present in 2017. A member missing from it has no listening rows at all, so 'no listening data' partly meant 'left early'. The cohort is now members with a members-file record (`docs/real_data_validation.md`, amendment 10, made after that result and reported as such). Removing the leak barely changed the headline, so the leak was not what made the lists so strong; the post-hoc checks below show what does. Same weeks; the second run is the one that fixed the leak and changed nothing else (before the auto-renew and cancellation flags):

| model                  |   first run: test churners per 100 |   leak fixed (no flags): test churners per 100 |   first run: test PR-AUC |   leak fixed (no flags): test PR-AUC |
|:-----------------------|-----------------------------------:|-----------------------------------------------:|-------------------------:|-------------------------------------:|
| Rule (soonest_renewal) |                             20.000 |                                         22.250 |                    0.080 |                                0.082 |
| Logistic regression    |                             90.625 |                                         80.750 |                    0.316 |                                0.321 |
| XGBoost                |                             85.125 |                                         89.250 |                    0.370 |                                0.372 |

## What the auto-renew and cancellation flags changed

The first published run (commit 3f61d76) had neither flag. Same members, weeks and code otherwise; the eligible population is smaller now because members with a cancellation on file are excluded, so the base rates differ and the counts are not a pure feature effect (test base rate 3.76% without, 3.40% with). The rule row compares the tuned rule of each run.

| model                                        |   without flags: test churners per 100 |   with flags: test churners per 100 |   without flags: test PR-AUC |   with flags: test PR-AUC |
|:---------------------------------------------|---------------------------------------:|------------------------------------:|-----------------------------:|--------------------------:|
| Rule (`soonest_renewal` -> `auto_renew_off`) |                                 22.250 |                              57.500 |                        0.082 |                     0.242 |
| Logistic regression                          |                                 80.750 |                              83.750 |                        0.321 |                     0.380 |
| XGBoost                                      |                                 89.250 |                              96.750 |                        0.372 |                     0.437 |

## Why the lists are so strong: post-hoc checks

*Not part of the pre-registered protocol; run after the headline was seen, to explain it.*

* **Free trials fill much of the list.** 55% of the XGBoost list slots go to members on plans shorter than 30 days (mostly 7-day plans; median price 0, i.e. free trials), who are 1.0% of eligible members. A trial that is about to end and was never used almost never converts, which is real but is a different decision from retaining a paying subscriber.
* **Regular subscribers only** (plans of 30 days or more, ~73,053 members a week, base rate 2.75%), same frozen models and test weeks:

| model                                                 |   churners per 100 |   PR-AUC |   vs re-tuned rule |   CI low |   CI high |   weeks better |
|:------------------------------------------------------|-------------------:|---------:|-------------------:|---------:|----------:|---------------:|
| Rule (auto_renew_off)                                 |              25.25 |     0.13 |                    |          |           |                |
| Logistic regression                                   |              70.50 |     0.25 |              45.25 |    34.00 |     58.12 |              8 |
| XGBoost                                               |              85.62 |     0.30 |              60.38 |    50.25 |     70.38 |              8 |
| Rule re-tuned on regular subscribers (auto_renew_off) |              25.25 |     0.13 |                    |          |           |                |

  The main rule was tuned with trials included, so it could be a weak bar here. The rule was therefore also re-tuned on the validation weeks' regular subscribers only (validation churners per 100: `usage_pct_drop` 3.1, `usage_pct_drop_min_prior` 4.9, `login_day_drop` 8.4, `fewest_login_days` 1.9, `soonest_renewal` 7.0, `auto_renew_off` 31.8); `auto_renew_off` won, the same variant as on all members, so the bar is the same rule. Models were not re-tuned; they keep the settings chosen on all members.

  XGBoost vs logistic regression on this group: +15.1 per week (95% CI +8.5 to +22.6).

* **Label noise.** KKBox's churn label comes from transactions. 25.7% of labelled churners *not* on the list still listen more than 30 days after their churn date, which should not happen if the membership really ended, so some of those labels are probably renewals missing from the files. Only 4.3% of the churners *on* the list do, so the list's count is not inflated by bad labels; the noise mostly hides churners the list could not have found anyway.

## Leakage checks

**Split gaps** (label lag = 30-day horizon + 30-day grace):

| earlier_block   | later_block   | last_monday_earlier   | its_label_window_closes   | first_monday_later   |   gap_days | passed   |
|:----------------|:--------------|:----------------------|:--------------------------|:---------------------|-----------:|:---------|
| train           | val           | 2016-05-30            | 2016-07-29                | 2016-08-01           |         63 | True     |
| val             | test          | 2016-09-19            | 2016-11-18                | 2016-11-21           |         63 | True     |

**Point-in-time recomputation** on three test Mondays (20,000 randomly chosen members): every record on or after the Monday deleted, features rebuilt, compared with production:

| scoring_date   |   accounts | same_population   | mismatched_features   | passed   |
|:---------------|-----------:|:------------------|:----------------------|:---------|
| 2016-11-21     |       8017 | True              | none                  | True     |
| 2016-12-19     |       7779 | True              | none                  | True     |
| 2017-01-09     |       7828 | True              | none                  | True     |

**Single-feature screen** (training weeks; AUC >= 0.90 alone would be suspect):

| feature               |   single_feature_auc | suspicious   |
|:----------------------|---------------------:|:-------------|
| days_until_renewal    |                0.652 | False        |
| mrr                   |                0.620 | False        |
| login_days_prev_30    |                0.618 | False        |
| usage_minutes_prev_30 |                0.609 | False        |
| usage_change_missing  |                0.592 | False        |
| seat_utilization      |                0.590 | False        |
| avg_active_users_30   |                0.590 | False        |
| login_days_30         |                0.590 | False        |

## 6. Next to the synthetic world

Different businesses, labels and base rates, so the levels are not comparable; the question is which conclusions carry over.

|                                        |   synthetic (voluntary, test) |   KKBox (any churn, test) |
|:---------------------------------------|------------------------------:|--------------------------:|
| rule churners per 100                  |                         9.385 |                    57.500 |
| base rate                              |                         0.017 |                     0.034 |
| Logistic regression churners per 100   |                        10.538 |                    83.750 |
| Logistic regression PR-AUC / base rate |                         3.065 |                    11.165 |
| XGBoost churners per 100               |                        19.462 |                    96.750 |
| XGBoost PR-AUC / base rate             |                         5.126 |                    12.832 |
