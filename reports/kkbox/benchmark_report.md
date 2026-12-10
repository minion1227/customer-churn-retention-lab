# KKBox real-data benchmark: does the pipeline hold up on real dated records?

> **Data:** KKBox WSDM Cup 2018 (Kaggle), a consumer music-streaming service. The raw data is not redistributable and is not in this repository; this report contains only aggregate results. Fixed member sample: 10% by a salted hash of the member id (salt `kkbox-benchmark-2026-12`), drawn before any label was looked at. Protocol, written before the data was opened: `docs/real_data_validation.md`.

## Headline

* **Logistic regression vs the tuned rule (`soonest_renewal`):** 80.8 vs 22.2 churners per 100 list slots on 8 test Mondays (2016-11-21 to 2017-01-09); difference +58.5 per week (95% CI +40.2 to +74.0, widest of the iid and block bootstraps; better in 7 of 8 weeks). Verdict: Logistic regression put more churners on the list than the rule.
* **XGBoost vs the tuned rule (`soonest_renewal`):** 89.2 vs 22.2 churners per 100 list slots on 8 test Mondays (2016-11-21 to 2017-01-09); difference +67.0 per week (95% CI +45.5 to +82.8, widest of the iid and block bootstraps; better in 8 of 8 weeks). Verdict: XGBoost put more churners on the list than the rule.
* **XGBoost vs logistic regression:** +8.5 per week (95% CI +4.6 to +12.8). Verdict: XGBoost put more churners on the list than logistic regression.
* Selected on validation (most churners per 100 on the validation weeks): **XGBoost**.

These count future churners on a weekly list of 100. KKBox has no outreach data, so nothing here says whether contacting them would keep them.

## What differs from the synthetic run

* **Label:** KKBox's own definition: the paid membership expires within the 30 days starting on the Monday and is not renewed within 30 days of expiry. Labels are final 60 days after the Monday, so blocks are separated by more than 60 days. Only a member's first churn counts; a member who churned before the Monday is not scored again.
* **No voluntary / involuntary split, no failed charges, no support tickets.** The 'operational' list falls back to any churn; ticket and payment-failure features are constant zero.
* **Eligibility:** members paid through the Monday. A member whose paid period ended before the Monday is in the 30-day renewal grace window; the raw population keeps them only if they later renew (a churner's end date is already in the past), so they would be selected on the future. Those rows, and members whose period ends on the Monday itself, are excluded. Ended before the Monday: 138,173 rows (label-complete weeks), churn rate 1.71%, against 5.11% for members paid through the Monday: that is the leak in numbers. Ending on the Monday: 151,344 rows, churn rate 18.02%.
* **Not mapped (deviations from the protocol):** KKBox's auto-renew flag and its cancellation transactions (`is_cancel`) do not fit the shared schema, so they are neither features nor an eligibility filter, and the protocol's 'auto-renew off' rule variant could not be run. Both are strong churn signals on KKBox, so every list here is weaker than one that used them; the comparison is still like for like.
* **No forward block:** the labels of the weeks after the test block are not final by the end of the data (2017-03-31).

## 1. Weekly prevalence

| block   |   mondays |   eligible_per_monday |   churners_per_monday |   churn_rate |   churn_rate_min |   churn_rate_max |
|:--------|----------:|----------------------:|----------------------:|-------------:|-----------------:|-----------------:|
| train   |        66 |             63161.455 |              3752.667 |        0.058 |            0.033 |            0.152 |
| val     |         8 |             71422.875 |              2427.125 |        0.034 |            0.028 |            0.042 |
| test    |         8 |             74187.250 |              2801.750 |        0.038 |            0.027 |            0.064 |

## 2. Baseline: the rule, tuned like the models

Every variant was scored on the validation weeks; the best (`soonest_renewal`) is the rule on test. `soonest_renewal` (fewest days until the paid period ends) was added for KKBox before the data was opened, as the protocol's 'days to expiry' variant.

| variant                  |   val churners per 100 (precision@100 x 100) |   val PR-AUC |
|:-------------------------|---------------------------------------------:|-------------:|
| usage_pct_drop           |                                        4.125 |        0.036 |
| usage_pct_drop_min_prior |                                        7.750 |        0.033 |
| login_day_drop           |                                       12.375 |        0.037 |
| fewest_login_days        |                                        4.875 |        0.053 |
| soonest_renewal          |                                       19.750 |        0.077 |

## 3. Top-k performance

| model                  |   val churners per 100 (selection) |   test churners per 100 |   test recall@100 |   test PR-AUC |   test ROC-AUC |   test base rate |
|:-----------------------|-----------------------------------:|------------------------:|------------------:|--------------:|---------------:|-----------------:|
| Rule (soonest_renewal) |                             19.750 |                  22.250 |             0.006 |         0.082 |          0.666 |            0.038 |
| Logistic regression    |                             63.125 |                  80.750 |             0.032 |         0.321 |          0.825 |            0.038 |
| XGBoost                |                             85.375 |                  89.250 |             0.035 |         0.372 |          0.850 |            0.038 |

A random list's precision and PR-AUC both equal the base rate (3.76%).

Paired weekly difference against the rule:

| model               |   weeks |   extra churners per 100 vs rule |   iid CI low |   iid CI high |   block CI low |   block CI high |   weeks better |   weeks worse |
|:--------------------|--------:|---------------------------------:|-------------:|--------------:|---------------:|----------------:|---------------:|--------------:|
| Logistic regression |       8 |                            58.50 |        40.25 |         72.12 |          40.25 |           74.00 |              7 |             0 |
| XGBoost             |       8 |                            67.00 |        46.87 |         80.88 |          45.50 |           82.75 |              8 |             0 |

![weekly precision](figures/weekly_precision_at_100.png)

## 4. Calibration of the call list

Raw model probabilities (fitted on train + validation weeks, not recalibrated) summed over each week's list, against the churners actually on it:

| model               |   actual churners per 100 |   expected (sum of probabilities) per 100 |   actual / expected |
|:--------------------|--------------------------:|------------------------------------------:|--------------------:|
| Logistic regression |                     80.75 |                                     84.74 |                0.95 |
| XGBoost             |                     89.25 |                                     90.74 |                0.98 |

## 5. Who does the selected model miss?

### By tenure

XGBoost:

| tenure_bucket   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:----------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| 0-3 months      |      40092 |       3294 |          230 |    202 |        0.082 |               0.147 |           0.287 |               0.878 |    0.061 |
| 3-12 months     |     131927 |       6657 |          283 |    273 |        0.050 |               0.297 |           0.354 |               0.965 |    0.041 |
| 1-2 years       |     109640 |       3860 |           88 |     71 |        0.035 |               0.172 |           0.110 |               0.807 |    0.018 |
| 2+ years        |     311839 |       8603 |          199 |    168 |        0.028 |               0.384 |           0.249 |               0.844 |    0.020 |

Rule:

| tenure_bucket   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:----------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| 0-3 months      |      40092 |       3294 |           43 |     16 |        0.082 |               0.147 |           0.054 |               0.372 |    0.005 |
| 3-12 months     |     131927 |       6657 |          274 |     88 |        0.050 |               0.297 |           0.343 |               0.321 |    0.013 |
| 1-2 years       |     109640 |       3860 |          197 |     36 |        0.035 |               0.172 |           0.246 |               0.183 |    0.009 |
| 2+ years        |     311839 |       8603 |          286 |     38 |        0.028 |               0.384 |           0.357 |               0.133 |    0.004 |

### By plan price (list price per 30 days, NTD)

XGBoost:

| plan_price   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:-------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| < 100        |     219584 |       8209 |          460 |    447 |        0.037 |               0.366 |           0.575 |               0.972 |    0.054 |
| 100-139      |     129630 |       3259 |          214 |    174 |        0.025 |               0.145 |           0.268 |               0.813 |    0.053 |
| 140-179      |     203547 |       7786 |          123 |     90 |        0.038 |               0.347 |           0.154 |               0.732 |    0.012 |
| 180+         |      40737 |       3160 |            3 |      3 |        0.078 |               0.141 |           0.004 |               1.000 |    0.001 |

Rule:

| plan_price   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:-------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| < 100        |     219584 |       8209 |          596 |    166 |        0.037 |               0.366 |           0.745 |               0.279 |    0.020 |
| 100-139      |     129630 |       3259 |           19 |      4 |        0.025 |               0.145 |           0.024 |               0.211 |    0.001 |
| 140-179      |     203547 |       7786 |          181 |      8 |        0.038 |               0.347 |           0.226 |               0.044 |    0.001 |
| 180+         |      40737 |       3160 |            4 |      0 |        0.078 |               0.141 |           0.005 |               0.000 |    0.000 |

### By billing cycle (of the first paid plan)

XGBoost:

| billing_cycle   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:----------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| annual          |      56010 |       1641 |          157 |    133 |        0.029 |               0.073 |           0.196 |               0.847 |    0.081 |
| monthly         |     537488 |      20773 |          643 |    581 |        0.039 |               0.927 |           0.804 |               0.904 |    0.028 |

Rule:

| billing_cycle   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:----------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| annual          |      56010 |       1641 |            2 |      2 |        0.029 |               0.073 |           0.003 |               1.000 |    0.001 |
| monthly         |     537488 |      20773 |          798 |    176 |        0.039 |               0.927 |           0.998 |               0.221 |    0.008 |

### What drives the XGBoost score

![importance](figures/shap_importance.png)

Days until the paid period ends dominates. The registration channel comes second: it is fixed at sign-up, and some channels go with trial promotions. Recent listening matters less than in the synthetic world, partly because expiry and plan already separate the clearest cases.

Member-level case files (top false positives, furthest-ranked missed churners, with SHAP reasons) were reviewed locally but are not published: the competition rules forbid making the data available, and a row describing one member is data. Only aggregates appear in this report.

## A leak found in the first run

The first complete run put 85-91 future churners in every weekly list of 100 at a 3.9% base rate, so it was investigated before anything was reported. It had a real leak: on KKBox the members file and the listening logs cover the same members, and that subset leans toward members still present in 2017. A member missing from it has no listening rows at all, so 'no listening data' partly meant 'left early'. The cohort is now members with a members-file record (`docs/real_data_validation.md`, amendment 10, made after that result and reported as such). Removing the leak barely changed the headline, so the leak was not what made the lists so strong; the next section shows what does. Same code, same weeks:

| model                  |   first run: test churners per 100 |   this run: test churners per 100 |   first run: test PR-AUC |   this run: test PR-AUC |
|:-----------------------|-----------------------------------:|----------------------------------:|-------------------------:|------------------------:|
| Rule (soonest_renewal) |                             20.000 |                            22.250 |                    0.080 |                   0.082 |
| Logistic regression    |                             90.625 |                            80.750 |                    0.316 |                   0.321 |
| XGBoost                |                             85.125 |                            89.250 |                    0.370 |                   0.372 |

## Why the lists are so strong: post-hoc checks

*Not part of the pre-registered protocol; run after the headline was seen, to explain it.*

* **Free trials fill much of the list.** 57% of the XGBoost list slots go to members on plans shorter than 30 days (mostly 7-day plans; median price 0, i.e. free trials), who are 1.0% of eligible members. A trial that is about to end and was never used almost never converts, which is real but is a different decision from retaining a paying subscriber.
* **Regular subscribers only** (plans of 30 days or more, ~73,478 members a week, base rate 3.11%), same frozen models and test weeks:

| model                  |   churners per 100 |   PR-AUC |   vs rule |   CI low |   CI high |
|:-----------------------|-------------------:|---------:|----------:|---------:|----------:|
| Rule (soonest_renewal) |               5.88 |     0.04 |           |          |           |
| Logistic regression    |              56.75 |     0.19 |     50.88 |    36.62 |     65.62 |
| XGBoost                |              75.50 |     0.24 |     69.62 |    56.75 |     82.25 |

  XGBoost vs logistic regression on this group: +18.8 per week (95% CI +14.4 to +23.2). The rule was tuned with trials included, so it is weak here; a rule tuned on regular subscribers would be a fairer bar and is the first follow-up.

* **Label noise.** KKBox's churn label comes from transactions. 23.6% of labelled churners *not* on the list still listen more than 30 days after their churn date, which should not happen if the membership really ended, so some of those labels are probably renewals missing from the files. Only 7.0% of the churners *on* the list do, so the list's count is not inflated by bad labels; the noise mostly hides churners the list could not have found anyway.

## Leakage checks

**Split gaps** (label lag = 30-day horizon + 30-day grace):

| earlier_block   | later_block   | last_monday_earlier   | its_label_window_closes   | first_monday_later   |   gap_days | passed   |
|:----------------|:--------------|:----------------------|:--------------------------|:---------------------|-----------:|:---------|
| train           | val           | 2016-05-30            | 2016-07-29                | 2016-08-01           |         63 | True     |
| val             | test          | 2016-09-19            | 2016-11-18                | 2016-11-21           |         63 | True     |

**Point-in-time recomputation** on three test Mondays (20,000 randomly chosen members): every record on or after the Monday deleted, features rebuilt, compared with production:

| scoring_date   |   accounts | same_population   | mismatched_features   | passed   |
|:---------------|-----------:|:------------------|:----------------------|:---------|
| 2016-11-21     |       7861 | True              | none                  | True     |
| 2016-12-19     |       7655 | True              | none                  | True     |
| 2017-01-09     |       7744 | True              | none                  | True     |

**Single-feature screen** (training weeks; AUC >= 0.90 alone would be suspect):

| feature               |   single_feature_auc | suspicious   |
|:----------------------|---------------------:|:-------------|
| days_until_renewal    |                0.660 | False        |
| login_days_prev_30    |                0.622 | False        |
| mrr                   |                0.620 | False        |
| usage_minutes_prev_30 |                0.613 | False        |
| seat_utilization      |                0.602 | False        |
| avg_active_users_30   |                0.602 | False        |
| login_days_30         |                0.602 | False        |
| usage_change_missing  |                0.591 | False        |

## 6. Next to the synthetic world

Different businesses, labels and base rates, so the levels are not comparable; the question is which conclusions carry over.

|                                        |   synthetic (voluntary, test) |   KKBox (any churn, test) |
|:---------------------------------------|------------------------------:|--------------------------:|
| rule churners per 100                  |                         9.385 |                    22.250 |
| base rate                              |                         0.017 |                     0.038 |
| Logistic regression churners per 100   |                        10.538 |                    80.750 |
| Logistic regression PR-AUC / base rate |                         3.065 |                     8.539 |
| XGBoost churners per 100               |                        19.462 |                    89.250 |
| XGBoost PR-AUC / base rate             |                         5.126 |                     9.915 |
