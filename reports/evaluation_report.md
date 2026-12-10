# Evaluation report: who should the retention team call this week?

> **Data notice:** every number below comes from the clearly labeled *synthetic* subscription world in `src/churnlab/data/synthetic.py`. The numbers show the method; they say nothing about real customers.

## Decision

**Ranking backtest on synthetic data.** On 13 test Mondays (2025-06-02 to 2025-08-25), the XGBoost call list held **19.5 future voluntary churners per 100 call slots** versus **9.4 for the tuned usage-drop rule** (+10.1 per week; 95% CI +8.1 to +12.0, widest of the iid and contiguous-block bootstraps; better in 13 of 13 weeks). Both lists exclude accounts in dunning, which go to billing. On the 30 later experiment-period Mondays, which no model or threshold was fitted on, the numbers were 21.4 vs 9.1 (+12.3; CI +10.6 to +14.2).

These count future churners *on the list*. They are not customers reached or saved: whether a call changes the outcome, and whether that pays, is the experiment's question (see `experiment_report.md`).

**Recommendation:** replace the usage-drop rule with the **XGBoost** list. It had the most voluntary churners per 100 callable slots on the validation weeks, where it was chosen (20.5 vs 18.1 for the runner-up, Random forest). On test it held 19.5 vs 17.2; over all 43 test + forward weeks it was ahead by +1.5 per week with an interval that excludes zero.

*Why not the raw list?* Counting any churn and leaving dunning accounts in, XGBoost's list holds 33.4 churners per 100 vs 9.6 for the rule, but **297 of its 434 raw hits over the test weeks were involuntary**: failing renewal charges that a retention call cannot fix and the billing workflow already handles. That number flatters every model that is good at spotting payment failures, so it is reported below for reference only.

## Setup

* Each Monday, every active account without a pending cancellation is scored; label = paid subscription ends within the next 30 days.
* Train Mondays 2023-03-06 to 2024-12-30; validation 2025-02-03 to 2025-04-28 (tuning); test 2025-06-02 to 2025-08-25 (reported once). Blocks are separated by more than 30 days so no label window is still open when the next block is scored.
* Capacity: 100 call slots per week, so the primary metric is **future voluntary churners per 100 call slots** on the callable list (top 100 after dunning accounts go to billing). Raw precision@100 (any churn, all accounts), recall@100 and PR-AUC are secondary. A random list's precision and PR-AUC both equal the base rate (2.1%), not 0.5.
* Metrics are computed per Monday and averaged across Mondays. Weekly differences are serially correlated (adjacent Mondays share accounts and overlapping 30-day windows), so paired intervals are also computed with a circular block bootstrap over runs of 2, 4 and 6 contiguous weeks; the widest interval is reported.
* **Selection target = the list the team would call.** Every model and every rule variant is tuned and selected on validation **voluntary churners in the weekly top 100 of non-dunning accounts**. Models are trained on any churn.

**What each date block is used for**

| block      |   Mondays | first      | last       | used for                                                                                                                                                                                  |
|:-----------|----------:|:-----------|:-----------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| train      |        96 | 2023-03-06 | 2024-12-30 | fit model parameters                                                                                                                                                                      |
| val        |        13 | 2025-02-03 | 2025-04-28 | tune hyperparameters, choose the rule variant and the model family (voluntary hits@k, non-dunning)                                                                                        |
| test       |        13 | 2025-06-02 | 2025-08-25 | ranking backtest (reported once); ALSO fits the calibrator and the pre-launch dry run (threshold, planning baseline), so it is not out-of-sample for probabilities or the experiment plan |
| experiment |        30 | 2025-09-29 | 2026-04-20 | frozen-model forward check of ranking and calibration; simulated randomized experiment                                                                                                    |

* **A fair baseline.** The rule got the same tuning budget as the models: four sensible variants were scored on the validation weeks and the best one (`fewest_login_days`) is the rule reported on test.

| variant                  |   val voluntary precision@100 (non-dunning) |   val voluntary PR-AUC |
|:-------------------------|--------------------------------------------:|-----------------------:|
| usage_pct_drop           |                                       0.085 |                  0.029 |
| usage_pct_drop_min_prior |                                       0.058 |                  0.021 |
| login_day_drop           |                                       0.051 |                  0.026 |
| fewest_login_days        |                                       0.091 |                  0.043 |

## Model comparison on the list the team would call

Same eligibility for every model (accounts in dunning routed to billing), hit = voluntary churner. *val* = selection weeks, *test* = summer ranking backtest, *forward* = the later experiment-period weeks scored by the frozen models:

| model                         |   val voluntary per 100 (selection) |   test voluntary per 100 |   forward voluntary per 100 |   test PR-AUC (voluntary) |   test raw hits per 100 (any churn, incl. dunning) |
|:------------------------------|------------------------------------:|-------------------------:|----------------------------:|--------------------------:|---------------------------------------------------:|
| Usage-drop rule               |                                9.08 |                     9.38 |                        9.10 |                      0.04 |                                               9.62 |
| Logistic regression           |                                9.46 |                    10.54 |                       10.47 |                      0.05 |                                              21.54 |
| Decision tree (depth-limited) |                               12.77 |                    10.08 |                       13.30 |                      0.05 |                                              32.62 |
| Random forest                 |                               18.08 |                    17.15 |                       20.20 |                      0.08 |                                              31.85 |
| XGBoost                       |                               20.46 |                    19.46 |                       21.37 |                      0.09 |                                              33.38 |
| MLP (PyTorch)                 |                               17.92 |                    17.85 |                       19.83 |                      0.08 |                                              31.00 |

Paired weekly difference against the rule (voluntary churners per list):

| model                         | period   |   weeks |   extra voluntary / week vs rule |   iid CI low |   iid CI high |   block CI low |   block CI high |   weeks better |
|:------------------------------|:---------|--------:|---------------------------------:|-------------:|--------------:|---------------:|----------------:|---------------:|
| Logistic regression           | test     |      13 |                             1.15 |        -0.23 |          2.46 |          -0.23 |            2.54 |              8 |
| Logistic regression           | forward  |      30 |                             1.37 |         0.30 |          2.40 |           0.23 |            2.43 |             20 |
| Decision tree (depth-limited) | test     |      13 |                             0.69 |        -1.08 |          2.46 |          -1.08 |            2.54 |              8 |
| Decision tree (depth-limited) | forward  |      30 |                             4.20 |         2.60 |          5.73 |           2.60 |            5.73 |             24 |
| Random forest                 | test     |      13 |                             7.77 |         6.46 |          9.15 |           6.46 |            9.15 |             13 |
| Random forest                 | forward  |      30 |                            11.10 |         9.70 |         12.57 |           9.70 |           12.57 |             30 |
| XGBoost                       | test     |      13 |                            10.08 |         8.15 |         11.92 |           8.08 |           12.00 |             13 |
| XGBoost                       | forward  |      30 |                            12.27 |        10.57 |         14.10 |          10.57 |           14.23 |             30 |
| MLP (PyTorch)                 | test     |      13 |                             8.46 |         6.54 |         10.31 |           6.54 |           10.31 |             13 |
| MLP (PyTorch)                 | forward  |      30 |                            10.73 |         9.13 |         12.40 |           9.13 |           12.53 |             30 |

Selected on validation: **XGBoost**; runner-up Random forest. Head to head over all 43 test + forward weeks: +1.51 voluntary churners per week (95% CI +0.60 to +2.44; better in 26, worse in 11).

How the XGBoost-vs-rule test interval moves with the bootstrap block length (lag-1 autocorrelation of the weekly difference 0.00):

| block length (weeks)   |   CI low |   CI high |
|:-----------------------|---------:|----------:|
| 1 (iid)                |     8.15 |     11.92 |
| 2                      |     8.08 |     12.00 |
| 4                      |     8.62 |     11.54 |
| 6                      |     9.00 |     11.00 |

## Raw list, for reference (any churn, all accounts including dunning)

| model                         |   precision@100 |   hits per 100 calls |   recall@100 |   lift@100 |   PR-AUC |   ROC-AUC |   F1@100 |   val precision@100 |
|:------------------------------|----------------:|---------------------:|-------------:|-----------:|---------:|----------:|---------:|--------------------:|
| Usage-drop rule               |           0.096 |                9.615 |        0.024 |      4.544 |    0.045 |     0.652 |    0.039 |               0.092 |
| Logistic regression           |           0.215 |               21.538 |        0.054 |     10.200 |    0.084 |     0.752 |    0.087 |               0.181 |
| Decision tree (depth-limited) |           0.326 |               32.615 |        0.082 |     15.435 |    0.093 |     0.755 |    0.131 |               0.319 |
| Random forest                 |           0.318 |               31.846 |        0.080 |     15.070 |    0.127 |     0.795 |    0.128 |               0.318 |
| XGBoost                       |           0.334 |               33.385 |        0.084 |     15.823 |    0.130 |     0.804 |    0.134 |               0.317 |
| MLP (PyTorch)                 |           0.310 |               31.000 |        0.078 |     14.670 |    0.125 |     0.801 |    0.125 |               0.291 |

Recall@100 cannot exceed 100 / (churners that week); with ~397 churners a week, a perfect list would still miss most of them. That is a capacity problem, not a model problem.

### Raw paired weekly comparison against the rule (any churn)

| model                         |   extra hits / week vs rule |   95% CI low |   95% CI high |   weeks better |   weeks worse |   sign-test p |
|:------------------------------|----------------------------:|-------------:|--------------:|---------------:|--------------:|--------------:|
| Logistic regression           |                       11.92 |        10.23 |         13.62 |             13 |             0 |          0.00 |
| Decision tree (depth-limited) |                       23.00 |        20.92 |         24.85 |             13 |             0 |          0.00 |
| Random forest                 |                       22.23 |        20.62 |         23.85 |             13 |             0 |          0.00 |
| XGBoost                       |                       23.77 |        21.38 |         26.15 |             13 |             0 |          0.00 |
| MLP (PyTorch)                 |                       21.38 |        19.69 |         23.00 |             13 |             0 |          0.00 |

![weekly precision](figures/weekly_precision_at_100.png)

![gains](figures/cumulative_gains.png)

Interactive version: [figures/weekly_precision_interactive.html](figures/weekly_precision_interactive.html)

## Leakage check

**1. Point-in-time recomputation.** For three test Mondays, every event on or after the scoring date was deleted (tickets, payments, activity, plan changes, later-filled fields such as resolution times, CSAT, end dates, cancellation reasons) and the features were rebuilt. They must match the production features exactly.

| scoring_date   |   accounts | same_population   | mismatched_features   | passed   |
|:---------------|-----------:|:------------------|:----------------------|:---------|
| 2025-06-02     |      18788 | True              | none                  | True     |
| 2025-07-14     |      18800 | True              | none                  | True     |
| 2025-08-25     |      18765 | True              | none                  | True     |

**2. Split gaps.**

| earlier_block   | later_block   | last_monday_earlier   | its_label_window_closes   | first_monday_later   |   gap_days | passed   |
|:----------------|:--------------|:----------------------|:--------------------------|:---------------------|-----------:|:---------|
| train           | val           | 2024-12-30            | 2025-01-29                | 2025-02-03           |         35 | True     |
| val             | test          | 2025-04-28            | 2025-05-28                | 2025-06-02           |         35 | True     |
| test            | experiment    | 2025-08-25            | 2025-09-24                | 2025-09-29           |         35 | True     |

**3. Single-feature screen** (training weeks; any production feature with AUC >= 0.90 alone would be suspect):

| feature                |   single_feature_auc | suspicious   |
|:-----------------------|---------------------:|:-------------|
| login_days_7           |                0.659 | False        |
| usage_minutes_30       |                0.658 | False        |
| seat_utilization       |                0.657 | False        |
| login_days_30          |                0.656 | False        |
| avg_active_users_30    |                0.652 | False        |
| days_since_last_active |                0.631 | False        |
| usage_minutes_prev_30  |                0.628 | False        |
| login_days_prev_30     |                0.624 | False        |

**4. What leakage would have looked like.** Three realistic leaks: the cancellation reason typed in after the account closes, ticket counts without a time filter, and CSAT answered after scoring. Same XGBoost, same test weeks:

| feature_set             |   test_precision_at_k |   test_recall_at_k |   test_pr_auc |   test_roc_auc |
|:------------------------|----------------------:|-------------------:|--------------:|---------------:|
| honest features         |                 0.326 |              0.082 |         0.130 |          0.804 |
| honest + leaky features |                 0.665 |              0.167 |         0.399 |          0.962 |

| feature                      |   single_feature_auc | suspicious   |
|:-----------------------------|---------------------:|:-------------|
| leak_tickets_all_time        |                0.787 | False        |
| leak_avg_csat_next           |                0.783 | False        |
| leak_has_cancellation_reason |                0.696 | False        |

Adding the leaky columns lifts test precision@100 from 0.33 to 0.67 and ROC-AUC from 0.80 to 0.96: a jump no honest feature gives, which is the 'too good to be true' signature. Note that the single-feature screen flagged only 0 of 3 leaky columns (their solo AUCs are 0.70 to 0.79). Leaks are often only partly predictive on their own, so the screen is a smoke alarm, not a proof; the point-in-time recomputation in check 1 is the primary guard. None of these columns is in the production feature set, and `tests/test_leakage.py` fails if one is added.

## Who does the model miss?

### By churn type

XGBoost:

| churn_type   |   churners |   caught |   recall |
|:-------------|-----------:|---------:|---------:|
| involuntary  |        998 |      297 |    0.298 |
| voluntary    |       4169 |      137 |    0.033 |

Usage-drop rule:

| churn_type   |   churners |   caught |   recall |
|:-------------|-----------:|---------:|---------:|
| involuntary  |        998 |        3 |    0.003 |
| voluntary    |       4169 |      122 |    0.029 |

### By tenure (XGBoost)

| tenure_bucket   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:----------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| 0-3 months      |      27719 |        795 |          131 |     37 |        0.029 |               0.154 |           0.101 |               0.282 |    0.047 |
| 3-12 months     |      65620 |       1472 |          389 |    134 |        0.022 |               0.285 |           0.299 |               0.344 |    0.091 |
| 1-2 years       |      53766 |       1150 |          312 |    109 |        0.021 |               0.223 |           0.240 |               0.349 |    0.095 |
| 2+ years        |      97082 |       1750 |          468 |    154 |        0.018 |               0.339 |           0.360 |               0.329 |    0.088 |

Usage-drop rule, same table:

| tenure_bucket   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:----------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| 0-3 months      |      27719 |        795 |          731 |     67 |        0.029 |               0.154 |           0.562 |               0.092 |    0.084 |
| 3-12 months     |      65620 |       1472 |          133 |     17 |        0.022 |               0.285 |           0.102 |               0.128 |    0.012 |
| 1-2 years       |      53766 |       1150 |           94 |     14 |        0.021 |               0.223 |           0.072 |               0.149 |    0.012 |
| 2+ years        |      97082 |       1750 |          342 |     27 |        0.018 |               0.339 |           0.263 |               0.079 |    0.015 |

![segments](figures/segments_tenure.png)

### By plan (XGBoost)

| plan     |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:---------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| basic    |     109144 |       2971 |          813 |    245 |        0.027 |               0.575 |           0.625 |               0.301 |    0.082 |
| business |      40340 |        468 |          114 |     40 |        0.012 |               0.091 |           0.088 |               0.351 |    0.085 |
| pro      |      94703 |       1728 |          373 |    149 |        0.018 |               0.334 |           0.287 |               0.399 |    0.086 |

### By industry: the education summer dip

XGBoost:

| industry   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:-----------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| agency     |      45048 |        934 |          207 |     64 |        0.021 |               0.181 |           0.159 |               0.309 |    0.069 |
| education  |      29323 |        597 |          141 |     44 |        0.020 |               0.116 |           0.108 |               0.312 |    0.074 |
| finance    |      29287 |        633 |          144 |     59 |        0.022 |               0.123 |           0.111 |               0.410 |    0.093 |
| healthcare |      28597 |        587 |          171 |     47 |        0.021 |               0.114 |           0.132 |               0.275 |    0.080 |
| retail     |      44477 |        880 |          259 |     98 |        0.020 |               0.170 |           0.199 |               0.378 |    0.111 |
| software   |      67455 |       1536 |          378 |    122 |        0.023 |               0.297 |           0.291 |               0.323 |    0.079 |

Usage-drop rule:

| industry   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:-----------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| agency     |      45048 |        934 |          190 |     15 |        0.021 |               0.181 |           0.146 |               0.079 |    0.016 |
| education  |      29323 |        597 |          411 |     32 |        0.020 |               0.116 |           0.316 |               0.078 |    0.054 |
| finance    |      29287 |        633 |          137 |     17 |        0.022 |               0.123 |           0.105 |               0.124 |    0.027 |
| healthcare |      28597 |        587 |          111 |     17 |        0.021 |               0.114 |           0.085 |               0.153 |    0.029 |
| retail     |      44477 |        880 |          157 |     10 |        0.020 |               0.170 |           0.121 |               0.064 |    0.011 |
| software   |      67455 |       1536 |          294 |     34 |        0.023 |               0.297 |           0.226 |               0.116 |    0.022 |

### By behavioural cluster (k-means fitted on training weeks)

| behaviour_cluster             |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:------------------------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| C0: high usage_change         |      17311 |        349 |           49 |     12 |        0.020 |               0.068 |           0.038 |               0.245 |    0.034 |
| C1: high login_days_30        |     122257 |       1337 |            5 |      1 |        0.011 |               0.259 |           0.004 |               0.200 |    0.001 |
| C2: low login_days_30         |      88875 |       2739 |          391 |    100 |        0.031 |               0.530 |           0.301 |               0.256 |    0.037 |
| C3: high payment_failures_90d |       8364 |        540 |          787 |    299 |        0.065 |               0.105 |           0.605 |               0.380 |    0.554 |
| C4: high open_tickets         |       7380 |        202 |           68 |     22 |        0.027 |               0.039 |           0.052 |               0.324 |    0.109 |

### Case files

Highest-ranked accounts that did **not** churn (false positives):

| scoring_date        |   account_id |   rank |   score_xgboost |   churn_30d |   login_days_30 |   usage_change |   tenure_days |   days_until_renewal |   open_tickets |   payment_failures_30d |   in_dunning | plan   | billing_cycle   | industry   | model_reasons                                                                           |
|:--------------------|-------------:|-------:|----------------:|------------:|----------------:|---------------:|--------------:|---------------------:|---------------:|-----------------------:|-------------:|:-------|:----------------|:-----------|:----------------------------------------------------------------------------------------|
| 2025-06-09 00:00:00 |        39636 |   1.00 |            0.73 |           0 |              30 |          -0.27 |           132 |                  -12 |              0 |                      3 |            1 | basic  | monthly         | software   | renewal overdue by 12 days; failed payments in last 30 days: 3; renewal payment failing |
| 2025-08-04 00:00:00 |        37208 |   1.00 |            0.72 |           0 |               3 |          -0.73 |           281 |                  -11 |              1 |                      3 |            1 | basic  | monthly         | software   | renewal overdue by 11 days; failed payments in last 30 days: 3; seat utilization: 5%    |
| 2025-08-11 00:00:00 |        35769 |   1.00 |            0.70 |           0 |               6 |          -0.47 |           342 |                  -12 |              0 |                      3 |            1 | basic  | monthly         | retail     | renewal overdue by 12 days; failed payments in last 30 days: 3; seat utilization: 4%    |
| 2025-07-21 00:00:00 |        42322 |   1.00 |            0.66 |           0 |               9 |           1.48 |            70 |                  -10 |              0 |                      3 |            1 | basic  | monthly         | retail     | renewal overdue by 10 days; failed payments in last 30 days: 3; tenure: 70 days         |
| 2025-06-16 00:00:00 |        41405 |   1.00 |            0.66 |           0 |              24 |          -0.62 |            69 |                   -9 |              0 |                      3 |            1 | pro    | monthly         | agency     | renewal overdue by 9 days; failed payments in last 30 days: 3; renewal payment failing  |

Churners the list missed, ranked furthest down (false negatives):

| scoring_date        |   account_id |     rank |   score_xgboost |   churn_30d | churn_type   |   login_days_30 |   usage_change |   tenure_days |   days_until_renewal |   open_tickets |   payment_failures_30d |   in_dunning | plan     | billing_cycle   | industry   | model_reasons                                                                                |
|:--------------------|-------------:|---------:|----------------:|------------:|:-------------|----------------:|---------------:|--------------:|---------------------:|---------------:|-----------------------:|-------------:|:---------|:----------------|:-----------|:---------------------------------------------------------------------------------------------|
| 2025-07-07 00:00:00 |        16811 | 13905.00 |            0.01 |           1 | involuntary  |              29 |          -0.11 |          1702 |                    8 |              0 |                      0 |            0 | pro      | monthly         | agency     | usage minutes in prior 30 days: 10,559; login days in prior 30: 30; seats: 50                |
| 2025-07-28 00:00:00 |        27212 | 13423.00 |            0.01 |           1 | voluntary    |              30 |          -0.35 |           657 |                    3 |              0 |                      0 |            0 | pro      | monthly         | healthcare | login days in prior 30: 29; billing cycle: monthly; avg active users: 2.5                    |
| 2025-08-11 00:00:00 |        13244 | 13339.00 |            0.01 |           1 | involuntary  |              30 |           0.99 |          1222 |                    8 |              0 |                      0 |            0 | pro      | monthly         | agency     | usage minutes in prior 30 days: 1,948; login days in prior 30: 29; login days in last 30: 30 |
| 2025-06-09 00:00:00 |         5299 | 12158.00 |            0.01 |           1 | voluntary    |              30 |           0.62 |          1958 |                   22 |              0 |                      0 |            0 | business | monthly         | education  | renewal in 22 days; usage minutes in prior 30 days: 10,213; login days in prior 30: 30       |
| 2025-06-30 00:00:00 |        28008 | 11942.00 |            0.01 |           1 | involuntary  |              29 |           0.47 |           599 |                    1 |              0 |                      0 |            0 | basic    | monthly         | finance    | usage minutes in last 30 days: 2,302; MRR: $49; login days in prior 30: 29                   |

![importance](figures/shap_importance.png)

## What I would change

* **Involuntary churn is a different problem.** Failed-renewal accounts are cheap to predict but outreach about product adoption cannot fix a declined card. Route `in_dunning` accounts to a billing/dunning workflow and spend the 100 calls on voluntary risk.
* **Monthly vs annual.** Annual accounts can only churn at renewal; most of their risk sits in the weeks before it. A separate list (or a renewal-window feature interaction) keeps them from crowding out monthly accounts.
* **Seasonality.** The rule flags education accounts every summer although their churn risk does not rise; the model learns this from `industry` x time-of-year. Keep the seasonal features and check this slice each June.
* **Budget-driven churn is invisible** in product data (no usage drop, no tickets). Accept those misses or add firmographic signals (funding news, headcount changes).
* **Risk is not the same as being saveable.** The next step is to target by expected *uplift* using the experiment's randomized data (see the experiment report).