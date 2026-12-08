# Evaluation report: who should the retention team call this week?

> **Data notice:** every number below comes from the clearly labeled *synthetic* subscription world in `src/churnlab/data/synthetic.py`. The numbers show the method; they say nothing about real customers.

## Decision

On 13 held-out test Mondays (2025-06-02 to 2025-08-25), the XGBoost list put **33.3 future churners in each top-100 list** versus **9.6 for the usage-drop rule** and 2.1 expected from a random list. That is **+23.7 churners reached per week** (95% CI +21.6 to +25.8, bootstrap over weeks); the model beat the rule in 13 of 13 weeks. XGBoost vs logistic regression: +11.8 hits/week (95% CI +9.9 to +13.8).

**Read this number first.** Much of the raw list is accounts whose renewal card is already failing: easy to predict, but a billing problem, not a call. With those routed to the dunning workflow, the XGBoost list reaches **19.4 voluntary churners per 100 calls** versus 9.4 for the rule and 11.0 for logistic regression (2.1x the rule). That is the list the team would call.

**Recommendation:** replace the usage-drop rule with the XGBoost list (33.3 vs 9.6 churners per list). Logistic regression (21.5) is easier to audit but finds clearly fewer churners (XGBoost +11.8 hits/week, CI excludes zero), so it is the fallback only if the boosted model cannot be supported in production; it still beats the rule.

## Setup

* Each Monday, every active account without a pending cancellation is scored; label = paid subscription ends within the next 30 days.
* Train Mondays 2023-03-06 to 2024-12-30; validation 2025-02-03 to 2025-04-28 (tuning); test 2025-06-02 to 2025-08-25 (reported once). Blocks are separated by more than 30 days so no label window is still open when the next block is scored.
* Capacity: 100 calls per week, so the primary metric is precision@100 (share of the list that churns) and recall@100. PR-AUC is secondary. A random list's precision and PR-AUC both equal the base rate (2.1%), not 0.5.
* Metrics are computed per Monday and averaged across Mondays.
* **A fair baseline.** The rule got the same tuning budget as the models: four sensible variants were scored on the validation weeks and the best one (`fewest_login_days`) is the rule reported on test.

| variant                  |   val precision@100 |   val PR-AUC |
|:-------------------------|--------------------:|-------------:|
| usage_pct_drop           |               0.091 |        0.032 |
| usage_pct_drop_min_prior |               0.057 |        0.024 |
| login_day_drop           |               0.055 |        0.028 |
| fewest_login_days        |               0.092 |        0.043 |

## Model comparison (test weeks)

| model                         |   precision@100 |   hits per 100 calls |   recall@100 |   lift@100 |   PR-AUC |   ROC-AUC |   F1@100 |   val precision@100 |
|:------------------------------|----------------:|---------------------:|-------------:|-----------:|---------:|----------:|---------:|--------------------:|
| Usage-drop rule               |           0.096 |                9.615 |        0.024 |      4.544 |    0.045 |     0.652 |    0.039 |               0.092 |
| Logistic regression           |           0.215 |               21.462 |        0.054 |     10.170 |    0.084 |     0.751 |    0.086 |               0.181 |
| Decision tree (depth-limited) |           0.326 |               32.615 |        0.082 |     15.435 |    0.093 |     0.755 |    0.131 |               0.319 |
| Random forest                 |           0.318 |               31.846 |        0.080 |     15.070 |    0.127 |     0.795 |    0.128 |               0.318 |
| XGBoost                       |           0.333 |               33.308 |        0.084 |     15.777 |    0.130 |     0.804 |    0.134 |               0.331 |
| MLP (PyTorch)                 |           0.310 |               31.000 |        0.078 |     14.670 |    0.125 |     0.801 |    0.125 |               0.291 |

### The list the team would actually call

Accounts whose renewal charge is failing (`in_dunning`) are high-risk but are a billing problem, so in operation they are routed to the dunning workflow and the 100 calls go to the remaining accounts:

| model               |   precision@100 (any churn) |   voluntary churners per 100 calls |   PR-AUC |
|:--------------------|----------------------------:|-----------------------------------:|---------:|
| Usage-drop rule     |                       0.096 |                              9.385 |    0.045 |
| Logistic regression |                       0.117 |                             11.000 |    0.056 |
| XGBoost             |                       0.197 |                             19.385 |    0.086 |

Recall@100 cannot exceed 100 / (churners that week); with ~397 churners a week, a perfect list would still miss most of them. That is a capacity problem, not a model problem.

### Paired weekly comparison against the rule

| model                         |   extra hits / week vs rule |   95% CI low |   95% CI high |   weeks better |   weeks worse |   sign-test p |
|:------------------------------|----------------------------:|-------------:|--------------:|---------------:|--------------:|--------------:|
| Logistic regression           |                       11.85 |         9.92 |         13.69 |             13 |             0 |          0.00 |
| Decision tree (depth-limited) |                       23.00 |        20.92 |         24.85 |             13 |             0 |          0.00 |
| Random forest                 |                       22.23 |        20.62 |         23.85 |             13 |             0 |          0.00 |
| XGBoost                       |                       23.69 |        21.62 |         25.85 |             13 |             0 |          0.00 |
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
| involuntary  |        998 |      313 |    0.314 |
| voluntary    |       4169 |      120 |    0.029 |

Usage-drop rule:

| churn_type   |   churners |   caught |   recall |
|:-------------|-----------:|---------:|---------:|
| involuntary  |        998 |        3 |    0.003 |
| voluntary    |       4169 |      122 |    0.029 |

### By tenure (XGBoost)

| tenure_bucket   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:----------------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| 0-3 months      |      27719 |        795 |          112 |     35 |        0.029 |               0.154 |           0.086 |               0.312 |    0.044 |
| 3-12 months     |      65620 |       1472 |          426 |    139 |        0.022 |               0.285 |           0.328 |               0.326 |    0.094 |
| 1-2 years       |      53766 |       1150 |          331 |    111 |        0.021 |               0.223 |           0.255 |               0.335 |    0.097 |
| 2+ years        |      97082 |       1750 |          431 |    148 |        0.018 |               0.339 |           0.332 |               0.343 |    0.085 |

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
| basic    |     109144 |       2971 |          743 |    230 |        0.027 |               0.575 |           0.572 |               0.310 |    0.077 |
| business |      40340 |        468 |          132 |     47 |        0.012 |               0.091 |           0.102 |               0.356 |    0.100 |
| pro      |      94703 |       1728 |          425 |    156 |        0.018 |               0.334 |           0.327 |               0.367 |    0.090 |

### By industry: the education summer dip

XGBoost:

| industry   |   accounts |   churners |   list_slots |   hits |   churn_rate |   share_of_churners |   share_of_list |   precision_in_list |   recall |
|:-----------|-----------:|-----------:|-------------:|-------:|-------------:|--------------------:|----------------:|--------------------:|---------:|
| agency     |      45048 |        934 |          201 |     65 |        0.021 |               0.181 |           0.155 |               0.323 |    0.070 |
| education  |      29323 |        597 |          191 |     45 |        0.020 |               0.116 |           0.147 |               0.236 |    0.075 |
| finance    |      29287 |        633 |          151 |     59 |        0.022 |               0.123 |           0.116 |               0.391 |    0.093 |
| healthcare |      28597 |        587 |          163 |     48 |        0.021 |               0.114 |           0.125 |               0.294 |    0.082 |
| retail     |      44477 |        880 |          244 |     97 |        0.020 |               0.170 |           0.188 |               0.398 |    0.110 |
| software   |      67455 |       1536 |          350 |    119 |        0.023 |               0.297 |           0.269 |               0.340 |    0.077 |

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
| C0: high usage_change         |      17311 |        349 |           46 |     12 |        0.020 |               0.068 |           0.035 |               0.261 |    0.034 |
| C1: high login_days_30        |     122257 |       1337 |            2 |      0 |        0.011 |               0.259 |           0.002 |               0.000 |    0.000 |
| C2: low login_days_30         |      88875 |       2739 |          391 |     96 |        0.031 |               0.530 |           0.301 |               0.246 |    0.035 |
| C3: high payment_failures_90d |       8364 |        540 |          811 |    307 |        0.065 |               0.105 |           0.624 |               0.379 |    0.569 |
| C4: high open_tickets         |       7380 |        202 |           50 |     18 |        0.027 |               0.039 |           0.038 |               0.360 |    0.089 |

### Case files

Highest-ranked accounts that did **not** churn (false positives):

| scoring_date        |   account_id |   rank |   score_xgboost |   churn_30d |   login_days_30 |   usage_change |   tenure_days |   days_until_renewal |   open_tickets |   payment_failures_30d |   in_dunning | plan   | billing_cycle   | industry   | model_reasons                                                                        |
|:--------------------|-------------:|-------:|----------------:|------------:|----------------:|---------------:|--------------:|---------------------:|---------------:|-----------------------:|-------------:|:-------|:----------------|:-----------|:-------------------------------------------------------------------------------------|
| 2025-08-11 00:00:00 |        35769 |   1.00 |            0.67 |           0 |               6 |          -0.47 |           342 |                  -12 |              0 |                      3 |            1 | basic  | monthly         | retail     | renewal overdue by 12 days; failed payments in last 30 days: 3; seat utilization: 4% |
| 2025-08-04 00:00:00 |        37208 |   1.00 |            0.62 |           0 |               3 |          -0.73 |           281 |                  -11 |              1 |                      3 |            1 | basic  | monthly         | software   | renewal overdue by 11 days; failed payments in last 30 days: 3; seat utilization: 5% |
| 2025-08-11 00:00:00 |        42915 |   3.00 |            0.59 |           0 |              20 |           0.08 |            68 |                   -8 |              0 |                      3 |            1 | basic  | monthly         | healthcare | renewal overdue by 8 days; failed payments in last 30 days: 3; tenure: 68 days       |
| 2025-08-11 00:00:00 |        42998 |   4.00 |            0.59 |           0 |              16 |          -0.02 |            65 |                   -5 |              0 |                      3 |            1 | basic  | monthly         | software   | renewal overdue by 5 days; failed payments in last 30 days: 3; tenure: 65 days       |
| 2025-08-18 00:00:00 |        42998 |   2.00 |            0.59 |           0 |              15 |          -0.22 |            72 |                  -12 |              0 |                      3 |            1 | basic  | monthly         | software   | renewal overdue by 12 days; failed payments in last 30 days: 3; tenure: 72 days      |

Churners the list missed, ranked furthest down (false negatives):

| scoring_date        |   account_id |     rank |   score_xgboost |   churn_30d | churn_type   |   login_days_30 |   usage_change |   tenure_days |   days_until_renewal |   open_tickets |   payment_failures_30d |   in_dunning | plan     | billing_cycle   | industry   | model_reasons                                                                         |
|:--------------------|-------------:|---------:|----------------:|------------:|:-------------|----------------:|---------------:|--------------:|---------------------:|---------------:|-----------------------:|-------------:|:---------|:----------------|:-----------|:--------------------------------------------------------------------------------------|
| 2025-06-16 00:00:00 |        34686 | 14271.00 |            0.01 |           1 | involuntary  |              30 |          -0.18 |           328 |                    2 |              0 |                      0 |            0 | business | monthly         | software   | usage minutes in prior 30 days: 25,659; login days in prior 30: 30; tenure: 328 days  |
| 2025-06-09 00:00:00 |        29081 | 14006.00 |            0.01 |           1 | voluntary    |              30 |           0.13 |           535 |                    5 |              0 |                      0 |            0 | business | monthly         | agency     | usage minutes in prior 30 days: 41,060; login days in prior 30: 30; company size: 51+ |
| 2025-07-21 00:00:00 |         8962 | 13400.00 |            0.01 |           1 | involuntary  |              29 |          -0.64 |          1731 |                    9 |              0 |                      0 |            0 | pro      | monthly         | education  | seats: 9; usage change vs prior 30 days: -64%; login days in prior 30: 30             |
| 2025-07-21 00:00:00 |        31675 | 12163.00 |            0.01 |           1 | voluntary    |              19 |           0.60 |           479 |                    1 |              0 |                      0 |            0 | basic    | monthly         | finance    | time of year; MRR: $49; tenure: 479 days                                              |
| 2025-06-02 00:00:00 |         8125 | 12062.00 |            0.01 |           1 | involuntary  |              21 |           0.66 |           983 |                    7 |              0 |                      0 |            0 | basic    | monthly         | retail     | time of year; MRR: $49; tickets in last 90 days: 2                                    |

![importance](figures/shap_importance.png)

## What I would change

* **Involuntary churn is a different problem.** Failed-renewal accounts are cheap to predict but outreach about product adoption cannot fix a declined card. Route `in_dunning` accounts to a billing/dunning workflow and spend the 100 calls on voluntary risk.
* **Monthly vs annual.** Annual accounts can only churn at renewal; most of their risk sits in the weeks before it. A separate list (or a renewal-window feature interaction) keeps them from crowding out monthly accounts.
* **Seasonality.** The rule flags education accounts every summer although their churn risk does not rise; the model learns this from `industry` x time-of-year. Keep the seasonal features and check this slice each June.
* **Budget-driven churn is invisible** in product data (no usage drop, no tickets). Accept those misses or add firmographic signals (funding news, headcount changes).
* **Risk is not the same as being saveable.** The next step is to target by expected *uplift* using the experiment's randomized data (see the experiment report).