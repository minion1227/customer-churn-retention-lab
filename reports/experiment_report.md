# Experiment report: does proactive outreach prevent enough cancellations to pay for itself?

> **SIMULATION NOTICE.** No real customers were contacted. Outcomes come from a labeled simulation on the synthetic world, with a known true effect, to show how the experiment would be analysed and decided. It cannot establish that outreach works for real customers.

**What each date block is used for.** The summer test block plans this experiment (dry run, threshold, baseline) and fits the calibrator; the experiment weeks are the first period the frozen model had not seen.

| block      |   Mondays | first      | last       | used for                                                                                                                                                                                  |
|:-----------|----------:|:-----------|:-----------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| train      |        96 | 2023-03-06 | 2024-12-30 | fit model parameters                                                                                                                                                                      |
| val        |        13 | 2025-02-03 | 2025-04-28 | tune hyperparameters, choose the rule variant and the model family (voluntary hits@k, non-dunning)                                                                                        |
| test       |        13 | 2025-06-02 | 2025-08-25 | ranking backtest (reported once); ALSO fits the calibrator and the pre-launch dry run (threshold, planning baseline), so it is not out-of-sample for probabilities or the experiment plan |
| experiment |        30 | 2025-09-29 | 2026-04-20 | frozen-model forward check of ranking and calibration; simulated randomized experiment                                                                                                    |

## Pre-registered design

* **Unit:** account. **Eligibility:** each Monday, accounts that have never been assigned, are not in dunning, and whose calibrated 30-day churn probability is at least **10%** (the risk threshold). **Cohort:** the 200 highest-risk eligible accounts (fewer if fewer qualify). **Assignment:** salted SHA-256 hash rank -> 1:1, at most 100 treated (capacity). Assignment is stored and sticky: an account that reappears keeps its arm and is analysed once, at its first eligible week.
* **Treatment:** one proactive support outreach offering help with setup or product adoption. **Control:** usual service and communications.
* **Primary outcome:** churn within 30 days of assignment (paid subscription ends). **Analysis:** intent-to-treat (by assigned arm, including accounts that ignored the outreach), difference in churn rates with a Newcombe 95% CI. **Single readout** after the last cohort's outcome window closes.
* **Economics:** cost **$15 per assigned account** (one outreach attempt: specialist time is spent whether or not the account engages, so the cost is charged to every treated account, matching the intent-to-treat effect); value of a prevented cancellation $600 (12-month gross margin). **Break-even reduction = 2.5 pp** per assigned account.
* **Minimum worthwhile effect:** 3 pp (from 14% to 11%): above break-even with margin for program overhead.
* **Sample size** (alpha 0.05, power 80%, two-sided, Cohen's h 0.092): **1,856 per arm** -> 20.0 weeks of enrollment at ~93 treated/week, readout after ~24 weeks. Planned: 30 weeks = 2,781 per arm.
* If the 3 pp were the effect per *reached* account (reach 65%), the ITT effect would be smaller and ~4,563 per arm would be needed.
* **Decision rule (net value per assigned account = reduction x value - cost):** SCALE if the lower 95% bound > 0; STOP if the upper bound < 0; otherwise ITERATE. Equivalently: SCALE needs the lower 95% bound of the ITT reduction to clear the 2.5 pp break-even, not zero.
* **Guardrails:** assignment reconciliation (treated counts are fixed by design each week, so they must match exactly); no early stopping on weekly peeks. **Complaint rate: pre-registered but NOT MEASURED** in this simulation (the synthetic world has no complaint outcome); a real launch must log it before the readout.

### Power for the decision rule, not just for significance

The sample size above gives 80% power to show a 3 pp effect is **different from zero**. The rule needs more: the lower bound must clear 2.5 pp. With 1,856 per arm and a true 3 pp effect, the rule says SCALE only **7%** of the time. The table simulates 20,000 trials per row at the achieved sample size (1,787 treated, 1,777 control; planning baseline 13.6%) and gives the sample needed for 80% P(SCALE) at the observed enrollment rate (~60 treated per week):

|   true reduction (pp) |   P(scale) |   P(iterate) |   P(stop) |   P(CI excludes 0) | n per arm for 80% P(scale)   | weeks at observed rate   |
|----------------------:|-----------:|-------------:|----------:|-------------------:|:-----------------------------|:-------------------------|
|                  0.00 |       0.00 |         0.42 |      0.58 |               0.03 | never                        | never                    |
|                  1.00 |       0.00 |         0.73 |      0.26 |               0.14 | never                        | never                    |
|                  2.00 |       0.01 |         0.92 |      0.07 |               0.43 | never                        | never                    |
|                  2.50 |       0.03 |         0.95 |      0.03 |               0.62 | never                        | never                    |
|                  3.00 |       0.07 |         0.93 |      0.01 |               0.78 | 66,879                       | 1,123                    |
|                  4.00 |       0.28 |         0.72 |      0.00 |               0.96 | 7,153                        | 120                      |
|                  5.00 |       0.66 |         0.34 |      0.00 |               1.00 | 2,473                        | 42                       |
|                  6.00 |       0.93 |         0.07 |      0.00 |               1.00 | 1,208                        | 20                       |

![decision power](figures/experiment_decision_power.png)

**What this means.** A 3 pp effect is only 0.5 pp above break-even, so proving profitability at that size needs ~66,879 accounts per arm (~1,123 weeks of enrollment): not feasible. At this capacity the experiment can confirm profit only for large effects (about 5 pp or more), and can STOP a program that does nothing. A smaller but profitable effect will usually come back ITERATE. The realistic next step is to raise the effect per contact (target accounts outreach can help, see uplift below) rather than to run longer.

### Pre-launch dry run: choosing the risk threshold

The sticky enrollment rule was replayed on the 13 most recent closed weeks (the model's test weeks, before launch). A fresh top-N list every week stays risky, but a never-re-enrolled pool does not: after the first week's backlog only *newly* at-risk accounts qualify. The threshold is the highest one whose weekly flow of new accounts fills ~90% of the cohort; its observed churn is the planning baseline.

|   threshold |   first_week_cohort |   new_per_week |   min_per_week |   control_churn |
|------------:|--------------------:|---------------:|---------------:|----------------:|
|       0.030 |             200.000 |        200.000 |        200.000 |           0.134 |
|       0.040 |             200.000 |        200.000 |        200.000 |           0.134 |
|       0.050 |             200.000 |        200.000 |        200.000 |           0.134 |
|       0.060 |             200.000 |        200.000 |        200.000 |           0.134 |
|       0.080 |             200.000 |        200.000 |        200.000 |           0.134 |
|       0.100 |             200.000 |        185.417 |        153.000 |           0.136 |
|       0.120 |             158.000 |        129.250 |         98.000 |           0.160 |
|       0.150 |              73.000 |         68.000 |         55.000 |           0.196 |
|       0.200 |              32.000 |         27.083 |         16.000 |           0.258 |

Chosen threshold: **10%** -> planning baseline **13.6%** control churn, ~93 treated per week.

### Sample size by effect size, power and allocation

|   reduction_pp |   power |   control_to_treat |   n_treatment |   n_control |   enrollment_weeks |   weeks_to_readout |
|---------------:|--------:|-------------------:|--------------:|------------:|-------------------:|-------------------:|
|            2.0 |     0.8 |                1.0 |        4330.0 |      4330.0 |               46.7 |               51.0 |
|            2.0 |     0.8 |                2.0 |        3248.0 |      6495.0 |               35.0 |               39.3 |
|            2.0 |     0.9 |                1.0 |        5797.0 |      5797.0 |               62.5 |               66.8 |
|            2.0 |     0.9 |                2.0 |        4348.0 |      8695.0 |               46.9 |               51.2 |
|            3.0 |     0.8 |                1.0 |        1856.0 |      1856.0 |               20.0 |               24.3 |
|            3.0 |     0.8 |                2.0 |        1392.0 |      2783.0 |               15.0 |               19.3 |
|            3.0 |     0.9 |                1.0 |        2484.0 |      2484.0 |               26.8 |               31.1 |
|            3.0 |     0.9 |                2.0 |        1863.0 |      3726.0 |               20.1 |               24.4 |
|            4.0 |     0.8 |                1.0 |        1003.0 |      1003.0 |               10.8 |               15.1 |
|            4.0 |     0.8 |                2.0 |         753.0 |      1505.0 |                8.1 |               12.4 |
|            4.0 |     0.9 |                1.0 |        1343.0 |      1343.0 |               14.5 |               18.8 |
|            4.0 |     0.9 |                2.0 |        1007.0 |      2014.0 |               10.9 |               15.1 |
|            5.0 |     0.8 |                1.0 |         615.0 |       615.0 |                6.6 |               10.9 |
|            5.0 |     0.8 |                2.0 |         461.0 |       922.0 |                5.0 |                9.3 |
|            5.0 |     0.9 |                1.0 |         823.0 |       823.0 |                8.9 |               13.2 |
|            5.0 |     0.9 |                2.0 |         618.0 |      1235.0 |                6.7 |               11.0 |

### Smallest detectable effect as enrollment grows (80% power, 1:1)

|   weeks |   n_treatment |   mde_pp |
|--------:|--------------:|---------:|
|    4.00 |        372.00 |     6.24 |
|    8.00 |        744.00 |     4.59 |
|   12.00 |       1116.00 |     3.81 |
|   16.00 |       1488.00 |     3.33 |
|   20.00 |       1860.00 |     3.00 |
|   24.00 |       2232.00 |     2.75 |
|   28.00 |       2604.00 |     2.55 |
|   32.00 |       2976.00 |     2.40 |
|   36.00 |       3348.00 |     2.26 |
|   40.00 |       3720.00 |     2.15 |
|   44.00 |       4092.00 |     2.06 |
|   48.00 |       4464.00 |     1.97 |
|   52.00 |       4836.00 |     1.90 |

## Results (simulated)

* **Enrollment vs plan:** 1,787 treated over 30 weeks (~60/week: 84/week in the first 4 weeks, 49/week in the last 8) against the ~93/week the dry run predicted and the 2,781 planned. The never-re-enrolled pool thins once the launch backlog is used up, and the dry run replayed summer weeks while enrollment ran through winter. Achieved n is BELOW the 1,856 required: the readout is under-powered and should be extended, not read early. Next time: replay the dry run over a full year and plan on the late-period flow.
* **Assignment check (matches the mechanism):** each week's treated count is fixed at min(100, ceil(cohort / 2)), so a pooled 50:50 sample-ratio test says little (10 odd-sized cohorts round towards treatment by design). Expected vs observed counts matched in **30 of 30 weeks** (1,787 treatment / 1,777 control expected; 1,787 / 1,777 analysed); duplicate assignments 0, duplicate outcomes 0, assigned without an outcome 0 -> **pass**.
* **Within-week permutation test** (2,000 re-randomizations, arms shuffled inside each weekly cohort): largest standardized covariate difference 0.069; smallest balance p = 0.04 across 5 pre-treatment covariates; randomization p-value for the ITT difference 0.003. 1 of 5 covariates (risk_score) has p < 0.05, about what chance gives across 5 checks; the largest standardized difference (0.07) is far below the 0.1 usually treated as meaningful, and the covariate-adjusted estimate below corrects for it.
* **Churn:** control 16.7% vs treatment 13.1%.
* **ITT reduction: 3.56 pp** (95% CI 1.23 to 5.90; p = 0.0028) = about **3.6 fewer cancellations per 100 accounts assigned to outreach**.
* Covariate-adjusted (Lin 2013, HC2): 3.13 pp (95% CI 0.83 to 5.42); variance reduction 3.3%.
* Reached 64% of treated accounts; effect among those who engaged (CACE): 5.53 pp.
* **Cost per cancellation prevented: $421** (bootstrap 95% CI $254 to $1192).
* **Net value per assigned account: $6.38** (95% CI -$7.64 to $20.40) -> $638 per 100 accounts assigned to outreach.
* Bayesian check (flat priors): P(reduction > 0) = 0.998; P(reduction > break-even) = 0.814.

**Decision: ITERATE: point estimate is profitable but the interval includes losses; keep the program at current capacity and extend or target better (uplift).**

![effect](figures/experiment_effect.png)

The simulator's true ITT effect was **2.99 pp**; the estimate recovered it within its interval.

## Heterogeneity (exploratory, pre-treatment segments)

Segment results are hypotheses for the next experiment, not conclusions: with several segments, one 'significant' difference is expected by chance.

**By risk tier**

| risk_tier          |    n |   churn_control |   churn_treatment |   reduction |   ci_low |   ci_high |
|:-------------------|-----:|----------------:|------------------:|------------:|---------:|----------:|
| lower risk third   | 1188 |           0.124 |             0.105 |       0.018 |   -0.018 |     0.055 |
| middle third       | 1188 |           0.136 |             0.125 |       0.011 |   -0.028 |     0.049 |
| highest risk third | 1188 |           0.240 |             0.162 |       0.078 |    0.032 |     0.123 |

**By plan**

| plan     |    n |   churn_control |   churn_treatment |   reduction |   ci_low |   ci_high |
|:---------|-----:|----------------:|------------------:|------------:|---------:|----------:|
| basic    | 2176 |           0.164 |             0.108 |       0.057 |    0.028 |     0.085 |
| business |  296 |           0.194 |             0.191 |       0.003 |   -0.086 |     0.094 |
| pro      | 1092 |           0.165 |             0.160 |       0.005 |   -0.039 |     0.049 |

**By has open ticket**

| has_open_ticket   |    n |   churn_control |   churn_treatment |   reduction |   ci_low |   ci_high |
|:------------------|-----:|----------------:|------------------:|------------:|---------:|----------:|
| no open ticket    | 3298 |           0.166 |             0.129 |       0.036 |    0.012 |     0.061 |
| open ticket       |  266 |           0.178 |             0.153 |       0.025 |   -0.065 |     0.115 |

**By payment issue**

| payment_issue          |    n |   churn_control |   churn_treatment |   reduction |   ci_low |   ci_high |
|:-----------------------|-----:|----------------:|------------------:|------------:|---------:|----------:|
| no payment failure     | 3417 |           0.163 |             0.130 |       0.034 |    0.010 |     0.057 |
| recent payment failure |  147 |           0.235 |             0.167 |       0.068 |   -0.066 |     0.193 |

Ground truth the analyst would *not* see (simulator only): outreach saves onboarding and low-engagement churners much more often than budget or failed-payment churners:

| true_churn_driver   |   accounts |   would_churn |   true_save_prob |
|:--------------------|-----------:|--------------:|-----------------:|
| budget              |         29 |            12 |            0.020 |
| involuntary         |         20 |             1 |            0.030 |
| low_engagement      |        567 |           255 |            0.300 |
| onboarding          |         43 |            30 |            0.400 |
| support_friction    |          2 |             0 |            0.200 |
| (would not churn)   |       1126 |             0 |          nan     |

This is the case for **uplift targeting**: the highest-risk accounts include many failed-payment and budget churners that outreach cannot save (Ascarza 2018, *Retention Futility*). The randomized data from this experiment is exactly what an uplift model (T-learner / causal forest) would be trained on.

## Is the analysis plan trustworthy? (Monte Carlo, simulated outcomes redrawn)

| estimator          |   bias |   rmse |    mae |   ci_coverage |   power |
|:-------------------|-------:|-------:|-------:|--------------:|--------:|
| Unadjusted ITT     | 0.0004 | 0.0121 | 0.0098 |        0.9467 |  0.6933 |
| Covariate-adjusted | 0.0005 | 0.0119 | 0.0096 |        0.9467 |  0.7267 |

Mean true effect across draws 2.99 pp. Bias near zero and ~95% coverage mean the estimator and its interval behave as advertised; RMSE/MAE are in probability units. The `power` column is significance against zero. **Against the decision rule**, the same redraws said SCALE 6%, ITERATE 94% and STOP 0% of the time: at a true effect this close to break-even, ITERATE is the expected answer, not bad luck.

**Peeking:** under a true null effect, testing at each of 27 weekly looks and stopping at the first p < 0.05 declared a 'win' 22.0% of the time, versus 5.2% for the single planned readout (nominal 5%; Monte Carlo SE 0.7 pp over 1000 null runs).

![peeking](figures/experiment_peeking.png)

## Frozen model calibration on a later period (experiment weeks)

The calibrator was fitted on the summer test weeks; nothing was refitted after that. The experiment period (2025-09-29 to 2026-04-20) is the first period it had not seen. Labels here are the no-outreach outcomes the synthetic world records for every account; in production only control-arm and never-contacted accounts would give this check.

Calibration method: **beta**, fitted on the test weeks and chosen by a pre-specified rule (rank-preserving only; within 1% of best log loss; then smallest weekly error in expected churners on the call list (two-fold time split inside the calibration block)). Brier 0.0189, log loss 0.0845.

**On the call list** (top 100 non-dunning accounts each week): 21.5 actual vs 18.4 expected churners per week (actual/expected 1.17; mean weekly error 3.5). Decile tables hide the tail, so the bands below resolve the top 10% of scores:

| score percentile   |      n |   actual churn |   predicted |
|:-------------------|-------:|---------------:|------------:|
| 0-50%              | 284194 |          0.005 |       0.005 |
| 50-80%             | 170516 |          0.018 |       0.017 |
| 80-90%             |  56839 |          0.035 |       0.030 |
| 90-95%             |  28419 |          0.054 |       0.047 |
| 95-98%             |  17052 |          0.086 |       0.074 |
| 98-99%             |   5684 |          0.133 |       0.111 |
| 99-99.5%           |   2842 |          0.178 |       0.152 |
| 99.5-99.9%         |   2273 |          0.317 |       0.250 |
| 99.9-100%          |    569 |          0.489 |       0.462 |

Selection (two-fold time split inside the test weeks; isotonic ties accounts and would reorder the evaluated list, so it is not eligible):

| method      | rank_preserving   |   log_loss |   tail_abs_error |   topk_weekly_abs_error |   topk_actual_over_expected |
|:------------|:------------------|-----------:|-----------------:|------------------------:|----------------------------:|
| identity    | True              |     0.0871 |           0.0030 |                  5.0255 |                      0.8024 |
| platt_prob  | True              |     0.0929 |           0.0106 |                  3.8593 |                      0.9148 |
| platt_logit | True              |     0.0871 |           0.0030 |                  2.8103 |                      0.9537 |
| beta        | True              |     0.0871 |           0.0031 |                  2.4876 |                      0.9648 |
| isotonic    | False             |     0.0872 |           0.0029 |                  2.7814 |                      0.9412 |

Residual level shift: actual/expected 1.17 on the call list. The calibrator was fitted on summer test weeks and the experiment ran through winter; `churnlab monitor` tracks this ratio weekly and flags recalibration when its 4-week value leaves 0.8-1.25.

**Near the 10% enrollment threshold** (callable, non-dunning accounts), where the eligibility decision is made, and in the enrolled cohorts (control arm: the outcomes a real experiment would observe untouched):

| group                                                 |   account_weeks |   predicted |   actual |   actual / predicted |
|:------------------------------------------------------|----------------:|------------:|---------:|---------------------:|
| score 5.0-7.5%                                        |           18529 |       0.060 |    0.068 |                1.134 |
| score 7.5-10.0%                                       |            7632 |       0.086 |    0.100 |                1.167 |
| score 10.0-12.5%                                      |            3678 |       0.111 |    0.127 |                1.145 |
| score 12.5-15.0%                                      |            1709 |       0.136 |    0.166 |                1.219 |
| enrolled, control arm (observed y)                    |            1777 |       0.144 |    0.167 |                1.154 |
| enrolled, both arms (no-outreach y0, simulation only) |            3564 |       0.142 |    0.167 |                1.170 |

![calibration](figures/calibration_experiment_weeks.png)

Cross-check: `R/experiment_crosscheck.R` reproduces the ITT estimate, interval and sample size in R from `reports/experiment/experiment_outcomes.csv`.