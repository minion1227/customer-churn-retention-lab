# Experiment report: does proactive outreach prevent enough cancellations to pay for itself?

> **SIMULATION NOTICE.** No real customers were contacted. Outcomes come from a labeled simulation on the synthetic world, with a known true effect, to show how the experiment would be analysed and decided. It cannot establish that outreach works for real customers.

## Pre-registered design

* **Unit:** account. **Eligibility:** each Monday, accounts that have never been assigned, are not in dunning, and whose calibrated 30-day churn probability is at least **10%** (the risk threshold). **Cohort:** the 200 highest-risk eligible accounts (fewer if fewer qualify). **Assignment:** salted SHA-256 hash rank -> 1:1, at most 100 treated (capacity). Assignment is stored and sticky: an account that reappears keeps its arm and is analysed once, at its first eligible week.
* **Treatment:** one proactive support outreach offering help with setup or product adoption. **Control:** usual service and communications.
* **Primary outcome:** churn within 30 days of assignment (paid subscription ends). **Analysis:** intent-to-treat (by assigned arm, including accounts that ignored the outreach), difference in churn rates with a Newcombe 95% CI. **Single readout** after the last cohort's outcome window closes.
* **Economics:** cost per contact $15; value of a prevented cancellation $600 (12-month gross margin). **Break-even reduction = 2.5 pp.**
* **Minimum worthwhile effect:** 3 pp (from 14% to 11%): above break-even with margin for program overhead.
* **Sample size** (alpha 0.05, power 80%, two-sided, Cohen's h 0.091): **1,883 per arm** -> 19.0 weeks of enrollment at ~99 treated/week, readout after ~23 weeks. Planned: 30 weeks = 2,970 per arm.
* If the 3 pp were the effect per *reached* account (reach 65%), the ITT effect would be smaller and ~4,628 per arm would be needed.
* **Decision rule (net value per contact = reduction x value - cost):** SCALE if the lower 95% bound > 0; STOP if the upper bound < 0; otherwise ITERATE.
* **Guardrails:** sample-ratio-mismatch check (stop if p < 0.001); no early stopping on weekly peeks.

### Pre-launch dry run: choosing the risk threshold

The sticky enrollment rule was replayed on the 13 most recent closed weeks (the model's test weeks, before launch). A fresh top-N list every week stays risky, but a never-re-enrolled pool does not: after the first week's backlog only *newly* at-risk accounts qualify. The threshold is the highest one whose weekly flow of new accounts fills ~90% of the cohort; its observed churn is the planning baseline.

|   threshold |   first_week_cohort |   new_per_week |   min_per_week |   control_churn |
|------------:|--------------------:|---------------:|---------------:|----------------:|
|       0.030 |             200.000 |        200.000 |        200.000 |           0.139 |
|       0.040 |             200.000 |        200.000 |        200.000 |           0.139 |
|       0.050 |             200.000 |        200.000 |        200.000 |           0.139 |
|       0.060 |             200.000 |        200.000 |        200.000 |           0.139 |
|       0.080 |             200.000 |        200.000 |        200.000 |           0.139 |
|       0.100 |             200.000 |        198.000 |        182.000 |           0.139 |
|       0.120 |             157.000 |        144.500 |        119.000 |           0.158 |
|       0.150 |              60.000 |         68.583 |         50.000 |           0.190 |
|       0.200 |              20.000 |         21.000 |         12.000 |           0.239 |

Chosen threshold: **10%** -> planning baseline **13.9%** control churn, ~99 treated per week.

### Sample size by effect size, power and allocation

|   reduction_pp |   power |   control_to_treat |   n_treatment |   n_control |   enrollment_weeks |   weeks_to_readout |
|---------------:|--------:|-------------------:|--------------:|------------:|-------------------:|-------------------:|
|            2.0 |     0.8 |                1.0 |        4392.0 |      4392.0 |               44.4 |               48.6 |
|            2.0 |     0.8 |                2.0 |        3294.0 |      6587.0 |               33.3 |               37.6 |
|            2.0 |     0.9 |                1.0 |        5879.0 |      5879.0 |               59.4 |               63.7 |
|            2.0 |     0.9 |                2.0 |        4410.0 |      8819.0 |               44.5 |               48.8 |
|            3.0 |     0.8 |                1.0 |        1883.0 |      1883.0 |               19.0 |               23.3 |
|            3.0 |     0.8 |                2.0 |        1413.0 |      2825.0 |               14.3 |               18.6 |
|            3.0 |     0.9 |                1.0 |        2521.0 |      2521.0 |               25.5 |               29.8 |
|            3.0 |     0.9 |                2.0 |        1891.0 |      3781.0 |               19.1 |               23.4 |
|            4.0 |     0.8 |                1.0 |        1019.0 |      1019.0 |               10.3 |               14.6 |
|            4.0 |     0.8 |                2.0 |         765.0 |      1529.0 |                7.7 |               12.0 |
|            4.0 |     0.9 |                1.0 |        1364.0 |      1364.0 |               13.8 |               18.1 |
|            4.0 |     0.9 |                2.0 |        1023.0 |      2046.0 |               10.3 |               14.6 |
|            5.0 |     0.8 |                1.0 |         625.0 |       625.0 |                6.3 |               10.6 |
|            5.0 |     0.8 |                2.0 |         469.0 |       938.0 |                4.7 |                9.0 |
|            5.0 |     0.9 |                1.0 |         837.0 |       837.0 |                8.5 |               12.7 |
|            5.0 |     0.9 |                2.0 |         628.0 |      1256.0 |                6.3 |               10.6 |

### Smallest detectable effect as enrollment grows (80% power, 1:1)

|   weeks |   n_treatment |   mde_pp |
|--------:|--------------:|---------:|
|    4.00 |        396.00 |     6.12 |
|    8.00 |        792.00 |     4.49 |
|   12.00 |       1188.00 |     3.72 |
|   16.00 |       1584.00 |     3.25 |
|   20.00 |       1980.00 |     2.93 |
|   24.00 |       2376.00 |     2.69 |
|   28.00 |       2772.00 |     2.50 |
|   32.00 |       3168.00 |     2.34 |
|   36.00 |       3564.00 |     2.21 |
|   40.00 |       3960.00 |     2.10 |
|   44.00 |       4356.00 |     2.01 |
|   48.00 |       4752.00 |     1.93 |
|   52.00 |       5148.00 |     1.85 |

## Results (simulated)

* **Enrollment vs plan:** 2,094 treated over 30 weeks (~70/week: 93/week in the first 4 weeks, 56/week in the last 8) against the ~99/week the dry run predicted and the 2,970 planned. The never-re-enrolled pool thins once the launch backlog is used up, and the dry run replayed summer weeks while enrollment ran through winter. Achieved n is still above the 1,883 required for 80% power at the minimum worthwhile effect, so the single readout went ahead as planned. Next time: replay the dry run over a full year and plan on the late-period flow.
* **Sample-ratio check:** 2,094 treatment vs 2,080 control, p = 0.828 -> no mismatch.
* **Churn:** control 14.7% vs treatment 13.1%.
* **ITT reduction: 1.63 pp** (95% CI -0.47 to 3.73; p = 0.1288) = about **1.6 fewer cancellations per 100 accounts assigned to outreach**.
* Covariate-adjusted (Lin 2013, HC2): 1.45 pp (95% CI -0.61 to 3.52); variance reduction 3.4%.
* Reached 66% of treated accounts; effect among those who engaged (CACE): 2.48 pp.
* **Cost per cancellation prevented: $922** (bootstrap 95% CI $402 to unbounded).
* **Net value per contact: $-5.24** (95% CI $-17.84 to $7.37) -> $-524 per 100 contacts.
* Bayesian check (flat priors): P(reduction > 0) = 0.936; P(reduction > break-even) = 0.208.

**Decision: ITERATE / PAUSE: point estimate is not profitable; redesign the intervention.**

![effect](figures/experiment_effect.png)

The simulator's true ITT effect was **2.75 pp**; the estimate recovered it within its interval.

## Heterogeneity (exploratory, pre-treatment segments)

Segment results are hypotheses for the next experiment, not conclusions: with several segments, one 'significant' difference is expected by chance.

**By risk tier**

| risk_tier          |    n |   churn_control |   churn_treatment |   reduction |   ci_low |   ci_high |
|:-------------------|-----:|----------------:|------------------:|------------:|---------:|----------:|
| lower risk third   | 1392 |           0.095 |             0.093 |       0.002 |   -0.029 |     0.033 |
| middle third       | 1391 |           0.132 |             0.120 |       0.012 |   -0.023 |     0.047 |
| highest risk third | 1391 |           0.214 |             0.180 |       0.034 |   -0.008 |     0.075 |

**By plan**

| plan     |    n |   churn_control |   churn_treatment |   reduction |   ci_low |   ci_high |
|:---------|-----:|----------------:|------------------:|------------:|---------:|----------:|
| basic    | 2660 |           0.144 |             0.117 |       0.027 |    0.001 |     0.052 |
| business |  333 |           0.165 |             0.143 |       0.022 |   -0.056 |     0.101 |
| pro      | 1181 |           0.150 |             0.159 |      -0.009 |   -0.050 |     0.032 |

**By has open ticket**

| has_open_ticket   |    n |   churn_control |   churn_treatment |   reduction |   ci_low |   ci_high |
|:------------------|-----:|----------------:|------------------:|------------:|---------:|----------:|
| no open ticket    | 3912 |           0.147 |             0.131 |       0.016 |   -0.006 |     0.038 |
| open ticket       |  262 |           0.155 |             0.133 |       0.022 |   -0.067 |     0.106 |

**By payment issue**

| payment_issue          |    n |   churn_control |   churn_treatment |   reduction |   ci_low |   ci_high |
|:-----------------------|-----:|----------------:|------------------:|------------:|---------:|----------:|
| no payment failure     | 4029 |           0.145 |             0.129 |       0.015 |   -0.006 |     0.037 |
| recent payment failure |  145 |           0.208 |             0.176 |       0.031 |   -0.100 |     0.158 |

Ground truth the analyst would *not* see (simulator only): outreach saves onboarding and low-engagement churners much more often than budget or failed-payment churners:

| true_churn_driver   |   accounts |   would_churn |   true_save_prob |
|:--------------------|-----------:|--------------:|-----------------:|
| budget              |         31 |            11 |            0.020 |
| involuntary         |         24 |             1 |            0.030 |
| low_engagement      |        642 |           280 |            0.300 |
| onboarding          |         50 |            38 |            0.400 |
| support_friction    |          3 |             0 |            0.200 |
| (would not churn)   |       1344 |             0 |          nan     |

This is the case for **uplift targeting**: the highest-risk accounts include many failed-payment and budget churners that outreach cannot save (Ascarza 2018, *Retention Futility*). The randomized data from this experiment is exactly what an uplift model (T-learner / causal forest) would be trained on.

## Is the analysis plan trustworthy? (Monte Carlo, simulated outcomes redrawn)

| estimator          |    bias |   rmse |    mae |   ci_coverage |   power |
|:-------------------|--------:|-------:|-------:|--------------:|--------:|
| Unadjusted ITT     | -0.0007 | 0.0115 | 0.0093 |        0.9433 |  0.6700 |
| Covariate-adjusted | -0.0009 | 0.0111 | 0.0088 |        0.9367 |  0.7000 |

Mean true effect across draws 2.75 pp. Bias near zero and ~95% coverage mean the estimator and its interval behave as advertised; RMSE/MAE are in probability units.

**Peeking:** under a true null effect, testing at each of 27 weekly looks and stopping at the first p < 0.05 declared a 'win' 23.2% of the time, versus 6.9% for the single planned readout (nominal 5%; Monte Carlo SE 0.7 pp over 1000 null runs).

![peeking](figures/experiment_peeking.png)

## Model calibration on the experiment weeks

Calibration method: **beta**, fitted on the test weeks and chosen by a pre-specified rule (rank-preserving only; within 1% of best log loss; then smallest weekly error in expected churners on the call list (two-fold time split inside the calibration block)). Brier 0.0189, log loss 0.0843.

**On the call list** (top 100 non-dunning accounts each week): 21.7 actual vs 18.6 expected churners per week (actual/expected 1.17; mean weekly error 3.5). Decile tables hide the tail, so the bands below resolve the top 10% of scores:

| score percentile   |      n |   actual churn |   predicted |
|:-------------------|-------:|---------------:|------------:|
| 0-50%              | 284194 |          0.005 |       0.004 |
| 50-80%             | 170516 |          0.018 |       0.016 |
| 80-90%             |  56839 |          0.034 |       0.031 |
| 90-95%             |  28419 |          0.055 |       0.050 |
| 95-98%             |  17052 |          0.086 |       0.080 |
| 98-99%             |   5684 |          0.134 |       0.120 |
| 99-99.5%           |   2842 |          0.180 |       0.157 |
| 99.5-99.9%         |   2273 |          0.314 |       0.255 |
| 99.9-100%          |    569 |          0.506 |       0.391 |

Selection (two-fold time split inside the test weeks; isotonic ties accounts and would reorder the evaluated list, so it is not eligible):

| method      | rank_preserving   |   log_loss |   tail_abs_error |   topk_weekly_abs_error |   topk_actual_over_expected |
|:------------|:------------------|-----------:|-----------------:|------------------------:|----------------------------:|
| identity    | True              |     0.0870 |           0.0025 |                  3.9116 |                      0.8685 |
| platt_prob  | True              |     0.0931 |           0.0110 |                  3.3151 |                      0.9955 |
| platt_logit | True              |     0.0870 |           0.0028 |                  2.7850 |                      0.9686 |
| beta        | True              |     0.0870 |           0.0029 |                  2.4861 |                      0.9776 |
| isotonic    | False             |     0.0875 |           0.0029 |                  3.3341 |                      0.9459 |

Residual level shift: actual/expected 1.17 on the call list. The calibrator was fitted on summer test weeks and the experiment ran through winter; `churnlab monitor` tracks this ratio weekly and flags recalibration when its 4-week value leaves 0.8-1.25.

![calibration](figures/calibration_experiment_weeks.png)

Cross-check: `R/experiment_crosscheck.R` reproduces the ITT estimate, interval and sample size in R from `reports/experiment/experiment_outcomes.csv`.