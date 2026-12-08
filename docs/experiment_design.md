# Pre-registration: proactive support outreach for at-risk accounts

*Fixed before any outcome is examined. Parameters live in `configs/config.yaml` (`experiment:`); the
computed design and the simulated readout are in `reports/experiment_report.md`.*

## Question
Does one proactive support outreach (help with setup or product adoption) reduce 30-day churn among
high-risk accounts by enough to pay for the specialists' time?

## Population and unit
* **Unit of randomization and analysis:** account (all seats of a customer share one arm).
* **Eligible each Monday:** active, no pending cancellation, **not in dunning** (failing renewal charges go to
  the billing workflow, not to outreach), never assigned before, and calibrated 30-day churn probability
  at or above the **risk threshold**.
* **Cohort:** the 200 highest-risk eligible accounts (fewer if fewer qualify).
* **Assignment:** rank the cohort by SHA-256(salt + account_id); the first half (at most 100, the team's
  weekly capacity) -> treatment, the rest -> control. Capacity-exact, reproducible from the salt,
  independent of the risk score.
* **Sticky:** assignments go to an append-only table. An account that reappears in a later list keeps its
  arm and is not re-entered. Each account is analysed once, at its first eligible week.

## Choosing the threshold and the baseline before launch (dry run)
A never-re-enrolled pool behaves differently from a fresh weekly top-N list: after the first week's backlog,
only *newly* at-risk accounts qualify, so a strict threshold starves enrollment and a loose one dilutes
the baseline. Before launch, the enrollment rule is replayed on the most recent closed weeks:

* the threshold is the **highest** one whose weekly flow of new eligible accounts fills at least 90% of the
  cohort;
* the observed 30-day churn of the replayed cohorts at that threshold is the **planning baseline**.

Both are fixed in the report before outcomes are generated. In the reference run: threshold **10%**,
baseline **13.9%**, expected ~99 treated per week.

## Arms
* **Control:** usual service and communications. No proactive contact; support tickets are answered as usual.
* **Treatment:** usual service plus one proactive outreach offering help with setup or product adoption.

## Outcomes
* **Primary:** churn within 30 days of assignment (`end_date` in [assignment Monday, +30 days)).
* **Secondary:** login days in the following 30 days; support tickets opened.
* **Guardrails:** sample-ratio mismatch (chi-square; stop if p < 0.001); complaint rate in treatment.

## Effect size, power, duration
* Cost per contact **$15**; value of a prevented cancellation **$600** (12-month gross margin)
  -> **break-even reduction 2.5 pp**.
* **Minimum worthwhile effect: 3 pp** (14% -> 11%): above break-even with margin for program overhead.
* alpha 0.05 two-sided, power 80% (Cohen's h, `statsmodels` `NormalIndPower`) -> **1,883 accounts per arm**
  -> ~19 weeks of enrollment at ~99/week. **Planned: 30 weeks**, single readout once the last cohort's
  outcome window has closed.
* If the 3 pp were the effect per *reached* account (65% reach), the ITT effect would be ~2 pp and
  ~4,700 per arm would be needed. The design table in the report shows 2-5 pp, 80/90% power, 1:1 and 2:1.

## Analysis plan
1. SRM check.
2. **Intent-to-treat:** churn(control) - churn(treatment) by **assigned** arm, including treated accounts
   that were never reached. Newcombe 95% CI; two-proportion z-test.
3. **Covariate-adjusted ITT** (Lin 2013: treatment x centered pre-treatment covariates, HC2 SEs) with risk
   score, tenure and login days. Reported alongside (2), not instead of it.
4. **Complier effect** (reached accounts) = ITT / reach rate (Wald estimator), secondary.
5. **Economics:** saves per 100 contacts; cost per cancellation prevented = cost / reduction (bootstrap CI,
   unbounded when the reduction CI includes 0); **net value per contact = reduction x $600 - $15** with CI.
6. Heterogeneity by pre-treatment segments (risk tercile, plan, open ticket, recent payment failure) is
   **exploratory**: hypotheses for the next test, not conclusions.

## Decision rule
* **Scale** (raise capacity / keep permanently) if the lower 95% bound of net value per contact > 0.
* **Stop** if the upper bound < 0.
* **Iterate** otherwise: keep current capacity, improve targeting (uplift model on this experiment's data)
  or the intervention, and re-test.

## What we will not do
* No early stopping on weekly peeks. In simulation, testing at every weekly look under a true null declares
  a "win" ~23% of the time; the single planned readout stays near the nominal 5% (6.9% over 1,000 null
  runs, simulation error ±1.4 pp). A sequential design with alpha spending would be pre-registered
  separately.
* No dropping treated accounts that were not reached.
* No proactive contact of control accounts during the experiment.

## Status and lessons from the simulated run
**Simulated.** No real outreach data exists in this project. `src/churnlab/experiment/simulate.py` draws
outcomes with a known true effect that varies by the (hidden) churn driver, to demonstrate the analysis; it
cannot show that outreach works.

The simulated readout (ITT 1.6 pp, CI −0.5 to 3.7, p = 0.13; net value per contact −$5.24, CI −$17.84
to +$7.37) neither cleared nor ruled out break-even, so the rule says **iterate**. The true simulated effect
was 2.7 pp, just above break-even: at 80% power for a 3 pp effect, a real but smaller effect is missed
about a third of the time, which is what happened. Realized enrollment (2,094 treated) fell short of the plan's 2,970 because the
never-re-enrolled pool thinned over winter, while the dry run had replayed summer weeks. It still cleared the
1,883 required. Next time the dry run should cover a full year.
