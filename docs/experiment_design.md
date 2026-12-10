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
baseline **13.6%**, expected ~93 treated per week.

## Arms
* **Control:** usual service and communications. No proactive contact; support tickets are answered as usual.
* **Treatment:** usual service plus one proactive outreach offering help with setup or product adoption.

## Outcomes
* **Primary:** churn within 30 days of assignment (`end_date` in [assignment Monday, +30 days)).
* **Secondary:** login days in the following 30 days; support tickets opened.
* **Guardrails:** assignment reconciliation (see Analysis plan, step 1); complaint rate in treatment.
  **The complaint rate was not measured in the simulated run**: the synthetic world has no complaint
  outcome. A real launch must log complaints per arm before the readout, or drop the guardrail from the
  pre-registration openly.

## Effect size, power, duration
* Cost **$15 per assigned account**: one outreach attempt (about 20 minutes of specialist time, spent
  whether or not the account answers). Because it is charged to every treated account, it pairs with the
  intent-to-treat effect. Value of a prevented cancellation **$600** (12-month gross margin)
  -> **break-even reduction 2.5 pp per assigned account**.
* **Minimum worthwhile effect: 3 pp** (13.6% -> 10.6%): above break-even with margin for program overhead.
* alpha 0.05 two-sided, power 80% (Cohen's h, `statsmodels` `NormalIndPower`) -> **1,856 accounts per arm**
  -> ~20 weeks of enrollment at ~93/week. **Planned: 30 weeks**, single readout once the last cohort's
  outcome window has closed.
* If the 3 pp were the effect per *reached* account (65% reach), the ITT effect would be ~2 pp and
  ~4,600 per arm would be needed. The design table in the report shows 2-5 pp, 80/90% power, 1:1 and 2:1.
* **Correction (added after review): that sample size powers the wrong test.** 1,856 per arm (1,883 in the
  earlier reference run) gives 80% power to show a 3 pp effect is different from **zero**. The decision rule below needs the lower bound to
  clear **2.5 pp**. At a true 3 pp and that sample size the rule says SCALE only about **7%** of the time
  (normal approximation and 20,000 simulated trials agree). 80% P(SCALE) at a true 3 pp would need about
  67,000 per arm; at 5 pp about 2,500; at 6 pp about 1,200. With ~100 contacts a week, the experiment can
  confirm profit only for large effects, or STOP a program that does nothing. The report now simulates
  P(scale / iterate / stop) across true effects at the achieved sample size and observed enrollment rate
  (`experiment.design.decision_power_table`). A future pre-registration should size the test for the
  rule, or state up front that a 3 pp effect will most likely read out as ITERATE.

## Analysis plan
1. **Assignment check that matches the mechanism.** Treated counts are fixed by design each week
   (min(100, ceil(cohort / 2)); odd cohorts round towards treatment), so a pooled 50:50 sample-ratio
   test says little. Instead: per-week expected vs observed counts must match exactly; every account has
   exactly one assignment and one analysed outcome; analysed outcomes per arm equal assignments per arm.
   A within-week permutation test (arms reshuffled inside each weekly cohort) checks covariate balance
   and gives a randomization p-value for the ITT difference.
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
* Equivalently, SCALE needs the lower 95% bound of the ITT reduction above the 2.5 pp break-even.

## Next experiments (designed, not run)

### Which targeting policy earns more: model list vs rule at equal capacity
The ranking backtest shows the model list holds more future churners; it does not show that calling them
earns more. Outreach may help the rule's accounts (usage drops, often fixable) more than the model's.
* **Randomize accounts, not lists.** Before scoring, split all accounts by a second salted hash into
  policy arms A and B. Each Monday, arm A's 50 calls go to the top of the model ranking *within arm A*;
  arm B's 50 calls go to the top of the rule ranking *within arm B*. Equal capacity, and an account that
  would be on both lists can only receive its own arm's policy, so overlap cannot contaminate the
  comparison.
* **Primary outcome:** 30-day churn over the **whole arm** (everyone, called or not), so the estimate is
  the value of the policy, not of the call. Secondary: churn among listed accounts, and among accounts
  that would be on both lists (a within-overlap check that should show no difference).
* **Power:** the whole-arm effect is tiny (50 calls among ~9,500 active accounts per arm each week), so the test is also run on the
  **pre-specified union of both lists** each week (accounts either policy would call), which carries
  almost all the signal. Sized with the same decision-rule simulation as above.
* **Holdout:** a small no-outreach arm keeps the training labels clean and measures each policy's lift
  over doing nothing.

### Uplift targeting, evaluated on fresh randomized cohorts
High risk is not the same as responsive (Ascarza 2018). An uplift model (T-learner or causal forest) can
be trained on this experiment's randomized accounts, but it must be judged on **later randomized cohorts it
never saw**, by the Qini curve and by policy value at 100 calls, against the risk ranking. Its features are
the production features only: the simulator's hidden churn driver (`true_churn_driver`) and every other
`true_*` column are excluded, because no real team would see them.

## What we will not do
* No early stopping on weekly peeks. In simulation, testing at every weekly look under a true null declares
  a "win" ~22% of the time; the single planned readout stays near the nominal 5% (5.2% over 1,000 null
  runs, simulation error ±1.4 pp). A sequential design with alpha spending would be pre-registered
  separately.
* No dropping treated accounts that were not reached.
* No proactive contact of control accounts during the experiment.

## Status and lessons from the simulated run
**Simulated.** No real outreach data exists in this project. `src/churnlab/experiment/simulate.py` draws
outcomes with a known true effect that varies by the (hidden) churn driver, to demonstrate the analysis; it
cannot show that outreach works.

The simulated readout (ITT 3.6 pp, CI 1.2 to 5.9, p = 0.003; net value per assigned account +$6.38, CI
−$7.64 to +$20.40) was clearly better than zero but did not clear break-even, so the rule says **iterate**.
The true simulated effect was 3.0 pp, only 0.5 pp above break-even: redrawing the trial 300 times, the
rule said SCALE 6% of the time. That is the power problem above, not bad luck. Realized enrollment (1,787
treated) also fell short of the plan's 2,781 and of the 1,856 required, because the never-re-enrolled pool
thinned over winter while the dry run had replayed summer weeks. Next time the dry run should cover a full
year, and the sample size should be computed for the decision rule.
