# Model card: weekly 30-day churn-risk ranker

Structure follows Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019).
Metrics come from `reports/metrics/model_comparison.json`; `make all` regenerates them.

## Model details
* **Type:** XGBoost gradient-boosted trees (hyperparameters tuned on validation weeks by mean weekly
  **voluntary churners in the callable top 100**: accounts in dunning excluded, the same eligibility and
  target for every candidate), with a beta calibrator (Kull et al. 2017) fitted on the most recent closed weeks.
  The calibrator is chosen by a rule fixed in advance: rank-preserving methods only, within 1% of the
  best log loss, then the smallest weekly error in expected churners on the 100-call list. Compared against a usage-drop
  rule, logistic regression, a depth-limited decision tree, a random forest and a PyTorch MLP.
* **Inputs:** 30 point-in-time features (activity, change in behaviour, subscription history,
  support friction, billing friction, firmographics). See `docs/data_dictionary.md`.
* **Output:** probability that the paid subscription ends within 30 days, plus 3 SHAP reason codes.
* **Version:** 0.1.0, trained on synthetic data.

## Intended use
* Rank active accounts every Monday so a retention team with capacity for **100 contacts per week**
  calls the accounts most likely to churn.
* Choose the eligible pool for the randomized outreach experiment.

## Out-of-scope uses
* Deciding prices, discounts, credit or account termination for individual customers.
* Estimating whether outreach will *save* a customer: high risk is not the same as being saveable
  (see the experiment report). Use an uplift model trained on experimental data for that.
* Any real customer data without re-validation: the published numbers come from a simulation.

## Factors
Performance is reported by tenure bucket, plan, industry, churn type (voluntary vs involuntary) and
behavioural cluster, because the retention team's actions differ across these groups.

## Metrics
* **Primary:** future voluntary churners per 100 call slots on the callable list (accounts in dunning go
  to billing), per scoring Monday, averaged over Mondays. This counts churners *on the list*; it is not
  customers reached or saved.
* **Secondary:** recall@100 (bounded by 100 / weekly churners), lift@100, PR-AUC, ROC-AUC, F1@100,
  Brier score and calibration error for the production model.
* **Uncertainty:** paired weekly difference against the usage-drop rule with an iid bootstrap and a
  circular block bootstrap over 2, 4 and 6 contiguous weeks (adjacent Mondays share accounts and
  overlapping outcome windows); the widest interval is reported. Sign test on weekly wins.

## Date blocks and what each is used for

| Block | Mondays | Used for |
|---|---|---|
| train | 2023-03-06 to 2024-12-30 (96) | fit model parameters |
| validation | 2025-02-03 to 2025-04-28 (13) | tune hyperparameters, choose the rule variant and the model family |
| test | 2025-06-02 to 2025-08-25 (13) | **ranking backtest**, reported once; *also* fits the calibrator and the experiment's dry run, so it is not out-of-sample for probabilities |
| experiment | 2025-09-29 to 2026-04-20 (30) | frozen-model forward check of ranking and calibration; simulated experiment |

## Results (synthetic ranking backtest; test = 13 Mondays 2025-06-02 to 2025-08-25, forward = 30 later Mondays)

Future voluntary churners per 100 call slots, callable list (dunning routed to billing):

| | validation (selection) | test | forward | raw hits per 100 (any churn, incl. dunning) | test PR-AUC (voluntary) |
|---|---:|---:|---:|---:|---:|
| Usage-drop rule (best of 4 variants on validation) | 9.1 | 9.4 | 9.1 | 9.6 | 0.04 |
| Logistic regression | 9.5 | 10.5 | 10.5 | 21.5 | 0.05 |
| Decision tree | 12.8 | 10.1 | 13.3 | 32.6 | 0.05 |
| MLP (PyTorch) | 17.9 | 17.9 | 19.8 | 31.0 | 0.08 |
| Random forest | 18.1 | 17.2 | 20.2 | 31.8 | 0.08 |
| **XGBoost (production)** | **20.5** | **19.5** | **21.4** | 33.4 | 0.09 |

* XGBoost vs rule: +10.1 voluntary churners per week on test (95% CI +8.1 to +12.0, widest of the iid and
  block bootstraps), better in 13 of 13 weeks; +12.3 (CI +10.6 to +14.2) on the forward weeks, 30 of 30.
  XGBoost vs the runner-up random forest over all 43 weeks: +1.5 (CI +0.6 to +2.4).
* These are churners on the list, not customers reached or saved.
* Calibration of the frozen model on the later experiment weeks (out of time): on the call list, 21.5
  actual vs 18.4 expected churners per week (actual/expected 1.17); near the 10% enrollment threshold the
  ratio is 1.13 to 1.22 across 2.5-point score bands. A consistent ~15% under-prediction in winter that
  weekly monitoring flags (recalibration from April 2026).
* Calibration never changes the ranking: isotonic regression is excluded because its ties reorder the list.
* **Where it is weak:** voluntary churn without a behavioural signal (budget cuts) is mostly missed. On the
  raw list, 297 of XGBoost's 434 test hits were involuntary (failing cards), which is why selection uses
  the callable list.

## Evaluation data
Ranking: test Mondays held out in time, plus the 30 later experiment-period Mondays scored by the frozen
models. Calibration: experiment-period Mondays only (the test block fitted the calibrator). Test Mondays are separated from training and validation by more than the 30-day label
window. Point-in-time correctness verified by recomputation with future events deleted.

## Training data
Weekly snapshots from the training Mondays (see `configs/config.yaml`), with labels whose windows closed
before validation began. No resampling: class imbalance is left as is so probabilities stay calibrated.

## Ethical considerations
* Outreach is helpful contact, not a penalty, so false positives cost specialist time rather than harm
  customers. Some customers may still churn *because* they were reminded of the subscription ("sleeping dogs").
* Segments with little history (new accounts) get less reliable scores; the list should not be the only
  route to help for new customers. Onboarding outreach exists separately.

## Caveats and recommendations
* Synthetic data: the absolute numbers show the method, not real-world performance.
* Retrain only after reviewing a new evaluation report; monitor PSI weekly and realized precision@100
  once labels close (`churnlab monitor`).
* Once outreach starts, the outcomes of contacted accounts are changed by the outreach. Keep a randomized
  holdout so future training labels are not contaminated.
