# Model card: weekly 30-day churn-risk ranker

Structure follows Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019).
Metrics come from `reports/metrics/model_comparison.json`; `make all` regenerates them.

## Model details
* **Type:** XGBoost gradient-boosted trees (hyperparameters tuned on validation weeks by mean weekly
  precision@100), with a beta calibrator (Kull et al. 2017) fitted on the most recent closed weeks.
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
* **Primary:** precision@100 (hits per 100 calls), per scoring Monday, averaged over 13 test Mondays.
* **Secondary:** recall@100 (bounded by 100 / weekly churners), lift@100, PR-AUC, ROC-AUC, F1@100,
  Brier score and calibration error for the production model.
* **Uncertainty:** paired bootstrap over weeks for the difference against the usage-drop rule; sign test
  on weekly wins.

## Results (synthetic reference run, 13 test Mondays, 2025-06-02 to 2025-08-25)

| | hits per 100 calls | voluntary churners per 100 calls (dunning routed to billing) | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| Random list | 2.1 | | 0.021 | 0.50 |
| Usage-drop rule (best of 4 variants on validation) | 9.6 | 9.4 | 0.045 | 0.65 |
| Logistic regression | 21.5 | 11.0 | 0.084 | 0.75 |
| **XGBoost (production)** | **33.3** | **19.4** | **0.130** | **0.80** |

* XGBoost vs rule: +23.7 hits/week (paired bootstrap 95% CI +21.6 to +25.8), better in 13 of 13 weeks.
* Calibration on the later experiment weeks (out of time): Brier 0.019; mean absolute error across
  score-percentile bands that resolve the top 1% is 0.002 (0.011 with the earlier Platt-on-probability
  calibrator). On the call list: 21.7 actual vs 18.6 expected churners per week (actual/expected 1.17),
  a seasonal level shift that weekly monitoring tracks and flags when the 4-week ratio leaves 0.8–1.25.
* Calibration never changes the ranking: isotonic regression is excluded because its ties reorder the list.
* **Where it is weak:** voluntary churn without a behavioural signal (budget cuts) is mostly missed
  (recall on voluntary churners ~3% at 100 calls). Much of its raw precision comes from involuntary churn
  (failing cards), which is why the operational list excludes accounts in dunning.

## Evaluation data
Test Mondays held out in time, separated from training and validation by more than the 30-day label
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
