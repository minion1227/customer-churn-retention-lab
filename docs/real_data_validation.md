# Real-data validation: KKBox subset benchmark (protocol and result)

**Status: run on 2026-12-10.** Result: [`reports/kkbox/benchmark_report.md`](../reports/kkbox/benchmark_report.md).
On 8 test Mondays the XGBoost list held 96.8 future churners per 100 slots against 57.5 for the tuned
rule (`auto_renew_off`), base rate 3.4%. Free trials fill 55% of that list; on paying subscribers alone it is
85.6 per 100 against 25.3 for a rule re-tuned on them (a post-hoc check). The amendments below record every
change made to the protocol and adapter, and when: items 1-9 before any model result, item 10 after the
first one, items 11-12 after the first published result (which had no auto-renew or cancellation flags:
XGBoost 89.2 against 22.2 for the `soonest_renewal` rule, base rate 3.8%).

This page was written before the data was opened, so the result could not be tuned to look good; the
original protocol text is kept below unchanged.

KKBox (WSDM Cup 2018) is a consumer music-streaming service, not B2B software. The point of the
benchmark is to check that the pipeline holds up on real dated records, not to predict the synthetic
world's numbers. The retention experiment stays simulated: KKBox has no outreach data.

## 1. Cohort and dates (from `configs/kkbox.yaml`)

| Block | Mondays | Used for |
|---|---|---|
| train | 2015-03-02 to 2016-05-30 | fit models |
| validation | 8 Mondays after a gap longer than the label lag | tune hyperparameters, choose the rule variant and the model family |
| test | next 8 Mondays after a second gap | ranking backtest, reported once |
| data end | 2017-03-31 | last day of the logs; no Monday is scored whose label is not final by then |

Gaps between blocks must exceed the label lag (30-day horizon + 30-day grace = 60 days). The calendar
code derives the exact Mondays and `leakage.split_gap_check` must pass before training.

**Subset.** To run on a laptop, use a fixed, hashed sample of members (for example 10% by
SHA-256 of `msno` with a salt recorded here), drawn before any label is looked at. The sample fraction and
salt are fixed in the config and reported with the results.

## 2. Eligibility and label

* **Eligible on Monday t:** member with an active paid subscription at t, no cancellation already
  recorded before t (a known cancellation is not worth a model, as in the synthetic world).
* **Label:** KKBox's definition: the subscription expires in (t, t + 30 days] and is **not renewed
  within 30 days of expiry**. Labels are final at t + 60 days.
* **Voluntary vs involuntary:** KKBox does not record why a member left (the adapter writes
  `churn_type = 'unknown'`) and has no failed-charge records. The operational label therefore falls back
  to any churn (`models.train.operational`), and the benchmark says so: it is not comparable to the
  synthetic "voluntary churners per 100 call slots".

## 3. Feature availability

| Feature group | KKBox |
|---|---|
| Activity (sessions, minutes, change vs prior 30 days) | available from `user_logs` (raw or Spark pre-aggregation) |
| Subscription history (tenure, plan price, auto-renew, billing cycle, days to expiry) | available from `transactions` |
| Firmographics | replaced by member fields (city, registration channel, age where valid) |
| Support tickets, failed payments | **not available**: constant columns, dropped from the model |

The point-in-time recomputation (`leakage.point_in_time_check`) is run on three test Mondays, exactly as
in the synthetic run, and must match.

## 4. What gets reported

1. **Weekly prevalence:** eligible members and churners per Monday, per block.
2. **Baseline:** the best of the rule variants on validation (usage drop, days to expiry, auto-renew
   off), given the same tuning budget as the models.
3. **Top-k performance:** hits per 100 list slots per Monday for the rule, logistic regression and
   XGBoost (other families if time allows); paired weekly difference with the iid and
   contiguous-week block bootstrap intervals; weeks better / worse.
4. **Secondary:** PR-AUC against the base rate, calibration of the call list (actual vs expected per week).
5. **Failure analysis:** misses by tenure, plan price and auto-renew status; the top false positives and
   the furthest-ranked missed churners, with SHAP reasons.
6. **Comparison with the synthetic world:** which conclusions survived and which did not.

A result that is worse than the synthetic one is still reported. If the model does not beat the
tuned rule on KKBox, that is the headline.

## Amendments before any model result (2026-12-10)

Items 1-6 were written before any KKBox label was looked at. Items 7-8 were found when a run stopped
or disagreed with the previous one; by then the rule's validation score had been printed, but no model
had been scored. Item 9 is the fixed baseline and model set:

1. **Grace-window leak (fixed).** Under the shared population rule, a member whose paid period ended
   before the Monday is kept only if they later renew (a churner's end date is already in the past). So
   lapsed members would all be future renewers. `scoring.exclude_lapsed: true` scores only members paid
   through the Monday, which is the eligibility in section 2. The snapshot stage records how many rows this
   drops and their churn rate.
2. **Billing cycle from future transactions (fixed).** It was the longest plan a member *ever* bought; it is
   now the first paid plan's.
3. **Duplicate transactions (safeguard).** `transactions_v2.csv` could repeat rows of `transactions.csv`, so
   rows are de-duplicated (the two files turned out to share none). A registration date after the first payment is set to the first payment.
4. **Auto-renew and cancellation transactions are not mapped (gap).** The shared schema has no column for
   them, so section 3's "auto-renew" feature, section 2's "no cancellation already recorded" filter and the
   "auto-renew off" rule variant are not run. Every list is weaker for it; the comparison stays like for like.
   (Closed after the published result by item 11.)
5. **Censored expiries (checked, no change needed).** `transactions.csv` omits every purchase whose
   membership runs past 2017-03-31: year-long plans fall from ~9,800 bought in January 2016 to ~100 a month
   from April 2016. Used alone, it would turn members who renewed onto a long plan into churners.
   `transactions_v2.csv` contains those purchases; with both files (as the adapter reads them), monthly
   purchases of 90-200-day and year-long plans are smooth through March 2017 (6,600-10,500 year-long plans
   a month). The benchmark therefore needs both files.
6. **Corrupt listening seconds (fixed).** Some `total_secs` values are negative or exceed a day (the March
   2017 file alone has 4,200 rows above 86,400 seconds, up to 9.2 million). Each row is clamped to 0-86,400
   seconds before daily minutes are summed.
7. **Zero-length plans (fixed after the first run stopped, before any model result).** About 0.9M
   transactions record plan length 0 and list price 0 although the member paid (~158 on average) for a
   ~31-day period. The price per 30 days was undefined for them and logistic regression refused the missing
   values. It now uses the amount paid and the period the transaction set; the plan label stays `0d`.
8. **Same-day transactions (fixed after the second run, before any model result).** About 10,000
   member-days have several purchases with different expiry dates, so the as-of joins picked one at
   random and two runs gave slightly different populations (test block 667,971 vs 667,919 member-weeks).
   There is now one paid period per member and start date (paid through the latest expiry), the plan
   comes from the purchase that set it, and every ordering is fixed. Converting twice gives identical
   tables.
9. **Baseline and families.** The rule variants are the four usage variants plus `soonest_renewal` (the
   "days to expiry" variant). Families: rule, logistic regression and XGBoost (12 sampled configurations).

### Amendment after the first result (2026-12-10): a coverage leak

This one was found **after** the first complete run, so it is reported as such, with both results.
That run put 85-91 future churners in every weekly list of 100 (base rate 3.9%), high enough to
investigate before reporting. The top of the list was dominated by members with no listening at all, and
535 of the 800 test-week slots went to members missing from `members_v3.csv`. Removing the leak below
barely changed the headline; the post-hoc checks in the report explain it (free trials fill much of the
list, and inactive members about to expire rarely renew).

10. **Members file and listening logs cover the same, survivor-leaning members (fixed).** A member
    absent from `members_v3.csv` has no listening rows at all (0.0-0.5% have any, against 96-99% of members
    in the file). Presence in the file depends on the future: 43-55% of members whose last expiry fell in
    late 2015 / early 2016 are in it, against 88-92% of those still paying in 2017. So "no listening data"
    partly meant "left early", and the model learned it (training weeks: churn 19.6% without a members
    record vs 5.9% with one). The cohort is now members with a members-file record (`kkbox.require_member_record`).
    That cohort itself leans toward later survivors in 2015-16 (it under-represents early leavers), which
    lowers training prevalence but gives no feature away; in the test weeks coverage is ~87-88% for every
    group. The first run's aggregate numbers are kept in `reports/kkbox/metrics/leaky_first_run.json` and
    shown in the report.

### Extensions after the published result (2026-12-10)

Both were added after the result above had been published (commit 3f61d76), so they are reported as
extensions, next to the run without them, not as part of the original protocol.

11. **Auto-renew and cancellation flags mapped (closes the gap in item 4).** The adapter writes a
    KKBox-only table `member_events` (one row per member and transaction day: cancelled, paid, auto-renew
    flag of the payment), read by `sql/kkbox/05_member_flags.sql` only when a config lists it
    (`scoring.extra_tables`, `scoring.extra_sql`), so the shared schema and every synthetic result are
    unchanged (snapshots verified identical). As section 2-3 intended: `auto_renew_on` (flag on the latest
    payment before the Monday) is a feature for every model (`models.extra_numeric`); a member whose latest
    transaction day before the Monday was a cancellation with no new payment is excluded
    (`scoring.exclude_pending_cancel`), because a cancellation already on file is a save-desk case, not a
    prediction; and the `auto_renew_off` rule variant (auto-renew off first, then the soonest expiry) joins
    the rule's tuning set. Same-day cancel-and-buy (a plan switch) is not a pending cancellation. Both
    flags use transactions strictly before the Monday and are covered by the point-in-time check. The
    run without them is kept in `reports/kkbox/metrics/no_flags_run.json` and compared in the report.
12. **Rule re-tuned on paying subscribers (post-hoc check).** The rule chosen on all members is tuned
    with free trials included, so it is a weak bar on regular (30-day-plus) subscribers. The report's
    post-hoc section now also re-tunes the rule on the validation weeks' regular subscribers (same
    variants) and compares the frozen models against that rule. Models are not re-tuned.

The sample is 10% of members: a member is kept when the first four hex digits of
`md5("kkbox-benchmark-2026-12:" || msno)` are below `199a`. The report is `churnlab benchmark`
(`src/churnlab/evaluation/real_benchmark.py`), written to `reports/kkbox/benchmark_report.md`.

## 5. How to run

```bash
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox   # accept the rules first
uv run python -m churnlab.data.kkbox --kk-dir data/raw/kkbox
CHURNLAB_CONFIG=configs/kkbox.yaml uv run churnlab snapshots
CHURNLAB_CONFIG=configs/kkbox.yaml uv run churnlab train --families logistic_regression,xgboost
CHURNLAB_CONFIG=configs/kkbox.yaml uv run churnlab benchmark     # writes reports/kkbox/
```

**Data use.** The competition rules (section 7) allow the data to be used for the competition, academic
research and education, and forbid publishing or redistributing it. This is an educational, non-commercial
project. Raw files, converted tables, snapshots and trained models are never committed (they live in
git-ignored folders). The published report holds aggregates only (weekly averages, intervals, segment
totals, feature importance); member-level case files are written to `artifacts/kkbox/` and stay local.
