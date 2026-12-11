# Customer Churn & Retention Lab

**Who should a 100-call retention team phone each Monday, and does calling them pay for itself?**

An end-to-end churn program for a fictional B2B subscription-software company: point-in-time SQL
snapshots, a capacity-aware model comparison on the list the team would actually call, leakage audits, a
pre-registered randomized retention experiment judged on profit, and the serving and monitoring pieces
needed to run it weekly.

> **Live demo:** [minion1227.github.io/customer-churn-retention-lab](https://minion1227.github.io/customer-churn-retention-lab/),
> the dashboard below as a static site ([how it works](#hosted-demo-github-pages)).

> **Data notice.** All results come from a clearly labeled **synthetic** world
> ([`src/churnlab/data/synthetic.py`](src/churnlab/data/synthetic.py)): 52k accounts over 3.4 years,
> 19M rows, with seasonality, a price increase, failed-payment retries, annual renewals and hidden churn
> drivers. Experiment outcomes are **simulated** with a known true effect. The numbers demonstrate the
> method; they say nothing about real customers. The ranking pipeline has also been run on **real**
> dated records (KKBox, fact 3), reported as aggregates only.

## Three facts first

1. **In a synthetic ranking backtest, the model's call list holds 19.5 future voluntary churners per 100
   call slots, against 9.4 for the tuned rule the team uses today.** Accounts whose renewal charge is
   already failing go to billing for both lists. These are churners *on the list*, not customers reached
   or saved.
2. **The simulated outreach trial did not clear profitability.** Churn among accounts assigned to outreach fell
   3.6 pp, but net value per account is $6.38 with a 95% interval from −$7.64 to $20.40, so the pre-registered
   rule says **iterate**, not scale. At this capacity the trial could only have confirmed profit for an
   effect of about 5 pp or more.
3. **On real subscription data (KKBox music streaming, 197,913 members), the same pipeline's XGBoost list
   held 97 future churners per 100 slots against 58 for the tuned rule** ("auto-renew off, then soonest
   expiry"; 8 test weeks, base rate 3.4%; difference +39, 95% CI +12 to +63). That needs context, which the
   [benchmark report](reports/kkbox/benchmark_report.md) gives: free trials fill 55% of the list, and on
   paying subscribers alone it is 86 per 100 against 25 for the rule. Getting there meant fixing four data
   problems and one real leak, each recorded in the [protocol](docs/real_data_validation.md).

### Would I give the retention team this list next Monday?

**Yes, as a replacement for the rule, not as proof that calling works.** The list held about twice as many
future voluntary churners as the rule on average, and more in every one of 13 test weeks and all 30 later
weeks that no model was fitted on, so it is the better way to fill the calls the team already makes. **Before funding
more calls** I would want: (1) the same backtest on the company's own history (KKBox shows the
pipeline holds up on real dated records, not that these numbers transfer); (2) a randomized comparison of the model list against the rule at equal capacity, because a list
with more churners can still contain fewer people a call can help; and (3) an experiment sized for the
profit rule, or a better-targeted intervention (uplift), since an effect near the 2.5 pp break-even will
almost always read out as *iterate*. Designs for (2) and (3) are in
[`docs/experiment_design.md`](docs/experiment_design.md#next-experiments-designed-not-run).

---

## Results

### 1. Ranking backtest: the list the team would actually call

Every candidate is tuned, selected and compared under the same eligibility: each Monday the top 100 of
the accounts **not** in dunning, and a hit is a **voluntary** churner in the next 30 days. The family is
chosen on validation weeks; test weeks are scored once; the 30 experiment-period weeks are a forward check
by the frozen models.

| Future voluntary churners per 100 call slots | validation (selection) | test (13 summer Mondays) | forward (30 later Mondays) | raw list, any churn incl. dunning¹ |
|---|---:|---:|---:|---:|
| Usage-drop rule (best of 4 variants, tuned like the models) | 9.1 | 9.4 | 9.1 | 9.6 |
| Logistic regression | 9.5 | 10.5 | 10.5 | 21.5 |
| Decision tree (depth-limited) | 12.8 | 10.1 | 13.3 | 32.6 |
| MLP (PyTorch) | 17.9 | 17.9 | 19.8 | 31.0 |
| Random forest | 18.1 | 17.2 | 20.2 | 31.8 |
| **XGBoost (selected)** | **20.5** | **19.5** | **21.4** | 33.4 |

¹ *For reference only. 297 of XGBoost's 434 raw test hits were involuntary: failing renewal charges a
call cannot fix. The raw number made the decision tree look almost as good as XGBoost; on the callable list
it barely beats the rule.*

**XGBoost vs the rule: +10.1 voluntary churners per week** (95% CI +8.1 to +12.0), better in 13 of 13 test
weeks; **+12.3** (CI +10.6 to +14.2) in 30 of 30 forward weeks. Against the runner-up random forest:
+1.5 per week over all 43 weeks (CI +0.6 to +2.4). Intervals are the widest of an iid bootstrap and
circular block bootstraps over 2, 4 and 6 contiguous weeks, because adjacent Mondays share accounts and
overlapping outcome windows. → [`reports/evaluation_report.md`](reports/evaluation_report.md)

### 2. Leakage is checked, not assumed

Features rebuilt from a world with every post-Monday event deleted match production exactly on 3 of 3 test
Mondays. Blocks are separated by 35 days, more than the 30-day label window. A planted-leak demo shows what
leakage looks like: raw precision@100 jumps from 0.33 to **0.67** and ROC-AUC from 0.80 to **0.96**. The
single-feature AUC screen flagged **none** of the three leaks, which is why recomputation is the primary guard.

### 3. The retention experiment says *iterate*, and was never likely to say *scale*

A 30-week account-level randomized test with sticky hash assignment, capacity-exact at 100 contacts per week:

| | |
|---|---|
| Design | threshold 10% (pre-launch dry run), baseline 13.6%, minimum worthwhile effect 3 pp, **1,856 per arm** for 80% power *against zero* |
| Enrolled | 1,787 treatment / 1,777 control, **below the 1,856 required** (the pool thinned over winter). Per-week counts match the hash design in 30 of 30 weeks; one assignment and one outcome per account; within-week permutation test: largest standardized covariate difference 0.07 (risk score, p = 0.04, one of five checks), corrected by the Lin adjustment |
| ITT churn reduction | **3.6 pp** (Newcombe 95% CI 1.2 to 5.9, p = 0.003); Lin-adjusted 3.1 pp; per reached account 5.5 pp |
| Cost per cancellation prevented | **$421** (bootstrap CI $254 to $1,192) vs $600 value per save; $15 charged per assigned account (one outreach attempt) |
| Net value per assigned account | **$6.38** (CI −$7.64 to $20.40) → decision **ITERATE** |
| Guardrails | assignment reconciled; complaint rate **not measured** (the synthetic world has no complaint outcome) |

**Power for the decision, not just for significance.** The design's 80% power is for showing an effect
differs from zero. The rule needs the lower bound above the 2.5 pp break-even. Simulating 20,000 trials at
the achieved sample size: at a true 3 pp effect the rule says SCALE **7%** of the time; at 5 pp,
66%; at 6 pp, 93%. 80% P(scale) at 3 pp would need ~66,879 accounts per arm. The simulator's true effect
was 3.0 pp, and redrawing the trial 300 times gave SCALE 6% of the time: *iterate* was the expected
answer. → [`reports/experiment_report.md`](reports/experiment_report.md) ·
[pre-registration](docs/experiment_design.md)

![Decision-rule power](reports/figures/experiment_decision_power.png)

A peeking simulation over 1,000 null runs shows stopping at the first weekly p < 0.05 declares a false win
22% of the time, against 5.2% for the single readout. An R script cross-checks the ITT estimate,
interval and sample size.

### 4. What each date block is used for

| Block | Mondays | Used for |
|---|---|---|
| train | 2023-03-06 to 2024-12-30 (96) | fit models |
| validation | 2025-02-03 to 2025-04-28 (13) | tune hyperparameters, choose the rule variant and the model family |
| test | 2025-06-02 to 2025-08-25 (13) | **ranking backtest**, reported once. It *also* fits the calibrator and the experiment's dry run, so it is not out-of-sample for probabilities or the experiment plan |
| experiment | 2025-09-29 to 2026-04-20 (30) | frozen-model forward check of ranking and calibration; simulated experiment |

On the experiment weeks the calibrated model expected 18.4 churners per week on the call list and 21.5
occurred (ratio 1.17): a seasonal level shift. Near the 10% enrollment threshold, actual vs predicted
churn was 1.13, 1.17, 1.14, 1.22 across the four 2.5-point score bands from 5% to 15%. Ranking is unaffected; `churnlab monitor` flags recalibration when the 4-week ratio
leaves 0.8–1.25.

---

## The dashboard

**Try it live: [minion1227.github.io/customer-churn-retention-lab](https://minion1227.github.io/customer-churn-retention-lab/)**
(read-only, nothing to install). The screenshots below are from that site.

Locally, run `make api` (or `uv run uvicorn churnlab.api.app:app`) and open **http://127.0.0.1:8000**. The retention team's view
of the same artifacts: this Monday's call list with reason codes and closed-week outcomes, a per-account
risk history, the model comparison, the experiment readout and weekly monitoring. Light and dark themes,
keyboard-navigable charts, and a table view behind every chart. It is plain HTML/CSS/JS served by FastAPI, with no
build step and no CDN, so it works offline.

[![This week's call list](docs/images/dashboard_call_list.png)](https://minion1227.github.io/customer-churn-retention-lab/#/week)

| Account history (dark theme) | Monitoring |
|---|---|
| [![Account history](docs/images/dashboard_account_dark.png)](https://minion1227.github.io/customer-churn-retention-lab/#/account/18795) | [![Monitoring](docs/images/dashboard_monitoring.png)](https://minion1227.github.io/customer-churn-retention-lab/#/monitoring) |
| **Model performance** | **Experiment readout (dark theme)** |
| [![Model performance](docs/images/dashboard_models.png)](https://minion1227.github.io/customer-churn-retention-lab/#/models) | [![Experiment readout](docs/images/dashboard_experiment_dark.png)](https://minion1227.github.io/customer-churn-retention-lab/#/experiment) |

Each screenshot links to that page of the live demo.

## How it works

```mermaid
flowchart LR
    subgraph Sources["Warehouse tables (synthetic or KKBox)"]
        A[accounts · subscriptions · plan_history<br/>billing_periods · payments<br/>activity_daily · tickets]
    end
    A -->|DuckDB SQL<br/>ASOF joins, events < Monday 00:00| S[Weekly snapshots<br/>account x Monday<br/>3.2M rows · 30 features]
    S -->|pandera contracts| V{valid?}
    V --> T[Temporal blocks<br/>train · val · test · experiment<br/>35-day gaps]
    T --> M[Rule vs LR vs tree vs RF<br/>vs XGBoost vs PyTorch MLP<br/>tuned on val by voluntary<br/>hits in the callable top 100]
    M --> E[Evaluation report<br/>block bootstrap · segments<br/>SHAP case files · leakage audit]
    M --> P[Production model<br/>XGBoost + beta calibration]
    P --> L[Monday top-100 list<br/>+ SHAP reason codes<br/>dunning routed to billing]
    P --> X[Experiment<br/>dry run · hash assignment<br/>ITT · economics · decision]
    L --> API[FastAPI + Redis cache]
    L --> B[LLM call briefs<br/>+ playbook RAG Chroma]
    L --> D[Postgres · Tableau/Power BI extracts]
    P --> MON[Weekly PSI + realized precision@100]
```

### Key design decisions

| Decision | Why |
|---|---|
| **One row per (account, Monday)**, features from events strictly before Monday 00:00 | Matches how the list is used; `ASOF` joins make "as of" explicit in SQL ([`sql/04_features.sql`](sql/04_features.sql)) |
| **Label = paid subscription ends in [t, t+30)**, population = active and no pending cancel at t | The cancel click is not churn; a pending cancel is already known and not worth a model |
| **Temporal blocks with gaps > horizon**, test scored once | Random splits leak the future; adjacent blocks share open label windows |
| **Voluntary churners per 100 call slots, per week, averaged over weeks** | The team has 100 calls, not a threshold; a random list's PR-AUC is the base rate (2.1%), not 0.5 |
| **The rule gets a tuning budget too** | Beating a straw man proves nothing; 4 rule variants were tuned on validation |
| **Dunning accounts routed out *before* tuning and selection** | Failing renewal charges inflate raw precision but need a billing fix, not a call; selecting on the raw list would reward the wrong skill |
| **Block bootstrap over contiguous weeks** | Adjacent Mondays share accounts and overlapping 30-day windows, so weeks are not independent draws |
| **Experiment eligibility by threshold, chosen in a dry run** | A never-re-enrolled pool depletes; a top-N cut alone would starve enrollment and shift the baseline |
| **Decide on net value per assigned account, not p-value** | Break-even is 2.5 pp at $15 per outreach attempt and $600 per save: an effect can be significant (p = 0.003 here) and still not proven profitable. Power is simulated for that rule, not just against zero |
| **Calibrate for the top of the list** | Platt scaling on probabilities halved the 90th-99.5th percentile and overstated the top 0.1%; the calibrator is now chosen by a pre-set rule on call-list expected counts, and monitored weekly |

## Quickstart

```bash
uv sync --all-extras          # Python 3.12, pinned by uv.lock
make all                      # generate → snapshots → train → evaluate → score → experiment → monitor → dashboards → llm
make test                     # 63 tests
make notebooks                # execute the three notebooks
```

Without `make` (e.g. on Windows), run the CLI stages directly:

```bash
uv run churnlab generate && uv run churnlab snapshots && uv run churnlab train
uv run churnlab evaluate && uv run churnlab score && uv run churnlab experiment
uv run churnlab --help        # all commands
```

The full run took 36 minutes on a laptop. For a version that runs in a few minutes on 700 accounts, run
every command with `--config configs/sample.yaml`; that is the configuration CI uses.

**Services.** `make api` serves the dashboard at `/` and the REST API on :8000 (`/lists/latest`, `/accounts/{id}`, `POST /score`,
`/experiment/assignment/{id}`). `make compose-up` starts Postgres, Redis, MongoDB, the API and Airflow.
[`docs/deploy_aws.md`](docs/deploy_aws.md) maps the same containers onto ECR, EKS (the [`k8s/`](k8s/)
manifests), RDS, ElastiCache and S3.

**LLM features.** These run offline by default, using TF-IDF+SVD embeddings and template briefs. Set
`OPENAI_API_KEY` to switch to OpenAI chat and embeddings through LangChain.
`uv run churnlab ask "how do I handle a price objection?"` queries the playbook.

## Running it on real data (KKBox)

The KKBox WSDM Cup 2018 data has dated transactions, cancellations and daily listening logs. Kaggle's
rules forbid redistributing it, so it is never committed.

```bash
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox   # accept rules first
uv run python -m churnlab.data.kkbox --kk-dir data/raw/kkbox     # DuckDB scans the raw logs, or:
spark-submit spark/kkbox_daily_activity.py --logs data/raw/kkbox --out data/raw/kkbox_spark     --first-monday 2015-03-02 --last-monday 2017-01-30            # pre-aggregate 392M log rows with PySpark
uv run python -m churnlab.data.kkbox --kk-dir data/raw/kkbox --spark-dir data/raw/kkbox_spark
CHURNLAB_CONFIG=configs/kkbox.yaml uv run churnlab snapshots
CHURNLAB_CONFIG=configs/kkbox.yaml uv run churnlab train --families logistic_regression,xgboost
CHURNLAB_CONFIG=configs/kkbox.yaml uv run churnlab benchmark   # writes reports/kkbox/benchmark_report.md
```

The adapter maps KKBox's churn definition (no renewal within 30 days of expiry) onto the same schema, with
a 30-day grace period added to the label lag. KKBox has no support tickets or failed charges, so those
features are constant there, and KKBox does not record why a member left, so the operational label falls
back to any churn. The adapter is tested on hand-written records, for both the raw-log and the Spark path.

**Result** (10% fixed member sample, 8 test Mondays from 2016-11-21; full report in
[`reports/kkbox/benchmark_report.md`](reports/kkbox/benchmark_report.md)):

| Future churners per 100 list slots | All eligible members | Paying subscribers only (post hoc) |
|---|---|---|
| Rule, tuned on validation (`auto_renew_off`: auto-renew off first, then fewest days to expiry) | 57.5 | 25.3 |
| Logistic regression | 83.8 | 70.5 |
| XGBoost (selected on validation) | **96.8** | **85.6** |
| Base rate | 3.4% | 2.8% |

Members who had already cancelled before the Monday (60% of them churned) are left to a save desk and
not scored. The rule for paying subscribers was re-tuned on paying subscribers alone and picked the same
variant. The first published run had no auto-renew or cancellation flags: its rule (days to expiry) found
22 per 100 and XGBoost 89; the report compares the two runs.

What it took, all in [`docs/real_data_validation.md`](docs/real_data_validation.md):

* **Fixed before any result:** a grace-window selection leak (lapsed members were kept only if they later
  renewed), a billing cycle read from future purchases, duplicate and censored transaction files, corrupt
  listening times, zero-length plans, and same-day purchases that made two runs disagree. The adapter now
  gives identical tables on every run.
* **Found after the first result, and reported as such:** members missing from `members_v3.csv` have no
  listening logs at all, and that file leans toward members still present in 2017, so "no listening data"
  partly meant "left early". The cohort is now members with a record. Removing it barely moved the
  headline: the lists are strong because free trials that were never used, and paying members about to
  expire who stopped listening, rarely renew.
* **Added after the published result, and reported as such:** KKBox's auto-renew and cancellation
  flags, through an opt-in, KKBox-only table and SQL step, so the synthetic results are unchanged. They
  made the rule much stronger (22 to 58 per 100) and the models somewhat stronger, so the gap narrowed
  but held.
* **What it does not show:** that contacting anyone helps (KKBox has no outreach data), or that the levels
  transfer to B2B software. About a quarter of labelled churners keep listening after lapsing, a sign of
  label noise in KKBox's transaction-based label.
* **Data use:** the competition rules allow use for education and research and forbid redistributing
  the data. Raw files, snapshots and models stay in git-ignored folders; only aggregates are published.

## Monitoring

Each Monday, PSI is computed for the score and key inputs against training, and realized precision@100
once labels close. Across 43 post-training weeks, score PSI stayed below 0.04 and realized precision held
at 0.26–0.45. Six January–February weeks are flagged **watch** for a post-holiday `usage_change` shift.
Tenure drifts by construction as the base ages, so it is reported but not alerted on: an alert that fires
every week gets ignored.

## What the LLM layer adds, and what it doesn't

* **Call briefs.** Each list account gets a short brief generated from its facts and SHAP reasons. Every
  brief is checked automatically for required sections, length, and **numbers that do not appear in the
  facts** (20/20 pass offline). Briefs are stored in MongoDB, or JSONL as a fallback.
* **Playbook RAG.** A Chroma index over the retention playbook and resolved tickets, scored on 12
  labeled questions: hit rate@4 0.92, top-1 accuracy 0.83, MRR 0.86 with offline embeddings.
* **Ticket-text features do not help here.** Adding text topics moves raw precision@100 from 0.334 to 0.336.
  The synthetic ticket text is generated from the ticket category, which the model already sees. On
  real tickets, the same ablation is the test to run before shipping text features.

## Hosted demo (GitHub Pages)

The same dashboard runs as a static site on GitHub Pages: **https://minion1227.github.io/customer-churn-retention-lab/**.
Its HTML, CSS and JavaScript are the files in [`src/churnlab/api/static/`](src/churnlab/api/static/), unchanged.
One extra script, [`static-api.js`](src/churnlab/api/site/static-api.js), runs first and answers the
dashboard's `/api/*` requests from JSON files, with the same response shapes and errors as the FastAPI
routes. So the hosted page needs no server and no model. The build writes the stylesheet, the scripts
and the landing view's data into `index.html`, so the first view needs one request (GitHub Pages can
take about a second to answer each one).

```bash
uv run churnlab export-demo   # refresh demo/bundle (7 MB, committed) from the full-run artifacts
uv run churnlab build-site    # bundle + dashboard -> _site/  (make site also previews it on :8090)
```

[`.github/workflows/pages.yml`](.github/workflows/pages.yml) builds and publishes the site on every
push to `main`. Code and style changes go live on push. Numbers change only when the bundle is
re-exported and committed. [`tests/test_demo_bundle.py`](tests/test_demo_bundle.py) checks the bundle
and the site's data against the API. The demo covers the 7,898 accounts that were on at least one
weekly call list, with model reasons for the weeks they were listed. The full API (run locally) covers
every account and week.

## Repository map

```
sql/                       point-in-time snapshot SQL (DuckDB): dates, population, labels, features, leak demo
src/churnlab/
  data/                    synthetic generator · KKBox adapter · pandera contracts
  features/build.py        runs the SQL pipeline → data/processed/snapshots.parquet
  models/                  fair rule baseline · sklearn/XGBoost/PyTorch candidates · tuning · calibration
  evaluation/              capacity metrics · paired bootstrap · segments · k-means clusters · SHAP · leakage audit
  experiment/              power & dry run · sticky hash assignment · ITT/Lin/CACE/Bayes · economics · Monte Carlo
  monitoring/drift.py      PSI drift + realized precision@100 once labels close
  llm/                     ticket-text topics · call briefs with faithfulness checks · playbook RAG + eval
  api/                     FastAPI service with Redis cache · dashboard (static/) and its /api/* data routes
                           · demo_bundle.py + static_site.py + site/ build the hosted demo
  db/postgres.py           warehouse/list loader for PostgreSQL
notebooks/                 01 data & snapshots · 02 model evaluation · 03 retention experiment (executed)
reports/                   evaluation_report.md · experiment_report.md · figures · weekly lists · metrics JSON
docs/                      experiment pre-registration · model card · data dictionary · AWS deploy · playbook
airflow/ docker/ k8s/      weekly DAG · compose stack · API deployment + scoring CronJob + Redis
spark/                     PySpark job that pre-aggregates KKBox's 30 GB listening logs
R/                         independent R cross-check of the experiment analysis
dashboards/                Tableau / Power BI extracts and layout
demo/bundle/               data bundle the hosted demo (GitHub Pages) is built from
tests/                     73 tests: SQL on hand-built worlds, leakage guards, metrics, calibration, experiment, API, KKBox
```

## Limitations

* **Synthetic world.** The generator encodes my assumptions about churn, so a model that recovers them is
  partly circular. The value here is the method: SQL, splits, metrics, audits, experiment design. The
  absolute numbers are not evidence. The KKBox benchmark checks the ranking pipeline on real records;
  it cannot check the experiment.
* **Simulated experiment.** The treatment effect is assumed by design. It shows that the analysis recovers
  a known effect, not that outreach works.
* **Enrollment fell short of plan, and the plan powered the wrong test.** The never-re-enrolled pool
  thinned over winter, while the dry run had replayed summer weeks: 1,787 treated against 2,781 planned
  and 1,856 required. And 1,856 per arm was sized for significance against zero; the profit rule would
  have needed far more (see the decision-power table). A full-year dry run and a rule-based power
  calculation are the fixes.
* **Calibration drifts by season.** The calibrator was fitted on summer weeks. On the winter experiment
  weeks the call list held 21.5 churners per week against 18.4 expected (actual/expected 1.17), and
  the same ~15% under-prediction holds near the 10% enrollment threshold. Ranking is
  unaffected, but expected-saves planning runs ~15% low. `churnlab monitor` flags recalibration when the
  4-week ratio leaves 0.8–1.25; it did so in April 2026.
* **Risk ≠ responsive.** The list ranks by risk, and the highest-risk customers are not necessarily the
  ones a call can help (Ascarza 2018). Targeting by expected *uplift* (T-learner or causal forest trained
  on this experiment's randomized data, evaluated on fresh randomized cohorts, without the simulator's
  hidden churn drivers) is the natural next step.
* **No complaint guardrail.** The pre-registration lists complaint rate as a guardrail, but the synthetic
  world has no complaint outcome, so it is reported as unmeasured.
* **Not run locally.** Docker Compose, Airflow, Kubernetes, the Spark job and the R script are written and
  linted but were not executed end-to-end in the development environment. CI is set up to run the R
  cross-check and the API contract tests.

## Skills demonstrated

| Area | Where |
|---|---|
| SQL, ETL, feature engineering | [`sql/`](sql/) (DuckDB ASOF joins, window functions), [`features/build.py`](src/churnlab/features/build.py), pandera contracts |
| Python, pandas, NumPy, SciPy | generator, metrics, bootstrap, experiment analysis |
| Classification, regression, trees, RF, boosting, neural nets | rule vs LR vs decision tree vs random forest vs XGBoost vs PyTorch MLP ([`models/`](src/churnlab/models/)) |
| Hyperparameter tuning, temporal CV | random search on validation weeks; blocked temporal splits with label-window gaps |
| Clustering | k-means behavioural segments in error analysis |
| Evaluation | precision/recall/F1@k, lift, PR-AUC, ROC-AUC, Brier/calibration, RMSE/MAE/coverage in Monte Carlo |
| Hypothesis testing, A/B testing, probability | power/MDE and power for the decision rule, Newcombe CI, Lin regression adjustment, CACE, Bayesian check, assignment reconciliation, within-week permutation test, peeking simulation, block bootstrap |
| Time series | weekly snapshots, AR(1) engagement in the generator, seasonality, PSI drift over time |
| LLM apps, RAG, embeddings, vector DB, prompt engineering | OpenAI via LangChain, Chroma, offline LSA fallback, brief prompts with guardrails |
| LLM / retrieval evaluation | faithfulness, section and length checks; hit rate@k, MRR, semantic relevance, latency |
| NLP | ticket-text topic features and ablation |
| Spark, Airflow | [`spark/`](spark/) KKBox log aggregation; [`airflow/dags/`](airflow/dags/) weekly scoring DAG |
| FastAPI, REST, Redis | [`api/`](src/churnlab/api/) with cache and a dashboard UI; contract tests in CI |
| PostgreSQL, MongoDB | [`db/postgres.py`](src/churnlab/db/postgres.py) list store; brief store |
| Docker, Kubernetes, AWS | [`docker/`](docker/), [`k8s/`](k8s/), [`docs/deploy_aws.md`](docs/deploy_aws.md) |
| Monitoring | [`monitoring/drift.py`](src/churnlab/monitoring/drift.py) |
| Matplotlib, Seaborn, Plotly, Tableau / Power BI | [`reports/figures/`](reports/figures/), interactive HTML, [`dashboards/`](dashboards/) extracts |
| R, Jupyter | [`R/experiment_crosscheck.R`](R/experiment_crosscheck.R), [`notebooks/`](notebooks/) |
| Engineering practice | uv lockfile, ruff, pre-commit, pytest, GitHub Actions, typer CLI, Makefile |

## References

* Ascarza, E. (2018). Retention Futility: Targeting High-Risk Customers Might Be Ineffective. *JMR* 55(1).
* Lin, W. (2013). Agnostic notes on regression adjustments to experimental data. *Annals of Applied Statistics* 7(1).
* Newcombe, R. G. (1998). Interval estimation for the difference between independent proportions. *Statistics in Medicine* 17(8).
* Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3).
* Kohavi, R., Tang, D., Xu, Y. (2020). *Trustworthy Online Controlled Experiments.* Cambridge University Press.
* Mitchell, M. et al. (2019). Model Cards for Model Reporting. *FAT\**.
* KKBox WSDM Cup 2018 churn prediction challenge (Kaggle).

## Photo credits

The dashboard's photographs come from the [NASA Image and Video Library](https://images.nasa.gov), cropped and compressed in [`src/churnlab/api/static/img/`](src/churnlab/api/static/img/). NASA material is generally not subject to copyright in the United States; NASA does not endorse this project.

| Where | Image | Credit |
|---|---|---|
| Highlights: this week | The "Discover" supercomputer, NASA Center for Climate Simulation ([GSFC_20151001_2015-17981_264-268](https://images.nasa.gov/details/GSFC_20151001_2015-17981_264-268)) | NASA Goddard, Bill Hrybyk |
| Highlights: models | The Pleiades supercomputer, NASA Advanced Supercomputing facility ([ARC-2008-ACD08-0272-005](https://images.nasa.gov/details/ARC-2008-ACD08-0272-005)) | NASA Ames, Dominic Hart |
| Highlights: leakage audit | Pleiades tape-storage library ([ACD15-0062-021](https://images.nasa.gov/details/ACD15-0062-021)) | NASA Ames, Dominic Hart |
| Highlights: experiment | Test-monitoring control room, Propulsion Systems Lab ([GRC-2025-C-07466](https://images.nasa.gov/details/GRC-2025-C-07466)) | NASA Glenn, Quentin Schwinn |
| Highlights: monitoring | Hubble operations control room, telemetry consoles ([GSFCRR2021071551](https://images.nasa.gov/details/GSFCRR2021071551)) | NASA Goddard, Rebecca Roth |
| Page background (dark) | Rows of the Pleiades supercomputer ([ACD15-0062-004](https://images.nasa.gov/details/ACD15-0062-004)) | NASA Ames, Dominic Hart |
| Page background (light) | An aisle of the Pleiades supercomputer ([ARC-2008-ACD08-0272-008](https://images.nasa.gov/details/ARC-2008-ACD08-0272-008)) | NASA Ames, Dominic Hart |

**Fonts:** [Inter](https://github.com/rsms/inter), [Roboto](https://github.com/googlefonts/roboto-classic) and
[JetBrains Mono](https://github.com/JetBrains/JetBrainsMono), Latin subsets served with the dashboard
([`src/churnlab/api/static/fonts/`](src/churnlab/api/static/fonts/)) under the SIL Open Font License 1.1
(licence texts alongside).

License: MIT. All data in this repository is synthetic.
