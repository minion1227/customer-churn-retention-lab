# Customer Churn & Retention Lab

**Who should a 100-call retention team phone each Monday, and does calling them pay for itself?**

An end-to-end churn program for a fictional B2B subscription-software company: point-in-time SQL
snapshots, a capacity-aware model comparison with leakage audits, a pre-registered randomized retention
experiment with cost per cancellation prevented, and the serving, orchestration and monitoring pieces
needed to run it weekly.

> **Live demo:** [minion1227.github.io/customer-churn-retention-lab](https://minion1227.github.io/customer-churn-retention-lab/),
> the dashboard below as a static site ([how it works](#hosted-demo-github-pages)).

> **Data notice.** All results come from a clearly labeled **synthetic** world
> ([`src/churnlab/data/synthetic.py`](src/churnlab/data/synthetic.py)): 52k accounts over 3.4 years,
> 19M rows, with seasonality, a price increase, failed-payment retries, annual renewals and hidden churn
> drivers. Experiment outcomes are **simulated** with a known true effect. The numbers demonstrate the
> method; they say nothing about real customers. A [KKBox adapter](#running-it-on-real-data-kkbox) runs
> the same pipeline on public subscription data.

---

## Results at a glance

**1. The model list finds 2x as many saveable churners as the current rule.** Measured on 13 held-out test
Mondays, each with a top-100 list:

| | churners per 100 calls | **voluntary churners per 100 calls**¹ | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| Random list | 2.1 | – | 0.021 | 0.50 |
| Usage-drop rule (best of 4 variants, tuned like the models) | 9.6 | 9.4 | 0.045 | 0.65 |
| Logistic regression | 21.5 | 11.0 | 0.084 | 0.75 |
| Decision tree / random forest / PyTorch MLP | 32.6 / 31.8 / 31.0 | | 0.093 / 0.127 / 0.125 | 0.76 / 0.80 / 0.80 |
| **XGBoost (production, beta-calibrated)** | **33.3** | **19.4** | **0.130** | **0.80** |

¹ *Accounts whose renewal charge is already failing are easy to predict but are a billing problem, not a
call, so the operational list routes them to the dunning workflow. On the raw list, 313 of XGBoost's 433
catches were failing cards. This column is the number the retention team would actually feel.*

XGBoost beat the rule by **+23.7 churners per week** (paired bootstrap 95% CI +21.6 to +25.8) in 13 of 13
weeks, and beat logistic regression by +11.8 (CI +9.9 to +13.8).
→ [`reports/evaluation_report.md`](reports/evaluation_report.md)

![Hits per 100 calls by test Monday](reports/figures/weekly_precision_at_100.png)

**2. Leakage is checked, not assumed.** Features rebuilt from a world with every post-Monday event
deleted match production exactly on 3 of 3 test Mondays. Train, validation and test blocks are separated
by 35 days, more than the 30-day label window. A planted-leak demo shows what leakage looks like:
precision@100 jumps from 0.33 to **0.67** and ROC-AUC from 0.80 to **0.96**. The single-feature AUC screen
flagged **none** of the three leaks, which is why recomputation is the primary guard.

**3. The retention experiment says *iterate*, not *scale*.** A 30-week account-level randomized test
with sticky hash assignment, capacity-exact at 100 contacts per week:

| | |
|---|---|
| Design | threshold 10% (chosen by a pre-launch dry run), baseline 13.9%, MDE 3 pp, **1,883 per arm** for 80% power |
| Enrolled | 2,094 treatment / 2,080 control (SRM p = 0.83) |
| ITT churn reduction | **1.6 pp** (Newcombe 95% CI −0.5 to 3.7, p = 0.13), Lin-adjusted 1.5 pp; per reached account 2.5 pp |
| Cost per cancellation prevented | **$922** (bootstrap CI $402 to unbounded) vs $600 value per save |
| Net value per contact | **−$5.24** (CI −$17.84 to +$7.37) → decision **ITERATE** |
| Where it works | highest-risk third: 3.4 pp reduction, CI −0.8 to 7.5 (exploratory); simulator truth: onboarding and low-engagement churners are saveable, budget and failed-payment churners are not |

The simulated true effect is 2.7 pp, just above break-even; with 2,094 treated the test had about 67%
power to call it, and it did not. The analysis is validated by Monte Carlo over 300 redraws: bias ≈ 0,
94.3% CI coverage. A peeking simulation over 1,000 null runs shows stopping at the first weekly p < 0.05
declares a false win 23% of the time, against 6.9% (±1.4 pp simulation error) for the single readout.
→ [`reports/experiment_report.md`](reports/experiment_report.md) ·
[pre-registration](docs/experiment_design.md)

![Experiment effect vs break-even](reports/figures/experiment_effect.png)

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
    T --> M[Rule vs LR vs tree vs RF<br/>vs XGBoost vs PyTorch MLP<br/>tuned on val by precision@100]
    M --> E[Evaluation report<br/>paired bootstrap · segments<br/>SHAP case files · leakage audit]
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
| **Precision@100 per week, averaged over weeks** | The team has 100 calls, not a threshold; a random list's PR-AUC is the base rate (2.1%), not 0.5 |
| **The rule gets a tuning budget too** | Beating a straw man proves nothing; 4 rule variants were tuned on validation |
| **Dunning accounts routed out of the call list** | They inflate model precision but need a billing fix, not outreach |
| **Experiment eligibility by threshold, chosen in a dry run** | A never-re-enrolled pool depletes; a top-N cut alone would starve enrollment and shift the baseline |
| **Decide on net value per contact, not p-value** | Break-even is 2.5 pp at $15/contact and $600/save: an effect can be "significant" and still lose money, or real (2.7 pp here) and still unproven |
| **Calibrate for the top of the list** | Platt scaling on probabilities halved the 90th-99.5th percentile and overstated the top 0.1%; the calibrator is now chosen by a pre-set rule on call-list expected counts, and monitored weekly |

## Hosted demo (GitHub Pages)

The same dashboard runs as a static site on GitHub Pages: **https://minion1227.github.io/customer-churn-retention-lab/**.
Its HTML, CSS and JavaScript are the files in [`src/churnlab/api/static/`](src/churnlab/api/static/), unchanged.
One extra script, [`static-api.js`](src/churnlab/api/site/static-api.js), loads first and answers the
dashboard's `/api/*` requests from JSON files, with the same response shapes and errors as the FastAPI
routes. So the hosted page needs no server and no model.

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
tests/                     53 tests: SQL on hand-built worlds, leakage guards, metrics, calibration, experiment, API, KKBox
```

## Quickstart

```bash
uv sync --all-extras          # Python 3.12, pinned by uv.lock
make all                      # generate → snapshots → train → evaluate → score → experiment → monitor → dashboards → llm
make test                     # 53 tests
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
CHURNLAB_CONFIG=configs/kkbox.yaml uv run churnlab snapshots   # then train / evaluate as usual
```

The adapter maps KKBox's churn definition (no renewal within 30 days of expiry) onto the same schema, with
a 30-day grace period added to the label lag. KKBox has no support tickets or failed charges, so those
features are constant there. The adapter is tested on hand-written records, for both the raw-log and the
Spark path; the full dataset was not run for this README.

## What the LLM layer adds, and what it doesn't

* **Call briefs.** Each list account gets a short brief generated from its facts and SHAP reasons. Every
  brief is checked automatically for required sections, length, and **numbers that do not appear in the
  facts** (20/20 pass offline). Briefs are stored in MongoDB, or JSONL as a fallback.
* **Playbook RAG.** A Chroma index over the retention playbook and resolved tickets, scored on 12
  labeled questions: hit rate@4 0.92, top-1 accuracy 0.83, MRR 0.86 with offline embeddings.
* **Ticket-text features do not help here.** Adding text topics moves precision@100 from 0.333 to 0.335.
  The synthetic ticket text is generated from the ticket category, which the model already sees. On
  real tickets, the same ablation is the test to run before shipping text features.

## Monitoring

Each Monday, PSI is computed for the score and key inputs against training, and realized precision@100
once labels close. Across 43 post-training weeks, score PSI stayed below 0.04 and realized precision held
at 0.28–0.43. Six January–February weeks are flagged **watch** for a post-holiday `usage_change` shift.
Tenure drifts by construction as the base ages, so it is reported but not alerted on: an alert that fires
every week gets ignored.

## Limitations

* **Synthetic world.** The generator encodes my assumptions about churn, so a model that recovers them is
  partly circular. The value here is the method: SQL, splits, metrics, audits, experiment design. The
  absolute numbers are not evidence. KKBox is the path to real-data numbers.
* **Simulated experiment.** The treatment effect is assumed by design. It shows that the analysis recovers
  a known effect, not that outreach works.
* **Enrollment fell short of plan.** The never-re-enrolled pool thinned over winter, while the dry run
  had replayed summer weeks. Enrollment was 2,094 against 2,970 planned and still cleared the 1,883
  required. A full-year dry run would have caught this.
* **Calibration drifts by season.** The calibrator was fitted on summer weeks. On the winter experiment
  weeks the call list held 21.7 churners per week against 18.6 expected (actual/expected 1.17). Ranking is
  unaffected, but expected-saves planning runs ~15% low. `churnlab monitor` flags recalibration when the
  4-week ratio leaves 0.8–1.25; it did so in April 2026.
* **Risk ≠ saveable.** The list ranks by risk. Targeting by expected *uplift* (T-learner or causal forest
  on this experiment's randomized data) is the natural next step.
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
| Hypothesis testing, A/B testing, probability | power/MDE, Newcombe CI, Lin regression adjustment, CACE, Bayesian check, SRM, peeking simulation |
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
| Highlights: experiment | Simulation results on the NAS hyperwall, cropped ([ARC-2007-ACD07-0064-007](https://images.nasa.gov/details/ARC-2007-ACD07-0064-007)) | NASA Ames, Eric James |
| Highlights: monitoring | Hubble operations control room, telemetry consoles ([GSFCRR2021071551](https://images.nasa.gov/details/GSFCRR2021071551)) | NASA Goddard, Rebecca Roth |
| Page background (dark) | Rows of the Pleiades supercomputer ([ACD15-0062-004](https://images.nasa.gov/details/ACD15-0062-004)) | NASA Ames, Dominic Hart |
| Page background (light) | An aisle of the Pleiades supercomputer ([ARC-2008-ACD08-0272-008](https://images.nasa.gov/details/ARC-2008-ACD08-0272-008)) | NASA Ames, Dominic Hart |

License: MIT. All data in this repository is synthetic.
