# Data dictionary

> All data in this repository is **synthetic**, produced by `src/churnlab/data/synthetic.py`.
> The optional real-data track (KKBox, `configs/kkbox.yaml`) maps onto the same schema; the user
> downloads it from Kaggle and it is never committed.

## Warehouse tables (`data/raw/synthetic/*.parquet`)

| Table | Grain | Key columns | Notes |
|---|---|---|---|
| `accounts` | account | `account_id`, `signup_date`, `billing_cycle`, `industry`, `company_size`, `acquisition_channel`, `region` | Attributes known at signup. |
| `plan_history` | account x plan change | `plan`, `mrr`, `seats`, `effective_from`, `effective_to` | Type-2 history; features join the plan **as of** the scoring date. |
| `subscriptions` | account | `start_date`, `cancel_requested_at`, `end_date`, `churn_type`, `cancellation_reason`, `reason_recorded_at` | `end_date` = end of the paid period (the churn date). `cancellation_reason` is entered after the account closes: **post-outcome, never a feature**. |
| `billing_periods` | paid period | `period_start`, `period_end`, `amount` | Source of `days_until_renewal` and `in_dunning`. |
| `payments` | charge attempt | `attempted_at`, `status`, `failure_code` | Renewal charges and dunning retries (day +3, +7, +12). |
| `activity_daily` | account x day | `activity_date`, `active_users`, `sessions`, `usage_minutes` | Days with no activity have no row. |
| `tickets` | ticket | `created_at`, `resolved_at`, `category`, `priority`, `subject`, `body`, `csat_score` | `resolved_at` and `csat_score` are filled later: a ticket counts as open at *t* if created before *t* and not resolved before *t*. |
| `truth_churn` | account | `churn_driver`, `poor_onboarding`, `card_risk`, `champion_shocks` | **Simulator ground truth.** Used only by the experiment simulator, never by the model or the analysis. |

## Snapshot table (`data/processed/snapshots.parquet`)

One row per **(account, scoring Monday)** for accounts that subscribed before the Monday, had not churned
before it, and had not already requested cancellation before it.

| Column | Definition (all events strictly before Monday 00:00) |
|---|---|
| `login_days_7`, `login_days_30` | Days with any activity in the last 7 / 30 days |
| `login_days_prev_30` | Active days in days 31-60 before scoring |
| `usage_minutes_30`, `usage_minutes_prev_30` | Usage minutes in the last 30 days / the 30 days before that |
| `usage_change_pct` | (last 30 - previous 30) / previous 30; NULL when there was no prior usage |
| `avg_active_users_30`, `seat_utilization` | Mean daily active users; divided by paid seats |
| `days_since_last_active` | Capped at 61 |
| `plan`, `mrr`, `seats` | As of the scoring date (plan changes on the Monday are not yet visible) |
| `tenure_days` | Days since signup |
| `days_until_renewal` | End of the current paid period minus scoring date (negative = renewal charge failing) |
| `in_dunning` | 1 if the paid period has ended but the account is still active (retrying payment) |
| `open_tickets`, `open_high_priority` | Tickets open at the scoring date |
| `tickets_30d`, `tickets_90d`, `billing_tickets_30d` | Tickets created in the window |
| `payment_failures_30d`, `payment_failures_90d` | Failed charge attempts in the window |
| `scoring_month` | Calendar month (seasonality) |
| **`churn_30d`** | **Label:** `end_date` in [scoring date, scoring date + 30 days) |
| `churn_type` | voluntary / involuntary, for evaluation slices only |
| `label_complete` | The label window is fully inside the data |
| `block` | train / val / test / experiment / None (gap week) |

## How the synthetic world works

See the module docstring of `src/churnlab/data/synthetic.py`. Key behaviours deliberately built in, so
the evaluation has something real to find:

* **Champion leaves:** a permanent drop in an account's engagement; usage falls, then churn risk rises.
* **Poor onboarding:** a quarter of new accounts ramp slowly and churn early.
* **Education summer dip:** usage drops in July-August **without** higher churn risk (a trap for a usage rule).
* **Price increase (2024-07-01, Basic plan):** a temporary spike in voluntary churn.
* **Dunning:** failed renewals retried three times; if all fail, involuntary churn.
* **Annual plans:** can only churn at renewal; cancellation decisions cluster in the 45 days before it.
* **Budget churn:** a share of cancellations is unrelated to any observable signal.
