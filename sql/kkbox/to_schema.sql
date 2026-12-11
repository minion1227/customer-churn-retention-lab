-- Map the KKBox WSDM Cup 2018 files (downloaded by the user from Kaggle; not redistributable)
-- onto the project's warehouse schema so the same snapshot SQL runs on real data.
--
-- KKBox churn definition: no new valid subscription within 30 days after the membership
-- expires. We therefore use grace_days = 30 in configs/kkbox.yaml: a label is final only
-- 30 + 30 days after the scoring date, and the train/val/test gaps grow accordingly.
--
-- What KKBox cannot supply: support tickets (empty table) and failed charges (no failures in
-- the transaction log). Those features are constant 0 on KKBox; say so in the README.

-- DISTINCT: a safeguard in case transactions_v2.csv repeats rows of transactions.csv (it shares none).
CREATE OR REPLACE TABLE kk_tx AS
SELECT DISTINCT
    msno,
    strptime(CAST(transaction_date AS VARCHAR), '%Y%m%d')::DATE        AS tx_date,
    strptime(CAST(membership_expire_date AS VARCHAR), '%Y%m%d')::DATE  AS expire_date,
    payment_plan_days, plan_list_price, actual_amount_paid, is_auto_renew, is_cancel
FROM read_csv_auto('{kk_dir}/transactions*.csv', union_by_name = true);

-- Fixed, label-blind member sample: keep a member when the first 4 hex digits of
-- md5(salt || ':' || msno) fall below the threshold for the configured fraction ('g' = keep all).
CREATE OR REPLACE TABLE kk_ids AS
SELECT msno, ROW_NUMBER() OVER (ORDER BY msno) AS account_id
FROM (SELECT DISTINCT msno FROM kk_tx)
WHERE left(md5('{sample_salt}' || ':' || msno), 4) < '{sample_cut}'
{member_filter};

-- Paid periods: each valid (non-cancel) transaction pays until its expire date. ~10k member-days
-- have several transactions with different expiry dates; as-of joins would then pick one
-- arbitrarily (different features on every run), so there is one period per member and start
-- date, paid through the latest expiry. Every choice below is deterministic for the same reason.
CREATE OR REPLACE TABLE billing_periods AS
SELECT i.account_id, t.tx_date AS period_start, MAX(t.expire_date) AS period_end,
       SUM(t.actual_amount_paid) AS amount
FROM kk_tx t JOIN kk_ids i USING (msno)
WHERE t.is_cancel = 0 AND t.expire_date > t.tx_date
GROUP BY i.account_id, t.tx_date;

-- Churn = first expiry not followed by a new paid period within 30 days.
CREATE OR REPLACE TABLE kk_gaps AS
SELECT account_id, period_end,
       LEAD(period_start) OVER (PARTITION BY account_id ORDER BY period_start) AS next_start,
       MAX(period_end) OVER (PARTITION BY account_id ORDER BY period_start
                             ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS paid_through
FROM billing_periods;

CREATE OR REPLACE TABLE subscriptions AS
SELECT
    i.account_id,
    MIN(b.period_start)                                                    AS start_date,
    CAST(NULL AS TIMESTAMP)                                                AS cancel_requested_at,
    (SELECT MIN(g.paid_through) FROM kk_gaps g
      WHERE g.account_id = i.account_id
        AND (g.next_start IS NULL OR g.next_start > g.paid_through + INTERVAL 30 DAY)
        AND g.paid_through + INTERVAL 30 DAY <= DATE '{data_end}')         AS end_date,
    'unknown'                                                              AS churn_type,
    CAST(NULL AS VARCHAR)                                                  AS cancellation_reason,
    CAST(NULL AS DATE)                                                     AS reason_recorded_at
FROM kk_ids i JOIN billing_periods b USING (account_id)
GROUP BY i.account_id;

CREATE OR REPLACE TABLE plan_history AS
SELECT i.account_id,
       CAST(t.payment_plan_days AS VARCHAR) || 'd'                         AS plan,
       -- Price per 30 days. ~0.9M transactions record plan length 0 and list price 0 although the
       -- member paid (~158 on average) for a ~31-day period: use what was paid and the period the
       -- transaction itself set (both known when it happens). 0 if still undefined.
       COALESCE(ROUND(
           CASE WHEN t.plan_list_price > 0 THEN t.plan_list_price ELSE t.actual_amount_paid END * 30.0
           / NULLIF(CASE WHEN t.payment_plan_days > 0 THEN t.payment_plan_days
                         ELSE GREATEST(DATE_DIFF('day', t.tx_date, t.expire_date), 0) END, 0), 2), 0) AS mrr,
       1                                                                   AS seats,
       t.tx_date                                                           AS effective_from,
       LEAD(t.tx_date) OVER (PARTITION BY i.account_id ORDER BY t.tx_date) AS effective_to
FROM (
    -- one plan per member and day: the transaction that set the latest expiry (fixed tie-breaks)
    SELECT * FROM kk_tx WHERE is_cancel = 0
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY msno, tx_date
        ORDER BY expire_date DESC, payment_plan_days DESC, plan_list_price DESC,
                 actual_amount_paid DESC, is_auto_renew DESC) = 1
) t JOIN kk_ids i USING (msno);

CREATE OR REPLACE TABLE payments AS
SELECT ROW_NUMBER() OVER (ORDER BY i.account_id, t.tx_date, t.expire_date, t.payment_plan_days,
                          t.plan_list_price, t.actual_amount_paid, t.is_cancel, t.is_auto_renew)
           AS payment_id, i.account_id, CAST(t.tx_date AS TIMESTAMP) AS attempted_at,
       t.actual_amount_paid AS amount, 'succeeded' AS status, CAST(NULL AS VARCHAR) AS failure_code
FROM kk_tx t JOIN kk_ids i USING (msno);

CREATE OR REPLACE TABLE accounts AS
SELECT i.account_id,
       -- A member cannot have paid before registering: a later registration date is a data error.
       LEAST(COALESCE(strptime(CAST(m.registration_init_time AS VARCHAR), '%Y%m%d')::DATE, s.start_date),
             s.start_date)                                                  AS signup_date,
       -- Billing cycle of the FIRST paid plan: known from the start. (A max over all transactions
       -- would let a later switch to an annual plan leak into earlier snapshots.)
       CASE WHEN (SELECT payment_plan_days FROM kk_tx x
                  WHERE x.msno = i.msno AND x.is_cancel = 0 AND x.expire_date > x.tx_date
                  ORDER BY tx_date, expire_date DESC, payment_plan_days DESC LIMIT 1) >= 360
            THEN 'annual' ELSE 'monthly' END                               AS billing_cycle,
       'consumer_music'                                                     AS industry,
       'individual'                                                         AS company_size,
       'registered_via_' || COALESCE(CAST(m.registered_via AS VARCHAR), 'unknown') AS acquisition_channel,
       'city_' || COALESCE(CAST(m.city AS VARCHAR), 'unknown')              AS region
FROM kk_ids i
JOIN subscriptions s USING (account_id)
LEFT JOIN read_csv_auto('{kk_dir}/members*.csv', union_by_name = true) m USING (msno);

-- Daily listening = activity, one row per (account, day). The activity source is either the raw
-- user_logs CSVs (aggregated here by DuckDB) or the daily parquet written by
-- spark/kkbox_daily_activity.py (392M log rows / ~30 GB), chosen in churnlab/data/kkbox.py.
CREATE OR REPLACE TABLE activity_daily AS
SELECT i.account_id,
       a.activity_date,
       1                          AS active_users,
       CAST(a.sessions AS INTEGER) AS sessions,
       CAST(a.usage_minutes AS INTEGER) AS usage_minutes
FROM ({activity_source}) a
JOIN kk_ids i USING (msno);

CREATE OR REPLACE TABLE tickets (
    ticket_id BIGINT, account_id BIGINT, created_at TIMESTAMP, resolved_at TIMESTAMP,
    category VARCHAR, priority VARCHAR, subject VARCHAR, body VARCHAR, csat_score DOUBLE
);

-- Auto-renew and cancellation flags (KKBox only; read by sql/kkbox/05_member_flags.sql when the
-- config lists member_events under scoring.extra_tables). One row per member and transaction day,
-- so same-day rows cannot make the result depend on row order:
--   cancelled  : a cancellation transaction (is_cancel = 1) that day
--   renewed    : a paid (non-cancel) transaction that day
--   auto_renew : auto-renew flag of that day's paid transactions (NULL when there were none)
CREATE OR REPLACE TABLE member_events AS
SELECT i.account_id,
       t.tx_date                                                         AS event_date,
       CAST(MAX(t.is_cancel) AS INTEGER)                                 AS cancelled,
       CAST(MAX(CASE WHEN t.is_cancel = 0 THEN 1 ELSE 0 END) AS INTEGER) AS renewed,
       CAST(MAX(CASE WHEN t.is_cancel = 0 THEN t.is_auto_renew END) AS INTEGER) AS auto_renew
FROM kk_tx t JOIN kk_ids i USING (msno)
GROUP BY i.account_id, t.tx_date;
