-- Map the KKBox WSDM Cup 2018 files (downloaded by the user from Kaggle; not redistributable)
-- onto the project's warehouse schema so the same snapshot SQL runs on real data.
--
-- KKBox churn definition: no new valid subscription within 30 days after the membership
-- expires. We therefore use grace_days = 30 in configs/kkbox.yaml: a label is final only
-- 30 + 30 days after the scoring date, and the train/val/test gaps grow accordingly.
--
-- What KKBox cannot supply: support tickets (empty table) and failed charges (no failures in
-- the transaction log). Those features are constant 0 on KKBox; say so in the README.

CREATE OR REPLACE TABLE kk_tx AS
SELECT
    msno,
    strptime(CAST(transaction_date AS VARCHAR), '%Y%m%d')::DATE        AS tx_date,
    strptime(CAST(membership_expire_date AS VARCHAR), '%Y%m%d')::DATE  AS expire_date,
    payment_plan_days, plan_list_price, actual_amount_paid, is_auto_renew, is_cancel
FROM read_csv_auto('{kk_dir}/transactions*.csv', union_by_name = true);

CREATE OR REPLACE TABLE kk_ids AS
SELECT msno, ROW_NUMBER() OVER (ORDER BY msno) AS account_id
FROM (SELECT DISTINCT msno FROM kk_tx);

-- Paid periods: each valid (non-cancel) transaction pays until its expire date.
CREATE OR REPLACE TABLE billing_periods AS
SELECT i.account_id, t.tx_date AS period_start, t.expire_date AS period_end, t.actual_amount_paid AS amount
FROM kk_tx t JOIN kk_ids i USING (msno)
WHERE t.is_cancel = 0 AND t.expire_date > t.tx_date;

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
       ROUND(t.plan_list_price * 30.0 / NULLIF(t.payment_plan_days, 0), 2) AS mrr,
       1                                                                   AS seats,
       t.tx_date                                                           AS effective_from,
       LEAD(t.tx_date) OVER (PARTITION BY i.account_id ORDER BY t.tx_date) AS effective_to
FROM kk_tx t JOIN kk_ids i USING (msno)
WHERE t.is_cancel = 0;

CREATE OR REPLACE TABLE payments AS
SELECT ROW_NUMBER() OVER () AS payment_id, i.account_id, CAST(t.tx_date AS TIMESTAMP) AS attempted_at,
       t.actual_amount_paid AS amount, 'succeeded' AS status, CAST(NULL AS VARCHAR) AS failure_code
FROM kk_tx t JOIN kk_ids i USING (msno);

CREATE OR REPLACE TABLE accounts AS
SELECT i.account_id,
       COALESCE(strptime(CAST(m.registration_init_time AS VARCHAR), '%Y%m%d')::DATE, s.start_date) AS signup_date,
       CASE WHEN (SELECT MAX(payment_plan_days) FROM kk_tx x WHERE x.msno = i.msno) >= 360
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
