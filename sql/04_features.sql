-- Point-in-time features. Rule: every event used has a timestamp strictly before the
-- scoring date (Monday 00:00). tests/test_leakage.py deletes all events on or after a
-- scoring date and asserts these features do not change.

-- 1) Recent activity and change in behaviour (60-day lookback)
CREATE OR REPLACE TABLE feat_activity AS
SELECT
    p.scoring_date,
    p.account_id,
    COUNT(a.activity_date) FILTER (WHERE a.activity_date >= p.scoring_date - INTERVAL 7 DAY)  AS login_days_7,
    COUNT(a.activity_date) FILTER (WHERE a.activity_date >= p.scoring_date - INTERVAL 30 DAY) AS login_days_30,
    COUNT(a.activity_date) FILTER (WHERE a.activity_date <  p.scoring_date - INTERVAL 30 DAY) AS login_days_prev_30,
    COALESCE(SUM(a.usage_minutes) FILTER (WHERE a.activity_date >= p.scoring_date - INTERVAL 30 DAY), 0) AS usage_minutes_30,
    COALESCE(SUM(a.usage_minutes) FILTER (WHERE a.activity_date <  p.scoring_date - INTERVAL 30 DAY), 0) AS usage_minutes_prev_30,
    COALESCE(SUM(a.active_users)  FILTER (WHERE a.activity_date >= p.scoring_date - INTERVAL 30 DAY), 0) / 30.0 AS avg_active_users_30,
    COALESCE(DATE_DIFF('day', MAX(a.activity_date), p.scoring_date), 61) AS days_since_last_active
FROM population AS p
LEFT JOIN activity_daily AS a
  ON a.account_id = p.account_id
 AND a.activity_date <  p.scoring_date
 AND a.activity_date >= p.scoring_date - INTERVAL 60 DAY
GROUP BY p.scoring_date, p.account_id;

-- 2) Subscription history: plan as of the scoring date (plans change over time),
--    tenure, and days until the paid period ends.
CREATE OR REPLACE TABLE feat_subscription AS
SELECT
    p.scoring_date,
    p.account_id,
    ph.plan,
    ph.mrr,
    ph.seats,
    acc.billing_cycle,
    acc.industry,
    acc.company_size,
    acc.acquisition_channel,
    acc.region,
    DATE_DIFF('day', acc.signup_date, p.scoring_date)  AS tenure_days,
    DATE_DIFF('day', p.scoring_date, bp.period_end)     AS days_until_renewal,
    -- Paid period already over but account still active => renewal charge in dunning.
    CAST(bp.period_end <= p.scoring_date AS INTEGER)    AS in_dunning
FROM population AS p
JOIN accounts AS acc USING (account_id)
ASOF LEFT JOIN plan_history AS ph
  ON ph.account_id = p.account_id AND p.scoring_date > ph.effective_from
ASOF LEFT JOIN billing_periods AS bp
  ON bp.account_id = p.account_id AND p.scoring_date > bp.period_start;

-- 3) Support friction: ticket state AS OF the scoring date. A ticket is open at t if it
--    was created before t and not resolved before t.
CREATE OR REPLACE TABLE feat_tickets AS
SELECT
    p.scoring_date,
    p.account_id,
    COUNT(t.ticket_id) FILTER (WHERE t.resolved_at IS NULL OR t.resolved_at >= p.scoring_date) AS open_tickets,
    COUNT(t.ticket_id) FILTER (WHERE (t.resolved_at IS NULL OR t.resolved_at >= p.scoring_date)
                                 AND t.priority = 'high')                                       AS open_high_priority,
    COUNT(t.ticket_id) FILTER (WHERE t.created_at >= p.scoring_date - INTERVAL 30 DAY)          AS tickets_30d,
    COUNT(t.ticket_id) FILTER (WHERE t.created_at >= p.scoring_date - INTERVAL 30 DAY
                                 AND t.category = 'billing')                                    AS billing_tickets_30d,
    COUNT(t.ticket_id) FILTER (WHERE t.created_at >= p.scoring_date - INTERVAL 90 DAY)          AS tickets_90d
FROM population AS p
LEFT JOIN tickets AS t
  ON t.account_id = p.account_id
 AND t.created_at < p.scoring_date
GROUP BY p.scoring_date, p.account_id;

-- 4) Billing friction: failed charges recorded before the scoring date.
CREATE OR REPLACE TABLE feat_payments AS
SELECT
    p.scoring_date,
    p.account_id,
    COUNT(pay.payment_id) FILTER (WHERE pay.status = 'failed'
                                    AND pay.attempted_at >= p.scoring_date - INTERVAL 30 DAY) AS payment_failures_30d,
    COUNT(pay.payment_id) FILTER (WHERE pay.status = 'failed'
                                    AND pay.attempted_at >= p.scoring_date - INTERVAL 90 DAY) AS payment_failures_90d
FROM population AS p
LEFT JOIN payments AS pay
  ON pay.account_id = p.account_id
 AND pay.attempted_at < p.scoring_date
 AND pay.attempted_at >= p.scoring_date - INTERVAL 90 DAY
GROUP BY p.scoring_date, p.account_id;

-- 5) Assemble one row per (account, scoring_date).
CREATE OR REPLACE TABLE features AS
SELECT
    p.scoring_date,
    p.account_id,
    a.login_days_7,
    a.login_days_30,
    a.login_days_prev_30,
    a.usage_minutes_30,
    a.usage_minutes_prev_30,
    -- Relative change vs the previous 30 days; NULL when there was no prior usage.
    CASE WHEN a.usage_minutes_prev_30 > 0
         THEN (a.usage_minutes_30 - a.usage_minutes_prev_30) / a.usage_minutes_prev_30 END AS usage_change_pct,
    a.avg_active_users_30,
    a.avg_active_users_30 / NULLIF(s.seats, 0) AS seat_utilization,
    a.days_since_last_active,
    s.plan, s.mrr, s.seats, s.billing_cycle, s.industry, s.company_size,
    s.acquisition_channel, s.region, s.tenure_days, s.days_until_renewal, s.in_dunning,
    t.open_tickets, t.open_high_priority, t.tickets_30d, t.billing_tickets_30d, t.tickets_90d,
    pay.payment_failures_30d, pay.payment_failures_90d,
    EXTRACT(month FROM p.scoring_date) AS scoring_month
FROM population AS p
JOIN feat_activity     AS a   USING (scoring_date, account_id)
JOIN feat_subscription AS s   USING (scoring_date, account_id)
JOIN feat_tickets      AS t   USING (scoring_date, account_id)
JOIN feat_payments     AS pay USING (scoring_date, account_id);
