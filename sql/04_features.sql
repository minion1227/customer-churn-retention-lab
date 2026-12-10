-- Point-in-time features. Rule: every event used has a timestamp strictly before the
-- scoring date (Monday 00:00). tests/test_leakage.py deletes all events on or after a
-- scoring date and asserts these features do not change.

-- Scaling note: each event is joined to the few scoring Mondays whose lookback window contains
-- it (a range join against the small scoring_dates table), aggregated, and only then attached to
-- the population. Joining population x all of an account's events and filtering afterwards gives
-- the same numbers but grows with (Mondays x events per account): billions of pairs on KKBox.

-- 1) Recent activity and change in behaviour (60-day lookback)
CREATE OR REPLACE TABLE activity_by_monday AS
SELECT
    sd.scoring_date,
    a.account_id,
    COUNT(*) FILTER (WHERE a.activity_date >= sd.scoring_date - INTERVAL 7 DAY)  AS login_days_7,
    COUNT(*) FILTER (WHERE a.activity_date >= sd.scoring_date - INTERVAL 30 DAY) AS login_days_30,
    COUNT(*) FILTER (WHERE a.activity_date <  sd.scoring_date - INTERVAL 30 DAY) AS login_days_prev_30,
    SUM(a.usage_minutes) FILTER (WHERE a.activity_date >= sd.scoring_date - INTERVAL 30 DAY) AS usage_minutes_30,
    SUM(a.usage_minutes) FILTER (WHERE a.activity_date <  sd.scoring_date - INTERVAL 30 DAY) AS usage_minutes_prev_30,
    SUM(a.active_users)  FILTER (WHERE a.activity_date >= sd.scoring_date - INTERVAL 30 DAY) AS active_users_30,
    MAX(a.activity_date)                                                         AS last_active
FROM activity_daily AS a
JOIN scoring_dates AS sd
  ON a.activity_date <  sd.scoring_date
 AND a.activity_date >= sd.scoring_date - INTERVAL 60 DAY
GROUP BY sd.scoring_date, a.account_id;

CREATE OR REPLACE TABLE feat_activity AS
SELECT
    p.scoring_date,
    p.account_id,
    COALESCE(x.login_days_7, 0)          AS login_days_7,
    COALESCE(x.login_days_30, 0)         AS login_days_30,
    COALESCE(x.login_days_prev_30, 0)    AS login_days_prev_30,
    COALESCE(x.usage_minutes_30, 0)      AS usage_minutes_30,
    COALESCE(x.usage_minutes_prev_30, 0) AS usage_minutes_prev_30,
    COALESCE(x.active_users_30, 0) / 30.0 AS avg_active_users_30,
    COALESCE(DATE_DIFF('day', x.last_active, p.scoring_date), 61) AS days_since_last_active
FROM population AS p
LEFT JOIN activity_by_monday AS x USING (scoring_date, account_id);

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

-- 4) Billing friction: failed charges recorded before the scoring date (same scaling pattern).
CREATE OR REPLACE TABLE failures_by_monday AS
SELECT
    sd.scoring_date,
    pay.account_id,
    COUNT(pay.payment_id) FILTER (WHERE pay.attempted_at >= sd.scoring_date - INTERVAL 30 DAY) AS failures_30d,
    COUNT(pay.payment_id)                                                                      AS failures_90d
FROM payments AS pay
JOIN scoring_dates AS sd
  ON pay.attempted_at <  sd.scoring_date
 AND pay.attempted_at >= sd.scoring_date - INTERVAL 90 DAY
WHERE pay.status = 'failed'
GROUP BY sd.scoring_date, pay.account_id;

CREATE OR REPLACE TABLE feat_payments AS
SELECT
    p.scoring_date,
    p.account_id,
    COALESCE(f.failures_30d, 0) AS payment_failures_30d,
    COALESCE(f.failures_90d, 0) AS payment_failures_90d
FROM population AS p
LEFT JOIN failures_by_monday AS f USING (scoring_date, account_id);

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
