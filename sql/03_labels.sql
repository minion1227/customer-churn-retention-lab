-- Label: the paid subscription ends within [scoring_date, scoring_date + horizon), i.e. on one
-- of the 30 days starting with the scoring Monday.
-- Churn date = end of the paid period (paid-through date), not the cancel click.
-- Labels live in their own table; feature SQL never reads it.
CREATE OR REPLACE TABLE labels AS
SELECT
    p.scoring_date,
    p.account_id,
    CASE WHEN s.end_date >= p.scoring_date
          AND s.end_date <  p.scoring_date + INTERVAL {horizon_days} DAY
         THEN 1 ELSE 0 END                                       AS churn_30d,
    CASE WHEN s.end_date >= p.scoring_date
          AND s.end_date <  p.scoring_date + INTERVAL {horizon_days} DAY
         THEN s.churn_type END                                   AS churn_type,
    -- A label is final only once its whole window is inside the data.
    -- (with a renewal grace period G the label is final only at t + horizon + G)
    (p.scoring_date + INTERVAL {label_lag_days} DAY) <= DATE '{data_end}' AS label_complete
FROM population AS p
JOIN subscriptions AS s USING (account_id);
