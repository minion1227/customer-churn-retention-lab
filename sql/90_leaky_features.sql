-- DELIBERATELY LEAKY features, used ONLY by the leakage audit (churnlab.evaluation.leakage).
-- Each one uses information that did not exist at the scoring date. The audit shows how
-- they inflate offline metrics and the tests assert none reach the production feature set.
CREATE OR REPLACE TABLE leaky_features AS
SELECT
    p.scoring_date,
    p.account_id,
    -- (a) Cancellation reason is typed in by CS after the account closes.
    CAST(s.cancellation_reason IS NOT NULL AS INTEGER)            AS leak_has_cancellation_reason,
    -- (b) Ticket counts with no time filter include tickets filed AFTER scoring.
    (SELECT COUNT(*) FROM tickets t WHERE t.account_id = p.account_id) AS leak_tickets_all_time,
    -- (c) CSAT surveys are answered after resolution, often after the scoring date.
    (SELECT AVG(t.csat_score) FROM tickets t
      WHERE t.account_id = p.account_id
        AND t.created_at >= p.scoring_date - INTERVAL 30 DAY)    AS leak_avg_csat_next
FROM population AS p
JOIN subscriptions AS s USING (account_id);
