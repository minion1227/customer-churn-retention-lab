-- KKBox-only features from member_events (auto-renew and cancellation), added to the shared
-- feature table after sql/04_features.sql. Same rule as every feature: events strictly before the
-- scoring Monday. Run only when a config lists this file under scoring.extra_sql.
--   auto_renew_on  : auto-renew flag of the latest paid transaction before the Monday
--   pending_cancel : the member's latest transaction day before the Monday was a cancellation with
--                    no new payment, i.e. they have already said they are leaving. Used as an
--                    eligibility filter (scoring.exclude_pending_cancel), not as a feature.
CREATE OR REPLACE TABLE feat_member_flags AS
WITH last_event AS (
    SELECT f.scoring_date, f.account_id, e.cancelled, e.renewed
    FROM features f
    ASOF LEFT JOIN member_events e
      ON e.account_id = f.account_id AND f.scoring_date > e.event_date
),
last_paid AS (
    SELECT f.scoring_date, f.account_id, e.auto_renew
    FROM features f
    ASOF LEFT JOIN (SELECT account_id, event_date, auto_renew FROM member_events WHERE renewed = 1) e
      ON e.account_id = f.account_id AND f.scoring_date > e.event_date
)
SELECT le.scoring_date, le.account_id,
       COALESCE(lp.auto_renew, 0)                                        AS auto_renew_on,
       CAST(COALESCE(le.cancelled = 1 AND le.renewed = 0, FALSE) AS INTEGER) AS pending_cancel
FROM last_event le JOIN last_paid lp USING (scoring_date, account_id);

CREATE OR REPLACE TABLE features AS
SELECT f.*, m.auto_renew_on, m.pending_cancel
FROM features f JOIN feat_member_flags m USING (scoring_date, account_id);
