-- Who is eligible to be scored on each Monday?
--   * subscribed before the scoring date
--   * had not churned before the scoring date (end_date on or after it). An end on the
--     scoring day itself (e.g. the last dunning retry fails that day) is not yet known at 00:00.
--   * has NOT already requested cancellation before the scoring date. A pending
--     cancellation is known at scoring time and its end date is effectively the label,
--     so including those accounts would let "days until renewal" leak the outcome.
--     They are routed to a separate save-desk process instead of the model.
CREATE OR REPLACE TABLE population AS
SELECT sd.scoring_date, s.account_id
FROM scoring_dates AS sd
JOIN subscriptions AS s
  ON s.start_date < sd.scoring_date
 AND (s.end_date IS NULL OR s.end_date >= sd.scoring_date)   -- not ended before t
 AND (s.cancel_requested_at IS NULL OR s.cancel_requested_at >= sd.scoring_date);
