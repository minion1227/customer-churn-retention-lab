-- One row per scoring Monday. Scores are produced at Monday 00:00, so every feature
-- must use events strictly BEFORE scoring_date.
CREATE OR REPLACE TABLE scoring_dates AS
SELECT CAST(d AS DATE) AS scoring_date
FROM range(DATE '{first_monday}', DATE '{last_monday}' + INTERVAL 1 DAY, INTERVAL 7 DAY) AS t(d);
