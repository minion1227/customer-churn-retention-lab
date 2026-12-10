"""PySpark scale-out path for the KKBox listening logs (~392M rows, ~30 GB of CSV).

DuckDB handles the synthetic world and the transaction tables comfortably on a laptop. The raw
KKBox `user_logs` are the one input where a distributed engine earns its place (or Databricks, where
this file runs unchanged as a job). This job:

  1. reads user_logs*.csv,
  2. aggregates to one row per (msno, date) -> the project's `activity_daily` shape,
  3. computes the same point-in-time weekly activity features as sql/04_features.sql with
     window functions (strictly BEFORE each scoring Monday),
  4. writes partitioned parquet that the DuckDB pipeline reads instead of the raw CSVs.

    spark-submit spark/kkbox_daily_activity.py --logs data/raw/kkbox --out data/raw/kkbox_spark \
        --first-monday 2015-03-02 --last-monday 2017-01-30
"""

from __future__ import annotations

import argparse

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--first-monday", required=True)
    ap.add_argument("--last-monday", required=True)
    a = ap.parse_args()

    spark = (
        SparkSession.builder.appName("kkbox-daily-activity")
        .config("spark.sql.shuffle.partitions", "200")
        .getOrCreate()
    )

    logs = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(f"{a.logs}/user_logs*.csv")
    )
    daily = (
        logs.withColumn("activity_date", F.to_date(F.col("date").cast("string"), "yyyyMMdd"))
        # corrupt rows (negative, or more than a day in one day): clamp, as the DuckDB adapter does
        .withColumn("secs", F.least(F.greatest(F.col("total_secs"), F.lit(0.0)), F.lit(86400.0)))
        .groupBy("msno", "activity_date")
        .agg(
            F.sum("num_unq").alias("sessions"),
            F.round(F.sum("secs") / 60).cast("int").alias("usage_minutes"),
        )
        .where(F.col("usage_minutes") > 0)
        .withColumn("active_users", F.lit(1))
    )
    daily.write.mode("overwrite").partitionBy("activity_date").parquet(f"{a.out}/activity_daily")

    # Weekly point-in-time features: join each scoring Monday to the 60 days BEFORE it.
    mondays = spark.sql(f"""SELECT explode(sequence(to_date('{a.first_monday}'), to_date('{a.last_monday}'),
                                                    interval 7 days)) AS scoring_date""")
    users = daily.select("msno").distinct()
    spine = users.crossJoin(F.broadcast(mondays))
    joined = spine.join(
        daily,
        (spine.msno == daily.msno)
        & (daily.activity_date < spine.scoring_date)
        & (daily.activity_date >= F.date_sub(spine.scoring_date, 60)),
        "left",
    ).drop(daily.msno)
    d = F.datediff(F.col("scoring_date"), F.col("activity_date"))
    feats = joined.groupBy("msno", "scoring_date").agg(
        F.count(F.when(d <= 7, 1)).alias("login_days_7"),
        F.count(F.when(d <= 30, 1)).alias("login_days_30"),
        F.coalesce(F.sum(F.when(d <= 30, F.col("usage_minutes"))), F.lit(0)).alias(
            "usage_minutes_30"
        ),
        F.coalesce(F.sum(F.when(d > 30, F.col("usage_minutes"))), F.lit(0)).alias(
            "usage_minutes_prev_30"
        ),
        F.coalesce(F.min(d), F.lit(61)).alias("days_since_last_active"),
    )
    feats.write.mode("overwrite").partitionBy("scoring_date").parquet(
        f"{a.out}/weekly_activity_features"
    )
    spark.stop()


if __name__ == "__main__":
    main()
