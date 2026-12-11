"""Adapter: KKBox WSDM Cup 2018 files -> the project's warehouse schema (parquet).

Download from Kaggle (you must accept the competition rules; the data may not be redistributed,
so it is never committed):

    kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw/kkbox
    # unzip / un-7z so data/raw/kkbox contains transactions*.csv, members*.csv, user_logs*.csv
    python -m churnlab.data.kkbox --kk-dir data/raw/kkbox
    # or, after spark/kkbox_daily_activity.py --out data/raw/kkbox_spark:
    python -m churnlab.data.kkbox --kk-dir data/raw/kkbox --spark-dir data/raw/kkbox_spark
    CHURNLAB_CONFIG=configs/kkbox.yaml churnlab snapshots
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from churnlab.config import PROJECT_ROOT, load_config

TABLES = [
    "accounts",
    "plan_history",
    "subscriptions",
    "billing_periods",
    "payments",
    "activity_daily",
    "tickets",
    "member_events",  # KKBox-only (auto-renew / cancellation), read via scoring.extra_tables
]


ACTIVITY_FROM_CSV = """
    SELECT msno,
           strptime(CAST(date AS VARCHAR), '%Y%m%d')::DATE AS activity_date,
           SUM(num_unq)                                    AS sessions,
           ROUND(SUM(secs) / 60.0)                         AS usage_minutes
    FROM (
        -- total_secs has corrupt rows (negative, or more than a day in one day): clamp each row
        -- to what is physically possible before summing
        SELECT msno, date, num_unq, LEAST(GREATEST(total_secs, 0), 86400) AS secs
        FROM read_csv_auto('{kk_dir}/user_logs*.csv', union_by_name = true)
        WHERE msno IN (SELECT msno FROM kk_ids)
    )
    GROUP BY 1, 2
    HAVING ROUND(SUM(secs) / 60.0) > 0"""

ACTIVITY_FROM_SPARK = """
    SELECT msno, CAST(activity_date AS DATE) AS activity_date, sessions, usage_minutes
    FROM read_parquet('{spark_dir}/activity_daily/*/*.parquet', hive_partitioning = true)"""


def sample_cut(frac: float) -> str:
    """Upper bound on the first 4 hex digits of the member hash for a `frac` sample ("g" = keep all)."""
    if not 0 < frac <= 1:
        raise ValueError("sample fraction must be in (0, 1]")
    return "g" if frac >= 1 else f"{round(frac * 65536):04x}"  # "g" sorts after every hex digit


def convert(
    kk_dir: Path,
    out_dir: Path,
    data_end: str,
    spark_dir: Path | None = None,
    sample_frac: float = 1.0,
    sample_salt: str = "kkbox",
    require_member_record: bool = False,
) -> None:
    """Map KKBox CSVs onto the project schema. With `spark_dir`, daily activity comes from the
    PySpark pre-aggregation instead of scanning the raw listening logs. `sample_frac` keeps a fixed,
    label-blind share of members chosen by a salted hash of their id (reproducible from the salt).

    `require_member_record` keeps only members listed in members*.csv. On KKBox that file and the
    listening logs cover the same members, and that subset leans toward members still present in
    2017: a member outside it has no listening rows at all, so "no listening" would partly mean
    "left early" (docs/real_data_validation.md, amendment 10)."""
    sql = (PROJECT_ROOT / "sql" / "kkbox" / "to_schema.sql").read_text(encoding="utf-8")
    source = ACTIVITY_FROM_SPARK if spark_dir else ACTIVITY_FROM_CSV
    sql = sql.replace("{activity_source}", source)
    sql = sql.replace("{kk_dir}", Path(kk_dir).as_posix()).replace("{data_end}", data_end)
    sql = sql.replace("{sample_salt}", sample_salt.replace("'", "''"))
    sql = sql.replace("{sample_cut}", sample_cut(sample_frac))
    member_filter = (
        "  AND msno IN (SELECT msno FROM read_csv_auto('{kk_dir}/members*.csv', union_by_name = true))"
        if require_member_record
        else ""
    )
    sql = sql.replace("{member_filter}", member_filter.replace("{kk_dir}", Path(kk_dir).as_posix()))
    if spark_dir:
        sql = sql.replace("{spark_dir}", Path(spark_dir).as_posix())
    con = duckdb.connect()
    con.execute(sql)
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        con.execute(f"COPY {t} TO '{(out_dir / f'{t}.parquet').as_posix()}' (FORMAT parquet)")
        n = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"  {t:16s} {n:>12,} rows")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kk-dir", default="data/raw/kkbox")
    ap.add_argument("--spark-dir", default=None, help="output of spark/kkbox_daily_activity.py")
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "kkbox.yaml"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    kk = cfg.raw.get("kkbox", {})
    convert(
        Path(a.kk_dir),
        cfg.path_of("raw_dir"),
        cfg.calendar.data_end.isoformat(),
        Path(a.spark_dir) if a.spark_dir else None,
        float(kk.get("sample_frac", 1.0)),
        str(kk.get("sample_salt", "kkbox")),
        bool(kk.get("require_member_record", False)),
    )


if __name__ == "__main__":
    main()
