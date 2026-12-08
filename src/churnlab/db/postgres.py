"""Load the warehouse tables, weekly lists and experiment assignments into PostgreSQL.

In the docker-compose stack Postgres plays the company's operational database: the Airflow DAG
writes each Monday's list there and the CRM / API read from it. DuckDB remains the analytics
engine for the snapshot SQL (it reads the same tables as parquet).

    DATABASE_URL=postgresql+psycopg://churn:churn@localhost:5432/churnlab churnlab load-postgres
"""

from __future__ import annotations

import os

import pandas as pd

from churnlab.config import Config
from churnlab.features.build import SOURCE_TABLES

DDL = """
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS retention;
CREATE TABLE IF NOT EXISTS retention.weekly_lists (
    scoring_date      DATE        NOT NULL,
    rank              INTEGER     NOT NULL,
    account_id        BIGINT      NOT NULL,
    churn_probability DOUBLE PRECISION NOT NULL,
    reasons           TEXT,
    PRIMARY KEY (scoring_date, rank)
);
CREATE TABLE IF NOT EXISTS retention.experiment_assignments (
    account_id    BIGINT PRIMARY KEY,           -- one row per account: assignment is sticky
    arm           TEXT   NOT NULL CHECK (arm IN ('treatment', 'control')),
    assigned_week DATE   NOT NULL,
    risk_score    DOUBLE PRECISION,
    pool_rank     INTEGER
);
"""


def engine(url: str | None = None):
    from sqlalchemy import create_engine

    url = url or os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit(
            "Set DATABASE_URL, e.g. postgresql+psycopg://churn:churn@localhost:5432/churnlab"
        )
    return create_engine(url)


def load_all(cfg: Config, url: str | None = None, chunksize: int = 50_000) -> None:
    from sqlalchemy import text

    from churnlab.pipeline import Paths

    p = Paths(cfg)
    eng = engine(url)
    with eng.begin() as con:
        for stmt in DDL.strip().split(";"):
            if stmt.strip():
                con.execute(text(stmt))
    for t in SOURCE_TABLES:
        df = pd.read_parquet(p.raw / f"{t}.parquet")
        df.to_sql(
            t,
            eng,
            schema="raw",
            if_exists="replace",
            index=False,
            chunksize=chunksize,
            method="multi",
        )
        print(f"raw.{t}: {len(df):,} rows")
    lists = sorted((p.reports / "lists").glob("top*.csv"))
    if lists:
        wl = pd.concat([pd.read_csv(f) for f in lists])[
            ["scoring_date", "rank", "account_id", "churn_probability", "reasons"]
        ]
        upsert_weekly_list(eng, wl)
    a_path = p.artifacts / "experiment" / "assignments.parquet"
    if a_path.exists():
        a = pd.read_parquet(a_path)[
            ["account_id", "arm", "assigned_week", "risk_score", "pool_rank"]
        ]
        with eng.begin() as con:
            con.execute(text("TRUNCATE retention.experiment_assignments"))
        a.to_sql("experiment_assignments", eng, schema="retention", if_exists="append", index=False)
        print(f"retention.experiment_assignments: {len(a):,} rows")


def upsert_weekly_list(eng, wl: pd.DataFrame) -> None:
    from sqlalchemy import text

    with eng.begin() as con:
        for week in wl["scoring_date"].unique():
            con.execute(
                text("DELETE FROM retention.weekly_lists WHERE scoring_date = :d"), {"d": str(week)}
            )
    wl.to_sql("weekly_lists", eng, schema="retention", if_exists="append", index=False)
    print(f"retention.weekly_lists: {len(wl):,} rows")
