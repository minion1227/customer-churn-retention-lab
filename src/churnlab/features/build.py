"""Run the numbered SQL files in DuckDB to build weekly (account, scoring_date) snapshots."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from churnlab.config import PROJECT_ROOT, Config

SQL_DIR = PROJECT_ROOT / "sql"
SOURCE_TABLES = [
    "accounts",
    "plan_history",
    "subscriptions",
    "billing_periods",
    "payments",
    "activity_daily",
    "tickets",
]
PIPELINE = ["01_scoring_dates.sql", "02_population.sql", "03_labels.sql", "04_features.sql"]


def connect(
    raw_dir: Path, tables: dict[str, pd.DataFrame] | None = None
) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with one view per source table (from parquet or given DataFrames)."""
    con = duckdb.connect()
    for name in SOURCE_TABLES:
        if tables is not None:
            con.register(f"_{name}_df", tables[name])
            con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM _{name}_df")
        else:
            path = (Path(raw_dir) / f"{name}.parquet").as_posix()
            con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
    return con


def sql_params(cfg: Config) -> dict[str, str]:
    cal = cfg.calendar
    return {
        "first_monday": cal.first_monday.isoformat(),
        "last_monday": cal.exp_end.isoformat(),
        "horizon_days": str(cfg.horizon),
        "label_lag_days": str(cal.horizon_days),  # horizon + grace
        "data_end": cal.data_end.isoformat(),
    }


def run_sql_file(con: duckdb.DuckDBPyConnection, name: str, params: dict[str, str]) -> None:
    sql = (SQL_DIR / name).read_text(encoding="utf-8")
    for k, v in params.items():
        sql = sql.replace("{" + k + "}", v)
    con.execute(sql)


def build_snapshots(
    cfg: Config, con: duckdb.DuckDBPyConnection, with_leaky: bool = False
) -> pd.DataFrame:
    params = sql_params(cfg)
    for name in PIPELINE:
        run_sql_file(con, name, params)
    if with_leaky:
        run_sql_file(con, "90_leaky_features.sql", params)
    snap = con.execute("""
        SELECT f.*, l.churn_30d, l.churn_type, l.label_complete
        FROM features f JOIN labels l USING (scoring_date, account_id)
        ORDER BY scoring_date, account_id
    """).df()
    snap["scoring_date"] = pd.to_datetime(snap["scoring_date"])
    cal = cfg.calendar
    snap["block"] = snap["scoring_date"].dt.date.map(cal.assign_block)
    return snap


def build_from_parquet(cfg: Config, raw_dir: Path | None = None) -> pd.DataFrame:
    con = connect(raw_dir or cfg.path_of("raw_dir"))
    return build_snapshots(cfg, con)
