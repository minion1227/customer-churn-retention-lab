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


def extra_tables(cfg: Config) -> list[str]:
    """Dataset-specific source tables (config `scoring.extra_tables`, e.g. KKBox's member_events)."""
    return list(cfg["scoring"].get("extra_tables", []) or [])


def extra_sql(cfg: Config) -> list[str]:
    """Dataset-specific feature SQL run after the shared pipeline (config `scoring.extra_sql`)."""
    return list(cfg["scoring"].get("extra_sql", []) or [])


def connect(
    raw_dir: Path, tables: dict[str, pd.DataFrame] | None = None, extra: list[str] | None = None
) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with one view per source table (from parquet or given DataFrames)."""
    con = duckdb.connect()
    for name in SOURCE_TABLES + list(extra or []):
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
    for name in PIPELINE + extra_sql(cfg):
        run_sql_file(con, name, params)
    if with_leaky:
        run_sql_file(con, "90_leaky_features.sql", params)
    snap = con.execute("""
        SELECT f.*, l.churn_30d, l.churn_type, l.label_complete
        FROM features f JOIN labels l USING (scoring_date, account_id)
        ORDER BY scoring_date, account_id
    """).df()
    snap["scoring_date"] = pd.to_datetime(snap["scoring_date"])
    if cfg["scoring"].get("exclude_lapsed", False):
        # KKBox: a member whose paid period has already ended is in the renewal grace window. The
        # population keeps them only if they later renew (a churner's end date is already past),
        # so keeping them would select on the future. Score only members paid through the Monday.
        done = snap[snap["label_complete"]]
        rate = lambda d: float(d["churn_30d"].mean()) if len(d) else None  # noqa: E731
        lapsed = done[done["in_dunning"] == 1]
        before = lapsed[lapsed["days_until_renewal"] < 0]  # kept only if they renew: the leak
        excluded = {
            "rows": int(len(lapsed)),
            "rows_ended_before_monday": int(len(before)),
            "churn_rate_ended_before_monday": rate(before),
            "rows_ending_on_monday": int(len(lapsed) - len(before)),
            "churn_rate_ending_on_monday": rate(lapsed[lapsed["days_until_renewal"] >= 0]),
            "churn_rate_paid_through": rate(done[done["in_dunning"] == 0]),
        }
        snap = snap[snap["in_dunning"] == 0].reset_index(drop=True)
        snap.attrs["lapsed_excluded"] = excluded
    if cfg["scoring"].get("exclude_pending_cancel", False):
        # A cancellation recorded before the Monday is already known: route it to a save desk, not
        # the model (the synthetic world's population rule does the same with cancel_requested_at).
        done = snap[snap["label_complete"]]
        pend = done[done["pending_cancel"] == 1]
        snap.attrs["pending_cancel_excluded"] = {
            "rows": int(len(pend)),
            "churn_rate": float(pend["churn_30d"].mean()) if len(pend) else None,
            "churn_rate_kept": float(done.loc[done["pending_cancel"] == 0, "churn_30d"].mean()),
        }
        snap = snap[snap["pending_cancel"] == 0].reset_index(drop=True)
    cal = cfg.calendar
    snap["block"] = snap["scoring_date"].dt.date.map(cal.assign_block)
    return snap


def build_from_parquet(cfg: Config, raw_dir: Path | None = None) -> pd.DataFrame:
    con = connect(raw_dir or cfg.path_of("raw_dir"), extra=extra_tables(cfg))
    return build_snapshots(cfg, con)
