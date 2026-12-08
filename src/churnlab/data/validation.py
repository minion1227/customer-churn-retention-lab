"""Data contracts (pandera) for the snapshot table: fail fast if the pipeline breaks an invariant."""

from __future__ import annotations

import warnings

import pandas as pd

# pandera probes the optional pyspark extra on import; pyspark warns about pandas 3 even though
# only the pandas backend is used here.
warnings.filterwarnings(
    "ignore", message="PySpark does not yet fully support", category=FutureWarning
)

import pandera.pandas as pa  # noqa: E402
from pandera.pandas import Check, Column, DataFrameSchema  # noqa: E402

nonneg_int = Column(int, Check.ge(0), coerce=True)

SNAPSHOT_SCHEMA = DataFrameSchema(
    {
        "scoring_date": Column(
            "datetime64[ns]",
            Check(lambda s: (s.dt.dayofweek == 0).all(), error="scoring dates must be Mondays"),
        ),
        "account_id": Column(int, coerce=True),
        "login_days_7": Column(int, [Check.ge(0), Check.le(7)], coerce=True),
        "login_days_30": Column(int, [Check.ge(0), Check.le(30)], coerce=True),
        "usage_minutes_30": nonneg_int,
        "usage_minutes_prev_30": nonneg_int,
        "usage_change_pct": Column(float, Check.ge(-1.0), nullable=True, coerce=True),
        "tenure_days": Column(int, Check.gt(0), coerce=True),
        "open_tickets": nonneg_int,
        "tickets_30d": nonneg_int,
        "payment_failures_30d": nonneg_int,
        "payment_failures_90d": nonneg_int,
        "in_dunning": Column(int, Check.isin([0, 1]), nullable=True, coerce=True),
        "plan": Column(str, nullable=False),
        "churn_30d": Column(int, Check.isin([0, 1]), coerce=True),
        "label_complete": Column(bool),
    },
    checks=[
        Check(
            lambda df: ~df.duplicated(["scoring_date", "account_id"]).any(),
            error="one row per account per Monday",
        ),
        Check(
            lambda df: (df["payment_failures_30d"] <= df["payment_failures_90d"]).all(),
            error="30-day failures cannot exceed 90-day failures",
        ),
        Check(
            lambda df: (df["login_days_7"] <= df["login_days_30"]).all(),
            error="7-day logins cannot exceed 30-day logins",
        ),
    ],
    strict=False,
)


def validate_snapshots(df: pd.DataFrame) -> pd.DataFrame:
    try:
        return SNAPSHOT_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as e:  # pragma: no cover - surfaced to the user
        print(e.failure_cases.head(20))
        raise
