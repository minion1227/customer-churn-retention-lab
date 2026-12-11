"""Feature lists and model-ready matrices built from the snapshot table."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

COUNT_FEATURES = [
    "login_days_7",
    "login_days_30",
    "login_days_prev_30",
    "usage_minutes_30",
    "usage_minutes_prev_30",
    "avg_active_users_30",
    "days_since_last_active",
    "mrr",
    "seats",
    "tenure_days",
    "open_tickets",
    "open_high_priority",
    "tickets_30d",
    "billing_tickets_30d",
    "tickets_90d",
    "payment_failures_30d",
    "payment_failures_90d",
]
OTHER_NUMERIC = [
    "usage_change",
    "usage_change_missing",
    "seat_utilization",
    "days_until_renewal",
    "in_dunning",
    "month_sin",
    "month_cos",
]
NUMERIC = COUNT_FEATURES + OTHER_NUMERIC
CATEGORICAL = ["plan", "billing_cycle", "industry", "company_size", "acquisition_channel", "region"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churn_30d"
ID_COLS = ["scoring_date", "account_id"]


def use_extra_features(names: list[str] | None) -> None:
    """Add dataset-specific numeric features (config `models.extra_numeric`, e.g. KKBox's auto-renew
    flag). The shared lists are extended in place, so every module that imported them, and every
    preprocessor built afterwards, sees the same columns. Nothing is configured for the synthetic world,
    so its feature set never changes. Idempotent."""
    for name in names or []:
        if name not in OTHER_NUMERIC:
            OTHER_NUMERIC.append(name)
            NUMERIC.append(name)
            FEATURES.insert(len(NUMERIC) - 1, name)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["usage_change_missing"] = out["usage_change_pct"].isna().astype(int)
    out["usage_change"] = out["usage_change_pct"].clip(-1, 3).fillna(0.0)
    out["seat_utilization"] = out["seat_utilization"].fillna(0.0).clip(0, 1.5)
    out["days_until_renewal"] = out["days_until_renewal"].fillna(0).clip(-30, 365)
    m = out["scoring_month"].astype(float)
    out["month_sin"] = np.sin(2 * np.pi * m / 12)
    out["month_cos"] = np.cos(2 * np.pi * m / 12)
    for c in CATEGORICAL:
        out[c] = out[c].astype(str)
    return out


def linear_preprocessor() -> ColumnTransformer:
    """Log-transform counts, scale everything, one-hot categoricals (for LR / MLP)."""
    counts = Pipeline(
        [
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("counts", counts, COUNT_FEATURES),
            ("num", StandardScaler(), OTHER_NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def tree_preprocessor() -> ColumnTransformer:
    """Trees need no scaling; one-hot categoricals so every model sees the same inputs."""
    return ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )
