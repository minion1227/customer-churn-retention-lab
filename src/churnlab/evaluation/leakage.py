"""Leakage audit.

1. Point-in-time recomputation: rebuild features for a scoring date from a copy of the world
   in which every event on or after that date has been deleted (and every later-filled field
   blanked). The features must be identical. This is the strongest single leakage test.
2. Split-gap check: each evaluation block starts after the previous block's last label closes.
3. Single-feature screen: any feature that alone separates churners almost perfectly is suspect.
4. Leaky-feature demonstration: add three realistic leaks and show how they inflate metrics.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from churnlab.config import Config
from churnlab.features.build import (
    PIPELINE,
    connect,
    extra_sql,
    extra_tables,
    run_sql_file,
    sql_params,
)

FEATURE_ONLY = [f for f in PIPELINE if "labels" not in f]


def truncate_world(tables: dict[str, pd.DataFrame], t: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """What the warehouse would have contained at Monday 00:00 on t."""
    t = pd.Timestamp(t)
    out = {k: v.copy() for k, v in tables.items()}
    out["accounts"] = out["accounts"][out["accounts"]["signup_date"] < t]
    ph = out["plan_history"]
    ph = ph[ph["effective_from"] < t].copy()
    ph.loc[ph["effective_to"] >= t, "effective_to"] = pd.NaT
    out["plan_history"] = ph
    s = out["subscriptions"]
    s = s[s["start_date"] < t].copy()
    for col in ("end_date", "reason_recorded_at"):
        s.loc[s[col] >= t, col] = pd.NaT
    s.loc[s["end_date"].isna(), "churn_type"] = None
    s.loc[s["reason_recorded_at"].isna(), "cancellation_reason"] = None
    s.loc[s["cancel_requested_at"] >= t, "cancel_requested_at"] = pd.NaT
    out["subscriptions"] = s
    out["billing_periods"] = out["billing_periods"][out["billing_periods"]["period_start"] < t]
    out["payments"] = out["payments"][out["payments"]["attempted_at"] < t]
    out["activity_daily"] = out["activity_daily"][out["activity_daily"]["activity_date"] < t]
    tk = out["tickets"]
    tk = tk[tk["created_at"] < t].copy()
    later = tk["resolved_at"] >= t
    tk.loc[later, "resolved_at"] = pd.NaT
    tk.loc[later, "csat_score"] = np.nan
    out["tickets"] = tk
    for name, frame in out.items():  # dataset-specific event tables carry their own event_date
        if "event_date" in frame.columns:
            out[name] = frame[frame["event_date"] < t]
    return out


def features_for_date(
    cfg: Config, tables: dict[str, pd.DataFrame], t: pd.Timestamp
) -> pd.DataFrame:
    con = connect(None, tables, extra=extra_tables(cfg))
    params = sql_params(cfg)
    params["first_monday"] = params["last_monday"] = pd.Timestamp(t).date().isoformat()
    for name in FEATURE_ONLY + extra_sql(cfg):
        run_sql_file(con, name, params)
    return con.execute("SELECT * FROM features ORDER BY account_id").df()


def point_in_time_check(cfg: Config, tables: dict[str, pd.DataFrame], dates) -> pd.DataFrame:
    rows = []
    for t in dates:
        full = features_for_date(cfg, tables, t)
        trunc = features_for_date(cfg, truncate_world(tables, t), t)
        same_pop = full["account_id"].tolist() == trunc["account_id"].tolist()
        mismatched = []
        if same_pop:
            for c in full.columns:
                a, b = full[c], trunc[c]
                if not (
                    a.equals(b)
                    or np.allclose(
                        pd.to_numeric(a, errors="coerce").fillna(-9e9),
                        pd.to_numeric(b, errors="coerce").fillna(-9e9),
                    )
                    if a.dtype.kind in "fiub"
                    else a.astype(str).equals(b.astype(str))
                ):
                    mismatched.append(c)
        rows.append(
            {
                "scoring_date": pd.Timestamp(t).date(),
                "accounts": len(full),
                "same_population": same_pop,
                "mismatched_features": ", ".join(mismatched) or "none",
                "passed": same_pop and not mismatched,
            }
        )
    return pd.DataFrame(rows)


def split_gap_check(cfg: Config) -> pd.DataFrame:
    cal, h = cfg.calendar, cfg.calendar.horizon_days
    pairs = [("train", "val"), ("val", "test"), ("test", "experiment")]
    rows = []
    for a, b in pairs:
        last_a, first_b = cal.block(a)[-1], cal.block(b)[0]
        label_closes = last_a + timedelta(days=h)
        rows.append(
            {
                "earlier_block": a,
                "later_block": b,
                "last_monday_earlier": last_a,
                "its_label_window_closes": label_closes,
                "first_monday_later": first_b,
                "gap_days": (first_b - last_a).days,
                "passed": first_b > label_closes,
            }
        )
    return pd.DataFrame(rows)


def single_feature_screen(
    df: pd.DataFrame, features: list[str], target: str = "churn_30d", threshold: float = 0.90
) -> pd.DataFrame:
    rows = []
    for f in features:
        x = pd.to_numeric(df[f], errors="coerce").fillna(0)
        if x.nunique() < 2:
            continue
        auc = roc_auc_score(df[target], x)
        auc = max(auc, 1 - auc)
        rows.append({"feature": f, "single_feature_auc": auc, "suspicious": auc >= threshold})
    return pd.DataFrame(rows).sort_values("single_feature_auc", ascending=False)


def leaky_demo(cfg: Config, raw_dir, snap: pd.DataFrame, k: int) -> pd.DataFrame:
    """Train the same XGBoost on honest vs honest+leaky features; compare test precision@k."""
    from sklearn.pipeline import Pipeline
    from xgboost import XGBClassifier

    from churnlab.evaluation.metrics import summarize, weekly_metrics
    from churnlab.models.features import CATEGORICAL, FEATURES, NUMERIC, add_derived
    from churnlab.models.features import tree_preprocessor as _tp

    con = connect(raw_dir)
    params = sql_params(cfg)
    for name in PIPELINE:
        run_sql_file(con, name, params)
    run_sql_file(con, "90_leaky_features.sql", params)
    leaky = con.execute("SELECT * FROM leaky_features").df()
    leaky["scoring_date"] = pd.to_datetime(leaky["scoring_date"])
    d = add_derived(snap[snap["label_complete"]]).merge(
        leaky, on=["scoring_date", "account_id"], how="left"
    )
    d["leak_avg_csat_next"] = d["leak_avg_csat_next"].fillna(0)
    leak_cols = ["leak_has_cancellation_reason", "leak_tickets_all_time", "leak_avg_csat_next"]
    train = d[d["block"].isin(["train", "val"])]
    test = d[d["block"] == "test"]
    rows = []
    for label, extra in [("honest features", []), ("honest + leaky features", leak_cols)]:
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder

        prep = (
            _tp()
            if not extra
            else ColumnTransformer(
                [
                    ("num", "passthrough", NUMERIC + extra),
                    (
                        "cat",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        CATEGORICAL,
                    ),
                ]
            )
        )
        pipe = Pipeline(
            [
                ("prep", prep),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=5,
                        learning_rate=0.05,
                        tree_method="hist",
                        n_jobs=-1,
                        random_state=0,
                    ),
                ),
            ]
        )
        cols = FEATURES + extra
        pipe.fit(train[cols], train["churn_30d"])
        t = test[["scoring_date", "account_id", "churn_30d"]].copy()
        t["score"] = pipe.predict_proba(test[cols])[:, 1]
        s = summarize(weekly_metrics(t, "score", k))
        rows.append(
            {
                "feature_set": label,
                "test_precision_at_k": s["precision_at_k"],
                "test_recall_at_k": s["recall_at_k"],
                "test_pr_auc": s["pr_auc"],
                "test_roc_auc": s["roc_auc"],
            }
        )
    screen = single_feature_screen(train, leak_cols)
    return pd.DataFrame(rows), screen
