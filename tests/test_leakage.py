"""Leakage guards: point-in-time recomputation, split gaps, and the production feature list."""

from __future__ import annotations

import pandas as pd

from churnlab.evaluation.leakage import point_in_time_check, split_gap_check, truncate_world
from churnlab.models.features import FEATURES

LEAKY_COLUMNS = {
    "cancellation_reason",
    "reason_recorded_at",
    "csat_score",
    "churn_type",
    "end_date",
    "leak_has_cancellation_reason",
    "leak_tickets_all_time",
    "leak_avg_csat_next",
}


def test_features_unchanged_when_future_is_deleted(sample_cfg, sample_world):
    tables = {k: v for k, v in sample_world.items() if k != "truth_churn"}
    cal = sample_cfg.calendar
    dates = [cal.block("train")[10], cal.block("val")[0], cal.block("test")[-1]]
    res = point_in_time_check(sample_cfg, tables, dates)
    assert res["passed"].all(), res.to_string()


def test_tiny_world_point_in_time(cfg, tiny_world):
    res = point_in_time_check(cfg, tiny_world, [pd.Timestamp("2024-03-04")])
    assert res["passed"].all(), res.to_string()


def test_truncation_removes_future(tiny_world):
    t = pd.Timestamp("2024-03-04")
    w = truncate_world(tiny_world, t)
    assert (w["tickets"]["created_at"] < t).all()
    assert (w["payments"]["attempted_at"] < t).all()
    assert w["subscriptions"]["end_date"].dropna().lt(t).all()
    assert (
        w["subscriptions"]
        .loc[w["subscriptions"]["end_date"].isna(), "cancellation_reason"]
        .isna()
        .all()
    )


def test_split_blocks_are_separated_by_horizon(cfg):
    gaps = split_gap_check(cfg)
    assert gaps["passed"].all(), gaps.to_string()


def test_no_post_outcome_columns_in_model_features():
    assert not LEAKY_COLUMNS & set(FEATURES)
