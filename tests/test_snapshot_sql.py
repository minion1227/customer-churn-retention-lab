"""Point-in-time SQL on a hand-built world with known answers."""

from __future__ import annotations

import pandas as pd

from churnlab.features.build import PIPELINE, connect, run_sql_file, sql_params

T = "2024-03-04"


def build(cfg, tables):
    con = connect(None, tables)
    params = sql_params(cfg)
    params["first_monday"] = params["last_monday"] = T
    for name in PIPELINE:
        run_sql_file(con, name, params)
    feats = con.execute("SELECT * FROM features").df().set_index("account_id")
    labels = con.execute("SELECT * FROM labels").df().set_index("account_id")
    return feats, labels


def test_population_rules(cfg, tiny_world):
    feats, _ = build(cfg, tiny_world)
    # 2 = pending cancellation before t; 5 = already ended before t
    assert sorted(feats.index) == [1, 3, 4, 6]


def test_label_window_is_half_open(cfg, tiny_world):
    _, labels = build(cfg, tiny_world)
    assert labels.loc[1, "churn_30d"] == 1  # ends t + 16
    assert labels.loc[4, "churn_30d"] == 1  # ends on t itself
    assert labels.loc[3, "churn_30d"] == 0  # ends exactly t + 30: outside the window
    assert labels.loc[6, "churn_30d"] == 0


def test_ticket_state_as_of_scoring_date(cfg, tiny_world):
    feats, _ = build(cfg, tiny_world)
    # ticket 1 created before t, resolved after t -> open; ticket 3 created after t -> invisible
    assert feats.loc[6, "open_tickets"] == 1
    assert feats.loc[6, "open_high_priority"] == 1
    assert feats.loc[6, "tickets_30d"] == 2


def test_payments_and_plan_before_t_only(cfg, tiny_world):
    feats, _ = build(cfg, tiny_world)
    assert feats.loc[6, "payment_failures_30d"] == 1  # the 2024-03-04 08:00 failure is after 00:00
    assert feats.loc[6, "plan"] == "basic"  # upgrade effective on t is not yet visible
    assert feats.loc[6, "days_until_renewal"] == 22


def test_activity_windows(cfg, tiny_world):
    feats, _ = build(cfg, tiny_world)
    assert feats.loc[6, "login_days_7"] == 7
    assert feats.loc[6, "login_days_30"] == 30  # 2024-02-03 .. 2024-03-03 (leap year)
    assert feats.loc[6, "days_since_last_active"] == 1
    assert pd.isna(feats.loc[1, "usage_change_pct"])  # no prior usage -> undefined change
