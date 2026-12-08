from __future__ import annotations

import pandas as pd
import pytest

from churnlab.config import PROJECT_ROOT, load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config(PROJECT_ROOT / "configs" / "config.yaml")


@pytest.fixture(scope="session")
def sample_cfg():
    return load_config(PROJECT_ROOT / "configs" / "sample.yaml")


@pytest.fixture(scope="session")
def sample_world(sample_cfg):
    """The committed sample world if present, otherwise generate it once per test session."""
    from churnlab.data.synthetic import generate, write_tables
    from churnlab.features.build import SOURCE_TABLES

    raw = sample_cfg.path_of("raw_dir")
    if all((raw / f"{t}.parquet").exists() for t in SOURCE_TABLES + ["truth_churn"]):
        return {t: pd.read_parquet(raw / f"{t}.parquet") for t in SOURCE_TABLES + ["truth_churn"]}
    tables = generate(sample_cfg)
    write_tables(tables, raw)
    return tables


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


@pytest.fixture()
def tiny_world():
    """Hand-built accounts with known answers, scored on Monday 2024-03-04.

    acct 1: churns (end_date) on 2024-03-20 -> label 1; cancel requested AFTER scoring (03-05) -> eligible
    acct 2: cancel requested BEFORE scoring (03-01) -> excluded (pending cancellation)
    acct 3: ends exactly on 2024-04-03 = t + 30 -> outside [t, t+30) -> label 0
    acct 4: ends on the scoring Monday itself -> eligible, label 1
    acct 5: ended 2024-03-03 (before t) -> not eligible
    acct 6: active, ticket opened before t and resolved after t -> open at t; one failed payment before t
            and one after t; plan upgraded on t (not yet visible)
    """
    accounts = pd.DataFrame(
        {
            "account_id": [1, 2, 3, 4, 5, 6],
            "signup_date": [ts("2023-01-10")] * 6,
            "billing_cycle": ["monthly"] * 6,
            "industry": ["software"] * 6,
            "company_size": ["1-10"] * 6,
            "acquisition_channel": ["self_serve"] * 6,
            "region": ["NA"] * 6,
        }
    )
    subscriptions = pd.DataFrame(
        {
            "account_id": [1, 2, 3, 4, 5, 6],
            "start_date": [ts("2023-01-10")] * 6,
            "cancel_requested_at": [
                ts("2024-03-05 10:00"),
                ts("2024-03-01 09:00"),
                pd.NaT,
                pd.NaT,
                pd.NaT,
                pd.NaT,
            ],
            "end_date": [
                ts("2024-03-20"),
                ts("2024-03-10"),
                ts("2024-04-03"),
                ts("2024-03-04"),
                ts("2024-03-03"),
                pd.NaT,
            ],
            "churn_type": ["voluntary", "voluntary", "voluntary", "involuntary", "voluntary", None],
            "cancellation_reason": [
                "too expensive",
                "budget cuts",
                "x",
                "payment failed",
                "x",
                None,
            ],
            "reason_recorded_at": [
                ts("2024-03-20"),
                ts("2024-03-10"),
                ts("2024-04-03"),
                ts("2024-03-04"),
                ts("2024-03-03"),
                pd.NaT,
            ],
        }
    )
    plan_history = pd.DataFrame(
        {
            "account_id": [1, 2, 3, 4, 5, 6, 6],
            "plan": ["basic"] * 6 + ["pro"],
            "mrr": [49.0] * 6 + [149.0],
            "seats": [3] * 7,
            "effective_from": [ts("2023-01-10")] * 6 + [ts("2024-03-04")],
            "effective_to": [pd.NaT] * 5 + [ts("2024-03-04"), pd.NaT],
        }
    )
    billing_periods = pd.DataFrame(
        {
            "account_id": [1, 2, 3, 4, 5, 6],
            "period_start": [
                ts("2024-02-20"),
                ts("2024-02-10"),
                ts("2024-03-03"),
                ts("2024-02-03"),
                ts("2024-02-03"),
                ts("2024-02-25"),
            ],
            "period_end": [
                ts("2024-03-20"),
                ts("2024-03-10"),
                ts("2024-04-02"),
                ts("2024-03-04"),
                ts("2024-03-04"),
                ts("2024-03-26"),
            ],
            "amount": [49.0] * 6,
        }
    )
    payments = pd.DataFrame(
        {
            "payment_id": [1, 2],
            "account_id": [6, 6],
            "attempted_at": [ts("2024-02-25 08:00"), ts("2024-03-04 08:00")],
            "amount": [49.0, 49.0],
            "status": ["failed", "failed"],
            "failure_code": ["card_declined"] * 2,
        }
    )
    days = pd.date_range("2024-02-01", "2024-03-10")
    activity_daily = pd.DataFrame(
        {
            "account_id": 6,
            "activity_date": days,
            "active_users": 2,
            "sessions": 3,
            "usage_minutes": 40,
        }
    )
    tickets = pd.DataFrame(
        {
            "ticket_id": [1, 2, 3],
            "account_id": [6, 6, 6],
            "created_at": [ts("2024-03-01 12:00"), ts("2024-02-20 12:00"), ts("2024-03-05 12:00")],
            "resolved_at": [ts("2024-03-06 12:00"), ts("2024-02-21 12:00"), pd.NaT],
            "category": ["bug", "how_to", "bug"],
            "priority": ["high", "normal", "high"],
            "subject": ["a", "b", "c"],
            "body": ["a", "b", "c"],
            "csat_score": [2.0, 5.0, None],
        }
    )
    return {
        "accounts": accounts,
        "subscriptions": subscriptions,
        "plan_history": plan_history,
        "billing_periods": billing_periods,
        "payments": payments,
        "activity_daily": activity_daily,
        "tickets": tickets,
    }
