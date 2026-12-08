"""LABELED SIMULATION of the retention experiment. Not evidence that outreach works.

Potential-outcomes overlay on the synthetic world:
  * Y(0) = the account's observed 30-day churn label in the world without outreach.
  * Treated accounts are reached with probability `reach_rate` (others ignore the outreach).
  * A reached account that would have churned is saved with probability that depends on the
    hidden churn driver (setup/adoption help works on onboarding and engagement problems, barely
    on budget cuts or failed cards). A reached account that would have stayed churns with a
    small "sleeping dog" backfire probability.
Because the true effect is known, the analysis can be checked against it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from churnlab.experiment.assignment import AssignmentStore


def run_assignment(
    exp_block: pd.DataFrame, scores: np.ndarray, exp_cfg: dict, store: AssignmentStore | None = None
) -> pd.DataFrame:
    """Weekly scoring + sticky assignment across the enrollment period.

    exp_block: experiment-period snapshot rows (one per eligible account per Monday).
    Returns one row per assigned account (its first eligible week) joined to its label.
    """
    store = store or AssignmentStore()
    df = exp_block.assign(score=scores)
    # Accounts whose renewal payment is failing are routed to the billing workflow, not to
    # adoption outreach (pre-registered eligibility rule; see docs/experiment_design.md).
    eligible = df[df["in_dunning"] == 0]
    for week, g in eligible.groupby("scoring_date", sort=True):
        store.assign_week(
            g[["account_id", "score"]],
            week,
            exp_cfg["pool_size"],
            exp_cfg["treat_per_week"],
            exp_cfg["salt"],
            threshold=exp_cfg.get("risk_threshold_value"),
        )
    a = store.table.copy()
    a["assigned_week"] = pd.to_datetime(a["assigned_week"])
    keep = [
        "scoring_date",
        "account_id",
        "churn_30d",
        "plan",
        "billing_cycle",
        "tenure_days",
        "usage_change",
        "open_tickets",
        "payment_failures_30d",
        "login_days_30",
        "industry",
    ]
    out = a.merge(
        df[keep],
        left_on=["assigned_week", "account_id"],
        right_on=["scoring_date", "account_id"],
        how="left",
    ).drop(columns="scoring_date")
    return out.rename(columns={"churn_30d": "y0"})


def simulate_outcomes(
    assigned: pd.DataFrame, truth: pd.DataFrame, exp_cfg: dict, seed: int = 0
) -> pd.DataFrame:
    """Draw reach and potential outcomes. Columns starting with `true_` are simulator-only."""
    rng = np.random.default_rng(seed)
    st = exp_cfg["sim_truth"]
    save_p = st["save_prob_by_driver"]
    df = assigned.merge(truth[["account_id", "churn_driver"]], on="account_id", how="left")
    treat = (df["arm"] == "treatment").to_numpy()
    y0 = df["y0"].to_numpy().astype(int)
    driver = df["churn_driver"].fillna("budget").to_numpy()
    p_save = np.array([save_p.get(d, 0.0) for d in driver]) * (y0 == 1)
    p_backfire = st["backfire_prob"] * (y0 == 0)
    reach = rng.random(len(df)) < exp_cfg["reach_rate"]
    saved = rng.random(len(df)) < p_save
    backfire = rng.random(len(df)) < p_backfire
    y1 = np.where(saved, 0, np.where(backfire, 1, y0))
    df["reached"] = treat & reach
    df["y"] = np.where(df["reached"], y1, y0)
    # Expected individual effect of ASSIGNMENT to treatment (negative = fewer churns).
    df["true_itt_effect"] = exp_cfg["reach_rate"] * (-p_save + p_backfire)
    df = df.rename(columns={"churn_driver": "true_churn_driver"})
    return df


def true_effect(df: pd.DataFrame) -> float:
    """Average true reduction in churn probability from assigning outreach (positive = good)."""
    return float(-df["true_itt_effect"].mean())
