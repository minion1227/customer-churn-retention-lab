"""The rule the retention team could already use: rank accounts by their drop in activity.

To keep the comparison fair, the rule gets the same treatment as the models: a few sensible
variants are scored on the *validation* weeks and the best one becomes "the rule" on the test
weeks. A weak baseline makes any model look good; a tuned one makes the comparison honest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VARIANTS = {
    # % change in usage minutes vs the previous 30 days (no prior usage => no measurable drop)
    "usage_pct_drop": "drop in usage minutes vs previous 30 days (%)",
    # same, but only accounts with meaningful prior usage can rank high (removes tiny-account noise)
    "usage_pct_drop_min_prior": "drop in usage minutes (%), accounts with >= 300 prior minutes",
    # fall in active days
    "login_day_drop": "fall in login days vs previous 30 days",
    # simply the least active accounts
    "fewest_login_days": "fewest login days in the last 30 days",
}
DEFAULT_VARIANTS = tuple(VARIANTS)
# Opt-in variants (named in a config's models.rule_variants), so adding one never changes the rule
# chosen in another dataset's run.
VARIANTS["soonest_renewal"] = "fewest days until the paid period ends (expiry date)"
VARIANTS["auto_renew_off"] = "auto-renew switched off first, then the soonest expiry"


class UsageDropRule:
    name = "usage_drop_rule"

    def __init__(self, variant: str = "usage_pct_drop"):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant

    @property
    def description(self) -> str:
        return VARIANTS[self.variant]

    def fit(self, X: pd.DataFrame, y=None) -> UsageDropRule:
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        v = self.variant
        if v == "usage_pct_drop":
            s = np.where(
                X["usage_change_missing"].to_numpy() == 1, 0.0, -X["usage_change"].to_numpy(float)
            )
        elif v == "usage_pct_drop_min_prior":
            s = np.where(
                X["usage_minutes_prev_30"].to_numpy() >= 300,
                -X["usage_change"].to_numpy(float),
                -9.0,
            )
        elif v == "soonest_renewal":
            s = -X["days_until_renewal"].to_numpy(float)
        elif v == "auto_renew_off":
            off = 1 - X["auto_renew_on"].to_numpy(float)
            s = 1000 * off - X["days_until_renewal"].to_numpy(float)
        elif v == "login_day_drop":
            s = (X["login_days_prev_30"] - X["login_days_30"]).to_numpy(float)
        else:
            s = -X["login_days_30"].to_numpy(float)
        # Deterministic tie-breaks (many accounts tie, e.g. at -100%): fewer recent logins first,
        # then a fixed hash of the account id. The same rule applies to every list.
        logins = X["login_days_30"].to_numpy(dtype=float)
        tiebreak = (
            pd.util.hash_pandas_object(X["account_id"], index=False).to_numpy() % 1000
        ) / 1e9
        return s + (30 - logins) / 1e4 + tiebreak


def select_rule(
    val: pd.DataFrame,
    k: int,
    label_col: str = "churn_30d",
    variants: tuple[str, ...] | list[str] | None = None,
) -> tuple[UsageDropRule, list[dict]]:
    """Pick the rule variant with the best mean weekly precision@k on validation weeks.

    `val` should already be restricted to the accounts the list may contain, and `label_col` should
    be the outcome the list is for, so the rule is tuned on the same target as the models."""
    from churnlab.evaluation.metrics import summarize, weekly_metrics

    log = []
    for v in variants or DEFAULT_VARIANTS:
        rule = UsageDropRule(v)
        t = val[["scoring_date", "account_id", label_col]].assign(score=rule.predict_score(val))
        s = summarize(weekly_metrics(t, "score", k, label_col=label_col))
        log.append(
            {
                "params": {"variant": v},
                "val_precision_at_k": s["precision_at_k"],
                "val_pr_auc": s["pr_auc"],
            }
        )
    best = max(log, key=lambda r: r["val_precision_at_k"])
    return UsageDropRule(best["params"]["variant"]), log
