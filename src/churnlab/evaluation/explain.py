"""SHAP reason codes: 2-3 plain-language reasons per account on the weekly list."""

from __future__ import annotations

import numpy as np
import pandas as pd

from churnlab.models.features import CATEGORICAL, FEATURES

# Plain-language labels. SHAP says a feature pushed THIS account's risk up, not that its value is
# "low" or "high" (a 328-day tenure can still add risk relative to the average account), so reasons
# state the account's actual value instead of asserting a direction.
REASON_PHRASES = {
    "login_days_7": "login days in last 7: {v:.0f}",
    "login_days_30": "login days in last 30: {v:.0f}",
    "login_days_prev_30": "login days in prior 30: {v:.0f}",
    "usage_minutes_30": "usage minutes in last 30 days: {v:,.0f}",
    "usage_minutes_prev_30": "usage minutes in prior 30 days: {v:,.0f}",
    "usage_change": "usage change vs prior 30 days: {v:+.0%}",
    "usage_change_missing": "no prior usage to compare",
    "avg_active_users_30": "avg active users: {v:.1f}",
    "seat_utilization": "seat utilization: {v:.0%}",
    "days_since_last_active": "days since last active: {v:.0f}",
    "tenure_days": "tenure: {v:.0f} days",
    "days_until_renewal": "renewal in {v:.0f} days",
    "in_dunning": "renewal payment failing",
    "open_tickets": "open support tickets: {v:.0f}",
    "open_high_priority": "open high-priority tickets: {v:.0f}",
    "tickets_30d": "tickets in last 30 days: {v:.0f}",
    "billing_tickets_30d": "billing tickets in last 30 days: {v:.0f}",
    "tickets_90d": "tickets in last 90 days: {v:.0f}",
    "payment_failures_30d": "failed payments in last 30 days: {v:.0f}",
    "payment_failures_90d": "failed payments in last 90 days: {v:.0f}",
    "mrr": "MRR: ${v:,.0f}",
    "seats": "seats: {v:.0f}",
    "time_of_year": "time of year",
    "plan": "plan: {v}",
    "billing_cycle": "billing cycle: {v}",
    "industry": "industry: {v}",
    "company_size": "company size: {v}",
    "acquisition_channel": "acquisition channel: {v}",
    "region": "region: {v}",
}


def reason_text(feature: str, value) -> str:
    """One reason phrase with the account's own value filled in."""
    tmpl = REASON_PHRASES.get(feature, feature)
    if feature == "days_until_renewal" and value is not None and value == value and value < 0:
        return f"renewal overdue by {-value:.0f} days"
    if value is None or (isinstance(value, float) and value != value):
        return "renewal date unknown" if feature == "days_until_renewal" else tmpl.split(":")[0]
    try:
        return tmpl.format(v=value)
    except (ValueError, TypeError):
        return tmpl.split(":")[0]


def _source_feature(col: str) -> str:
    name = col.split("__", 1)[-1]
    for c in CATEGORICAL:
        if name.startswith(c + "_"):
            return c
    return name


def shap_reasons(pipe, df: pd.DataFrame, n_reasons: int = 3) -> pd.DataFrame:
    """TreeSHAP on the fitted XGBoost pipeline (log-odds scale). Returns grouped SHAP values and a
    `reasons` string listing the top positive (risk-increasing) drivers."""
    import shap

    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    X = prep.transform(df[FEATURES])
    cols = prep.get_feature_names_out()
    sv = shap.TreeExplainer(clf).shap_values(X)
    grouped = (
        pd.DataFrame(sv, columns=[_source_feature(c) for c in cols]).T.groupby(level=0).sum().T
    )
    # merge sin/cos of month into one "time of year" contribution
    if {"month_sin", "month_cos"} <= set(grouped.columns):
        grouped["time_of_year"] = grouped.pop("month_sin") + grouped.pop("month_cos")
    values = df.reset_index(drop=True)
    reasons = []
    for i, row in grouped.iterrows():
        top = row[row > 0].sort_values(ascending=False).head(n_reasons)
        reasons.append(
            "; ".join(
                reason_text(f, values.at[i, f] if f in values.columns else None) for f in top.index
            )
        )
    grouped.index = df.index
    grouped["reasons"] = reasons
    return grouped


def global_importance(grouped: pd.DataFrame) -> pd.Series:
    vals = grouped.drop(columns=["reasons"], errors="ignore")
    return vals.abs().mean().sort_values(ascending=False)


def shap_values_matrix(pipe, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    import shap

    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    X = prep.transform(df[FEATURES])
    cols = prep.get_feature_names_out()
    return shap.TreeExplainer(clf).shap_values(X), pd.DataFrame(X, columns=cols)
