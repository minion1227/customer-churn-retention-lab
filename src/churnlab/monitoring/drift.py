"""Weekly model monitoring: input drift (PSI), score drift, and realized precision@k once labels close.

Rules of thumb for the Population Stability Index: < 0.10 stable, 0.10-0.25 watch, > 0.25 act.

Some inputs drift by construction: tenure grows as the customer base ages, so its PSI against the
training period rises steadily and would put every week on "watch". Such features are reported in
their own column but do not drive the alert; an alert that is always on gets ignored.

Calibration is monitored separately, where it is used: on each week's call list (top-k
non-dunning accounts), actual vs expected churners once labels close, judged on 4-week sums.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from churnlab.evaluation.metrics import week_metrics

CALIBRATION_BAND = (0.8, 1.25)  # actual / expected churners on the call list, 4-week rolling


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float) -> str:
    return "stable" if value < 0.10 else ("watch" if value < 0.25 else "ACT")


def weekly_monitoring(
    reference: pd.DataFrame,
    scored: pd.DataFrame,
    features: list[str],
    k: int,
    score_col: str = "score",
    expected_drift: tuple[str, ...] = ("tenure_days",),
) -> pd.DataFrame:
    """reference: training rows (with score); scored: later weeks (with score and, if closed, labels)."""
    rows = []
    for week, g in scored.groupby("scoring_date", sort=True):
        row = {
            "scoring_date": week,
            "accounts": len(g),
            "score_psi": psi(reference[score_col], g[score_col]),
            "mean_score": float(g[score_col].mean()),
        }
        feat_psi = {f: psi(reference[f], g[f]) for f in features if f not in expected_drift}
        worst = max(feat_psi, key=feat_psi.get)
        row.update({"max_feature_psi": feat_psi[worst], "most_drifted_feature": worst})
        for f in expected_drift:
            if f in g:
                row[f"{f}_psi (expected drift, not alerted)"] = psi(reference[f], g[f])
        if "churn_30d" in g and g["churn_30d"].notna().all():
            m = week_metrics(g["churn_30d"].to_numpy(), g[score_col].to_numpy(), k)
            row.update(
                {"realized_precision_at_k": m["precision_at_k"], "base_rate": m["base_rate"]}
            )
        row["status"] = status(max(row["score_psi"], row["max_feature_psi"]))
        if {"churn_30d", "in_dunning"} <= set(g) and g["churn_30d"].notna().all():
            top = g[g["in_dunning"] == 0].nlargest(k, score_col)
            row["call_list_expected"] = float(top[score_col].sum())
            row["call_list_actual"] = int(top["churn_30d"].sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    if "call_list_expected" in out:
        # one week holds ~20 churners (Poisson noise ~ +/-20%), so judge calibration on 4-week sums
        roll = out[["call_list_actual", "call_list_expected"]].rolling(4, min_periods=4).sum()
        out["call_list_ratio_4w"] = roll["call_list_actual"] / roll["call_list_expected"]
        out["calibration_status"] = np.where(
            out["call_list_ratio_4w"].isna(),
            "n/a",
            np.where(out["call_list_ratio_4w"].between(*CALIBRATION_BAND), "ok", "recalibrate"),
        )
    return out
