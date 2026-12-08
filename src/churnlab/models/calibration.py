"""Probability calibration for the production model, judged where it is used: the top of the list.

Why this module exists. scikit-learn's `CalibratedClassifierCV(method="sigmoid")` on a fitted
classifier fits Platt's curve to its *probabilities*. With churn scores that sit near 0.01 for most
accounts and reach 0.6 for a few, one logistic curve on that scale cannot fit both ends: it
inflated the bottom half, halved the 90th-99.5th percentile, and overstated the top 0.1%.
Decile reliability tables hide this, because everything above the 90th percentile shares a bin.

Candidates (all fitted on held-out weeks, never on training rows):
  identity       raw XGBoost probabilities (no class reweighting, so often already calibrated)
  platt_prob     logistic on the probability (what CalibratedClassifierCV did)
  platt_logit    logistic on log-odds: Platt's original formulation
  beta           logistic on [ln s, -ln(1-s)] (Kull, Silva Filho & Flach 2017)
  isotonic       step function; ties accounts, so it would reorder the evaluated list

Selection rule (fixed before looking at experiment weeks): two-fold time split inside the
calibration block; only rank-preserving methods are eligible; among those within 1% of the best
log loss, pick the smallest mean weekly error in expected churners on the call list.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

EPS = 1e-6
# score-quantile edges that resolve the tail (where the call list lives)
TAIL_EDGES = [0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0]


def _logit(s):
    s = np.clip(np.asarray(s, dtype=float), EPS, 1 - EPS)
    return np.log(s / (1 - s))


class Identity:
    name, rank_preserving = "identity", True

    def fit(self, s, y):
        return self

    def predict(self, s):
        return np.clip(np.asarray(s, dtype=float), EPS, 1 - EPS)


class _Logistic:
    rank_preserving = True

    def _features(self, s):
        raise NotImplementedError

    def fit(self, s, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(self._features(s), y)
        return self

    def predict(self, s):
        return self.lr.predict_proba(self._features(s))[:, 1]


class PlattProb(_Logistic):
    name = "platt_prob"

    def _features(self, s):
        return np.asarray(s, dtype=float).reshape(-1, 1)


class PlattLogit(_Logistic):
    name = "platt_logit"

    def _features(self, s):
        return _logit(s).reshape(-1, 1)


class Beta(_Logistic):
    """Beta calibration. Monotone when both coefficients are >= 0; a negative one is dropped."""

    name = "beta"

    def _features(self, s):
        s = np.clip(np.asarray(s, dtype=float), EPS, 1 - EPS)
        f = np.column_stack([np.log(s), -np.log(1 - s)])
        return f[:, self.keep] if hasattr(self, "keep") else f

    def fit(self, s, y):
        self.const = None
        self.keep = [0, 1]
        super().fit(s, y)
        coef = self.lr.coef_[0]
        if (coef < 0).any():
            self.keep = [int(np.argmax(coef))]
            super().fit(s, y)
            if self.lr.coef_[0][0] < 0:
                # scores anti-correlated with outcomes here: the best non-decreasing map is flat
                self.const = float(np.clip(np.mean(y), EPS, 1 - EPS))
        return self

    def predict(self, s):
        if getattr(self, "const", None) is not None:
            return np.full(len(np.asarray(s)), self.const)
        return super().predict(s)


class Isotonic:
    name, rank_preserving = "isotonic", False

    def fit(self, s, y):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(s, y)
        return self

    def predict(self, s):
        return self.iso.predict(np.asarray(s, dtype=float))


CANDIDATES = [Identity, PlattProb, PlattLogit, Beta, Isotonic]


class CalibratedModel:
    """Fitted pipeline + calibrator. `base` is the uncalibrated pipeline (used for SHAP)."""

    def __init__(self, base, calibrator, selection: dict | None = None):
        self.base = base
        self.calibrator = calibrator
        self.method = calibrator.name
        self.selection = selection or {}

    def raw_score(self, X) -> np.ndarray:
        return self.base.predict_proba(X)[:, 1]

    def predict_proba(self, X) -> np.ndarray:
        p = self.calibrator.predict(self.raw_score(X))
        return np.column_stack([1 - p, p])


def base_pipeline(prod):
    """The uncalibrated pipeline inside a production model (new CalibratedModel or older sklearn wrapper)."""
    if hasattr(prod, "base"):
        return prod.base
    return prod.estimator.estimator


# --------------------------------------------------------------------------- evaluation
def calibration_metrics(
    y, p, raw, weeks, callable_mask, k: int, edges: list[float] = TAIL_EDGES
) -> dict:
    """Overall scores plus the two numbers the team relies on: tail reliability and, on each week's
    call list (top-k by raw score among callable accounts), expected vs actual churners."""
    y, p, raw = np.asarray(y), np.asarray(p), np.asarray(raw)
    df = pd.DataFrame(
        {"y": y, "p": p, "raw": raw, "week": np.asarray(weeks), "ok": np.asarray(callable_mask)}
    )
    q = df["raw"].rank(method="first", pct=True)
    labels = [f"{100 * a:g}-{100 * b:g}%" for a, b in zip(edges[:-1], edges[1:], strict=True)]
    df["bin"] = pd.cut(q, edges, include_lowest=True, labels=labels)
    tab = df.groupby("bin", observed=True).agg(
        n=("y", "size"), obs=("y", "mean"), pred=("p", "mean")
    )
    tail_err = float(np.average((tab["pred"] - tab["obs"]).abs(), weights=tab["n"]))
    top = (
        df[df["ok"]]
        .sort_values("raw", ascending=False, kind="stable")
        .groupby("week", sort=False)
        .head(k)
        .groupby("week")
        .agg(actual=("y", "sum"), expected=("p", "sum"))
    )
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, EPS, 1 - EPS))),
        "mean_p": float(p.mean()),
        "base_rate": float(y.mean()),
        "tail_abs_error": tail_err,
        "topk_actual_per_week": float(top["actual"].mean()),
        "topk_expected_per_week": float(top["expected"].mean()),
        "topk_actual_over_expected": float(top["actual"].sum() / max(top["expected"].sum(), EPS)),
        "topk_weekly_abs_error": float((top["actual"] - top["expected"]).abs().mean()),
        "tail_table": [
            {"band": str(b), "n": int(r["n"]), "obs": float(r["obs"]), "pred": float(r["pred"])}
            for b, r in tab.iterrows()
        ],
    }


def select_calibrator(raw, y, weeks, callable_mask, k: int, ll_tolerance: float = 0.01):
    """Two-fold time split within the calibration block (earlier half <-> later half)."""
    raw, y = np.asarray(raw), np.asarray(y)
    weeks = pd.to_datetime(pd.Series(np.asarray(weeks)))
    callable_mask = np.asarray(callable_mask)
    uniq = np.sort(weeks.unique())
    first = weeks.isin(uniq[: len(uniq) // 2]).to_numpy()
    rows = []
    for cls in CANDIDATES:
        folds = []
        for fit_idx, ev_idx in [(first, ~first), (~first, first)]:
            cal = cls().fit(raw[fit_idx], y[fit_idx])
            m = calibration_metrics(
                y[ev_idx],
                cal.predict(raw[ev_idx]),
                raw[ev_idx],
                weeks[ev_idx],
                callable_mask[ev_idx],
                k,
            )
            folds.append(m)
        rows.append(
            {
                "method": cls.name,
                "rank_preserving": cls.rank_preserving,
                **{
                    key: float(np.mean([f[key] for f in folds]))
                    for key in (
                        "log_loss",
                        "brier",
                        "tail_abs_error",
                        "topk_weekly_abs_error",
                        "topk_actual_over_expected",
                    )
                },
            }
        )
    table = pd.DataFrame(rows)
    eligible = table[table["rank_preserving"]]
    best_ll = eligible["log_loss"].min()
    short = eligible[eligible["log_loss"] <= best_ll * (1 + ll_tolerance)]
    choice = short.sort_values(["topk_weekly_abs_error", "log_loss"]).iloc[0]["method"]
    return choice, table


def fit_calibrated(
    base, X_cal: pd.DataFrame, y_cal, weeks, callable_mask, k: int
) -> CalibratedModel:
    raw = base.predict_proba(X_cal)[:, 1]
    choice, table = select_calibrator(raw, y_cal, weeks, callable_mask, k)
    cls = {c.name: c for c in CANDIDATES}[choice]
    cal = cls().fit(raw, np.asarray(y_cal))
    selection = {
        "chosen": choice,
        "rule": "rank-preserving only; within 1% of best log loss; then smallest weekly error in "
        "expected churners on the call list (two-fold time split inside the calibration block)",
        "cv_table": table.to_dict("records"),
    }
    return CalibratedModel(base, cal, selection)
