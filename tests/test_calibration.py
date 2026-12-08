"""Calibration is judged at the top of the list, and must never reorder it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churnlab.models.calibration import (
    CANDIDATES,
    Beta,
    PlattLogit,
    PlattProb,
    calibration_metrics,
    select_calibrator,
)


@pytest.fixture
def skewed_scores():
    """Raw scores like the churn model's: most near 0.01, a thin tail up to ~0.6.
    The true probability is a steeper function of the score than the score itself."""
    rng = np.random.default_rng(0)
    n = 40_000
    raw = 1 / (1 + np.exp(-rng.normal(-4.5, 1.1, n)))
    true_p = 1 / (1 + np.exp(-(1.4 * np.log(raw / (1 - raw)) + 1.5)))
    y = rng.binomial(1, true_p)
    weeks = pd.to_datetime("2024-01-01") + pd.to_timedelta(np.arange(n) % 8 * 7, unit="D")
    return raw, y, weeks, np.ones(n, dtype=bool)


@pytest.mark.parametrize("cls", [c for c in CANDIDATES if c.rank_preserving])
def test_eligible_calibrators_preserve_the_ranking(cls, skewed_scores):
    raw, y, *_ = skewed_scores
    p = cls().fit(raw, y).predict(raw)
    order = np.argsort(raw)
    assert np.all(np.diff(p[order]) >= -1e-12), f"{cls.name} reordered accounts"


@pytest.mark.parametrize("trend", ["hump", "falling"])
def test_beta_never_inverts_the_ranking(trend):
    # outcomes that are non-monotone, or even falling, in the score must not flip the list
    s = np.linspace(0.001, 0.9, 2000)
    rate = 0.2 + 0.1 * np.sin(6 * s) if trend == "hump" else 0.4 - 0.3 * s
    y = (np.random.default_rng(1).random(2000) < rate).astype(int)
    p = Beta().fit(s, y).predict(s)
    assert np.all(np.diff(p) >= -1e-12)


def test_selection_never_picks_isotonic_and_fixes_the_tail(skewed_scores):
    raw, y, weeks, ok = skewed_scores
    choice, table = select_calibrator(raw, y, weeks, ok, k=100)
    assert choice != "isotonic"
    assert set(table["method"]) == {c.name for c in CANDIDATES}
    # on scores whose log-odds are a linear map of the truth, logit-scale methods beat Platt-on-p
    row = table.set_index("method")
    assert (
        row.loc[choice, "topk_weekly_abs_error"] <= row.loc["platt_prob", "topk_weekly_abs_error"]
    )

    half = weeks < weeks.sort_values()[len(weeks) // 2]
    for cls in (PlattLogit, Beta):
        p = cls().fit(raw[half], y[half]).predict(raw[~half])
        m = calibration_metrics(y[~half], p, raw[~half], weeks[~half], ok[~half], k=100)
        assert 0.85 < m["topk_actual_over_expected"] < 1.15


def test_call_list_metrics_count_top_k_among_callable_accounts():
    raw = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    p = raw / 2
    y = np.array([1, 1, 0, 1, 0, 0])
    weeks = pd.to_datetime(["2024-01-01"] * 6)
    ok = np.array([True, False, True, True, True, True])  # rank-2 account is in dunning
    m = calibration_metrics(y, p, raw, weeks, ok, k=2)
    assert m["topk_actual_per_week"] == 1  # accounts scored 0.9 and 0.7
    assert m["topk_expected_per_week"] == pytest.approx(0.45 + 0.35)
    assert m["tail_table"][0]["band"] == "0-50%"
    assert sum(r["n"] for r in m["tail_table"]) == 6


def test_platt_on_probability_is_the_baseline_not_the_choice(skewed_scores):
    raw, y, weeks, ok = skewed_scores
    assert PlattProb.name == "platt_prob"
    choice, _ = select_calibrator(raw, y, weeks, ok, k=100)
    assert choice in {"beta", "platt_logit", "identity"}
