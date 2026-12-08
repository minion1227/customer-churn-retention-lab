from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churnlab.evaluation.metrics import paired_week_comparison, week_metrics
from churnlab.experiment import analysis as A
from churnlab.experiment.assignment import AssignmentStore, hash_unit
from churnlab.experiment.design import (
    break_even_reduction,
    design_table,
    mde_for_n,
    n_per_arm,
    weeks_needed,
)


# ---------------- metrics
def test_precision_recall_at_k():
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    m = week_metrics(y, s, k=3)
    assert m["hits_at_k"] == 2
    assert m["precision_at_k"] == pytest.approx(2 / 3)
    assert m["recall_at_k"] == pytest.approx(2 / 3)
    assert m["lift_at_k"] == pytest.approx((2 / 3) / 0.3)


def test_random_scores_have_precision_near_base_rate():
    rng = np.random.default_rng(0)
    y = rng.random(200_000) < 0.05
    m = week_metrics(y, rng.random(len(y)), k=20_000)
    assert m["precision_at_k"] == pytest.approx(0.05, abs=0.005)
    assert m["pr_auc"] == pytest.approx(0.05, abs=0.005)


def test_paired_comparison_counts_wins():
    a = pd.DataFrame({"scoring_date": range(5), "hits_at_k": [30, 32, 28, 35, 31]})
    b = pd.DataFrame({"scoring_date": range(5), "hits_at_k": [25, 30, 29, 30, 31]})
    c = paired_week_comparison(a, b)
    assert (c["weeks_a_better"], c["weeks_b_better"], c["weeks_tied"]) == (3, 1, 1)
    assert c["mean_diff"] == pytest.approx(2.2)


# ---------------- design (numbers cross-checked against the research notes)
def test_sample_size_20_to_17_percent():
    assert n_per_arm(0.20, 0.03, 0.05, 0.80) == (2626, 2626)
    assert n_per_arm(0.20, 0.03, 0.05, 0.90)[0] == 3516
    assert weeks_needed(2626, 100)["enrollment_weeks"] == pytest.approx(26.26)


def test_low_baseline_design_skips_impossible_reductions():
    # small worlds can have a planning baseline below the largest reduction in the table
    with pytest.raises(ValueError, match="impossible"):
        n_per_arm(0.041, 0.05)
    tab = design_table(0.041, 20)
    assert set(tab["reduction_pp"]) == {2.0, 3.0, 4.0}
    assert (tab["n_treatment"] > 0).all()
    assert 0 < mde_for_n(0.041, 5) <= 0.041


def test_break_even():
    assert break_even_reduction(15, 600) == pytest.approx(0.025)


def test_newcombe_interval_matches_reference():
    df = pd.DataFrame(
        {
            "arm": ["control"] * 2500 + ["treatment"] * 2500,
            "y": [1] * 500 + [0] * 2000 + [1] * 425 + [0] * 2075,
        }
    )
    r = A.itt_effect(df)
    assert r["reduction"] == pytest.approx(0.03)
    assert r["ci_low"] == pytest.approx(0.0085, abs=0.0005)
    assert r["ci_high"] == pytest.approx(0.0515, abs=0.0005)


def test_economics_example_from_brief():
    itt = {
        "reduction": 0.03,
        "ci_low": 0.01,
        "ci_high": 0.05,
        "n_t": 2500,
        "n_c": 2500,
        "churn_treatment": 0.17,
        "churn_control": 0.20,
    }
    e = A.economics(itt, cost_per_contact=3.0, value_per_save=600.0)
    assert e["cost_per_save"] == pytest.approx(100.0)  # $300 per 100 contacts / 3 saves
    assert e["net_value_per_contact"] == pytest.approx(0.03 * 600 - 3)


# ---------------- assignment
def _scored(ids, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"account_id": ids, "score": rng.random(len(ids))})


def test_assignment_is_capacity_exact_sticky_and_deterministic():
    store = AssignmentStore()
    w1 = store.assign_week(
        _scored(range(1000)), "2025-09-29", pool_size=200, treat_per_week=100, salt="s"
    )
    assert (w1["arm"] == "treatment").sum() == 100 and len(w1) == 200
    # week 2: same accounts re-scored; previously assigned accounts must not be re-randomized
    w2 = store.assign_week(_scored(range(1000), seed=1), "2025-10-06", 200, 100, "s")
    assert set(w1["account_id"]).isdisjoint(w2["account_id"])
    assert store.arm_of(int(w1["account_id"].iloc[0])) == w1["arm"].iloc[0]
    # determinism: same salt -> same split
    again = AssignmentStore().assign_week(_scored(range(1000)), "2025-09-29", 200, 100, "s")
    assert (
        again.sort_values("account_id")["arm"].tolist()
        == w1.sort_values("account_id")["arm"].tolist()
    )


def test_hash_is_uniform():
    u = np.array([hash_unit(i, "salt") for i in range(20_000)])
    assert 0.48 < (u < 0.5).mean() < 0.52
