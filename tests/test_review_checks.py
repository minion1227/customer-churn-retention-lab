"""Checks added after the external review: operational selection, serial correlation in weekly
comparisons, power for the decision rule, and assignment checks that match the mechanism."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.proportion import confint_proportions_2indep

from churnlab.evaluation.metrics import block_bootstrap_ci, paired_with_blocks
from churnlab.experiment import analysis as A
from churnlab.experiment.assignment import AssignmentStore
from churnlab.experiment.design import (
    decision_probabilities,
    n_per_arm_for_decision,
    newcombe_reduction_ci,
)
from churnlab.models.train import OPS_LABEL, operational


# ---------------- operational list
def test_operational_list_drops_dunning_and_counts_only_voluntary():
    df = pd.DataFrame(
        {
            "in_dunning": [0, 0, 0, 1],
            "churn_30d": [1, 1, 0, 1],
            "churn_type": ["voluntary", "involuntary", None, "involuntary"],
        }
    )
    o = operational(df)
    assert len(o) == 3
    assert o[OPS_LABEL].tolist() == [1, 0, 0]


def test_operational_label_falls_back_when_churn_type_is_unknown():
    # KKBox records no churn reason: never train/select on an all-zero label
    df = pd.DataFrame(
        {
            "in_dunning": [0, 0, 0],
            "churn_30d": [1, 0, 1],
            "churn_type": ["unknown", None, "unknown"],
        }
    )
    assert operational(df)[OPS_LABEL].tolist() == [1, 0, 1]


# ---------------- serial correlation
def test_block_bootstrap_widens_interval_for_autocorrelated_weeks():
    rng = np.random.default_rng(1)
    e = rng.normal(size=400)
    ar = np.empty_like(e)
    ar[0] = e[0]
    for t in range(1, len(e)):
        ar[t] = 0.8 * ar[t - 1] + e[t]
    iid = block_bootstrap_ci(ar, 1, n_boot=4000)
    blk = block_bootstrap_ci(ar, 12, n_boot=4000)
    assert (blk[1] - blk[0]) > 1.5 * (iid[1] - iid[0])


def test_paired_with_blocks_reports_the_widest_interval():
    a = pd.DataFrame({"scoring_date": range(13), "hits_at_k": np.arange(13) % 5 + 20})
    b = pd.DataFrame({"scoring_date": range(13), "hits_at_k": [10] * 13})
    c = paired_with_blocks(a, b, n_boot=2000)
    widths = {L: hi - lo for L, (lo, hi) in c["block_ci"].items()}
    assert set(c["block_ci"]) == {"1", "2", "4", "6"}
    assert c["ci_high_conservative"] - c["ci_low_conservative"] >= max(widths.values()) - 1e-9
    assert c["mean_diff"] == pytest.approx((np.arange(13) % 5 + 20).mean() - 10)


# ---------------- power for the decision rule
def test_vectorized_newcombe_matches_statsmodels():
    lo, hi = newcombe_reduction_ci(np.array([290.0]), 2080, np.array([241.0]), 2094)
    ref = confint_proportions_2indep(290, 2080, 241, 2094, method="newcomb", compare="diff")
    assert lo[0] == pytest.approx(ref[0], abs=1e-12)
    assert hi[0] == pytest.approx(ref[1], abs=1e-12)


def test_scale_rule_is_rarely_met_at_3pp_with_the_original_sample_size():
    # the review's normal-approximation figure: ~7% at a true 3 pp, 1,883 per arm, break-even 2.5 pp
    d = decision_probabilities(0.139, 1883, 1883, 0.03, 0.025, n_sims=40_000, seed=3)
    assert d["p_scale"] == pytest.approx(0.07, abs=0.02)
    assert d["p_significant_vs_zero"] == pytest.approx(0.80, abs=0.04)
    assert d["p_scale"] + d["p_iterate"] + d["p_stop"] == pytest.approx(1.0)


def test_sample_size_for_decision_is_infinite_at_or_below_break_even():
    assert n_per_arm_for_decision(0.139, 0.025, 0.025) == float("inf")
    n5 = n_per_arm_for_decision(0.139, 0.05, 0.025)
    d = decision_probabilities(0.139, int(n5), int(n5), 0.05, 0.025, n_sims=40_000, seed=4)
    assert d["p_scale"] == pytest.approx(0.80, abs=0.03)


# ---------------- assignment checks that match the mechanism
def _assigned(sizes, seed=0):
    rng = np.random.default_rng(seed)
    store, ids = AssignmentStore(), 0
    for w, n in enumerate(sizes):
        week = pd.Timestamp("2025-01-06") + pd.Timedelta(weeks=w)
        sc = pd.DataFrame({"account_id": range(ids, ids + n), "score": rng.random(n)})
        ids += n
        store.assign_week(sc, week, pool_size=200, treat_per_week=100, salt="t")
    df = store.table.copy()
    df["assigned_week"] = pd.to_datetime(df["assigned_week"])
    df["y"] = rng.random(len(df)) < 0.15
    df["tenure_days"] = rng.integers(30, 900, len(df))
    df["login_days_30"] = rng.integers(0, 30, len(df))
    df["usage_change"] = rng.normal(size=len(df))
    df["open_tickets"] = rng.integers(0, 3, len(df))
    return store.table, df


def test_reconciliation_passes_for_odd_cohorts_and_catches_lost_outcomes():
    table, df = _assigned([200, 151, 37])
    r = A.assignment_reconciliation(df, table, 100)
    assert r["all_checks_pass"] and r["odd_cohorts"] == 2
    assert r["expected_treatment_total"] == 100 + 76 + 19
    r2 = A.assignment_reconciliation(df.iloc[1:], table, 100)
    assert not r2["all_checks_pass"] and r2["assigned_without_outcome"] == 1
    r3 = A.assignment_reconciliation(pd.concat([df, df.iloc[:1]]), table, 100)
    assert not r3["all_checks_pass"] and r3["duplicate_outcomes"] == 1


def test_within_week_permutation_keeps_weekly_counts_and_flags_imbalance():
    _, df = _assigned([200, 200, 120])
    ok = A.within_week_permutation(df, n_perm=300)
    assert ok["balance"]["permutation_p"].min() > 0.001
    bad = df.copy()
    bad.loc[bad["arm"] == "treatment", "risk_score"] += 0.5  # assignment that peeked at the score
    flagged = A.within_week_permutation(bad, n_perm=300)
    row = flagged["balance"].set_index("covariate").loc["risk_score"]
    assert row["permutation_p"] < 0.01
