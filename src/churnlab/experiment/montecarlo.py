"""Monte Carlo checks of the analysis plan on the simulated experiment.

* Power (against zero), how often the pre-registered SCALE / STOP / ITERATE rule fires, bias, RMSE
  and CI coverage of the unadjusted and regression-adjusted ITT estimators
  against the KNOWN true effect, over repeated randomizations and outcome draws. Baseline churn
  (Y(0)) is held at the world's realized values, so the intervals (which target a superpopulation)
  are expected to be slightly conservative: coverage at or a little above 95%.
* False-positive rate of weekly peeking under a true null effect.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from churnlab.experiment.analysis import itt_effect, regression_adjusted
from churnlab.experiment.simulate import simulate_outcomes, true_effect


def estimator_study(
    assigned: pd.DataFrame,
    truth: pd.DataFrame,
    exp_cfg: dict,
    n_sims: int = 300,
    alpha: float = 0.05,
    seed0: int = 1000,
) -> dict:
    be = exp_cfg["cost_per_contact"] / exp_cfg["value_per_save"]
    rows = []
    for s in range(n_sims):
        # Each draw re-runs the randomization (arms permuted within each weekly cohort) AND redraws
        # reach and potential outcomes, so the spread of estimates reflects both sources of noise.
        rng = np.random.default_rng(seed0 + s)
        a_s = assigned.copy()
        a_s["arm"] = a_s.groupby("assigned_week")["arm"].transform(
            lambda a, r=rng: r.permutation(a.to_numpy())
        )
        df = simulate_outcomes(a_s, truth, exp_cfg, seed=seed0 + s)
        tau = true_effect(df)
        u = itt_effect(df, alpha)
        a = regression_adjusted(df)
        rows.append(
            {
                "tau": tau,
                "unadj": u["reduction"],
                "unadj_lo": u["ci_low"],
                "unadj_hi": u["ci_high"],
                "unadj_sig": u["p_value"] < alpha,
                "adj": a["reduction"],
                "adj_lo": a["ci_low"],
                "adj_hi": a["ci_high"],
                "adj_sig": a["p_value"] < alpha,
                # the pre-registered rule tests against break-even, not against zero
                "scale": u["ci_low"] > be,
                "stop": u["ci_high"] < be,
            }
        )
    r = pd.DataFrame(rows)
    out = {
        "n_sims": n_sims,
        "true_effect_mean": float(r["tau"].mean()),
        "decision_rule": {
            "p_scale": float(r["scale"].mean()),
            "p_stop": float(r["stop"].mean()),
            "p_iterate": float((~r["scale"] & ~r["stop"]).mean()),
        },
    }
    for est in ("unadj", "adj"):
        err = r[est] - r["tau"]
        out[est] = {
            "bias": float(err.mean()),
            "rmse": float(np.sqrt((err**2).mean())),
            "mae": float(err.abs().mean()),
            "ci_coverage": float(
                ((r[f"{est}_lo"] <= r["tau"]) & (r["tau"] <= r[f"{est}_hi"])).mean()
            ),
            "power": float(r[f"{est}_sig"].mean()),
        }
    return out


def peeking_study(
    assigned: pd.DataFrame,
    truth: pd.DataFrame,
    exp_cfg: dict,
    n_sims: int = 300,
    alpha: float = 0.05,
    seed0: int = 5000,
) -> dict:
    """Under NO true effect, how often does 'stop at the first weekly p < 0.05' declare a win?"""
    null_cfg = copy.deepcopy(exp_cfg)
    null_cfg["sim_truth"]["save_prob_by_driver"] = {
        k: 0.0 for k in exp_cfg["sim_truth"]["save_prob_by_driver"]
    }
    null_cfg["sim_truth"]["backfire_prob"] = 0.0
    weeks = sorted(assigned["assigned_week"].unique())
    any_sig = final_sig = 0
    for s in range(n_sims):
        df = simulate_outcomes(assigned, truth, null_cfg, seed=seed0 + s)
        # Re-randomize arms each sim so control/treatment differences are pure noise.
        rng = np.random.default_rng(seed0 + s)
        df["arm"] = df.groupby("assigned_week")["arm"].transform(
            lambda a, r=rng: r.permutation(a.to_numpy())
        )
        df["y"] = df["y0"]
        ps = [itt_effect(df[df["assigned_week"] <= w], alpha)["p_value"] for w in weeks[3:]]
        any_sig += any(p < alpha for p in ps)
        final_sig += ps[-1] < alpha
    return {
        "n_sims": n_sims,
        "n_looks": len(weeks) - 3,
        "false_positive_rate_final_look_only": final_sig / n_sims,
        "false_positive_rate_any_weekly_look": any_sig / n_sims,
        # Monte Carlo standard error of a rate near alpha: how far a correct test can stray by chance
        "mc_se_at_alpha": float(np.sqrt(alpha * (1 - alpha) / n_sims)),
    }
