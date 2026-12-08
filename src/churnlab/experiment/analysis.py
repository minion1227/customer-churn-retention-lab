"""Intent-to-treat analysis, uncertainty, and the economic decision."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest


def arm_counts(df: pd.DataFrame, outcome: str = "y") -> dict[str, int]:
    t = df[df["arm"] == "treatment"]
    c = df[df["arm"] == "control"]
    return {
        "n_t": len(t),
        "x_t": int(t[outcome].sum()),
        "n_c": len(c),
        "x_c": int(c[outcome].sum()),
    }


def srm_check(df: pd.DataFrame, expected_treat_share: float = 0.5) -> dict:
    """Sample-ratio mismatch: is the split what the design promised? (p < 0.001 => stop and debug)."""
    k = arm_counts(df)
    n = k["n_t"] + k["n_c"]
    chi2, p = stats.chisquare(
        [k["n_t"], k["n_c"]], [n * expected_treat_share, n * (1 - expected_treat_share)]
    )
    return {
        "n_treatment": k["n_t"],
        "n_control": k["n_c"],
        "chi2": float(chi2),
        "p_value": float(p),
        "srm_detected": bool(p < 0.001),
    }


def itt_effect(df: pd.DataFrame, alpha: float = 0.05, outcome: str = "y") -> dict:
    """Compare by ASSIGNED arm, including treated accounts who ignored the outreach.
    Reduction = control churn - treatment churn (positive = outreach helped)."""
    k = arm_counts(df, outcome)
    p_t, p_c = k["x_t"] / k["n_t"], k["x_c"] / k["n_c"]
    lo, hi = confint_proportions_2indep(
        k["x_c"], k["n_c"], k["x_t"], k["n_t"], method="newcomb", compare="diff", alpha=alpha
    )
    z, p = proportions_ztest([k["x_c"], k["x_t"]], [k["n_c"], k["n_t"]])
    return {
        **k,
        "churn_treatment": p_t,
        "churn_control": p_c,
        "reduction": p_c - p_t,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "z": float(z),
        "p_value": float(p),
        "relative_reduction": (p_c - p_t) / p_c if p_c else np.nan,
    }


def regression_adjusted(
    df: pd.DataFrame, covariates=("risk_score", "tenure_days", "login_days_30"), outcome: str = "y"
) -> dict:
    """Lin (2013) estimator: OLS of outcome on treatment, centered covariates and their interactions,
    with HC2 robust SEs. Unbiased-in-large-samples and never less precise asymptotically."""
    d = df.copy()
    d["treat"] = (d["arm"] == "treatment").astype(int)
    terms = []
    for c in covariates:
        d[f"{c}_c"] = d[c] - d[c].mean()
        terms += [f"{c}_c", f"treat:{c}_c"]
    fit = smf.ols(f"{outcome} ~ treat + " + " + ".join(terms), data=d).fit(cov_type="HC2")
    b, se = fit.params["treat"], fit.bse["treat"]
    unadj = smf.ols(f"{outcome} ~ treat", data=d).fit(cov_type="HC2")
    return {
        "reduction": float(-b),
        "se": float(se),
        "ci_low": float(-b - 1.96 * se),
        "ci_high": float(-b + 1.96 * se),
        "p_value": float(fit.pvalues["treat"]),
        "se_unadjusted": float(unadj.bse["treat"]),
        "variance_reduction": float(1 - (se / unadj.bse["treat"]) ** 2),
    }


def complier_effect(df: pd.DataFrame, itt: dict) -> dict:
    """Effect among accounts that actually engaged (CACE, Wald/IV estimator): ITT / reach rate.
    Valid because control accounts cannot receive outreach (one-sided non-compliance)."""
    reach = df.loc[df["arm"] == "treatment", "reached"].mean()
    return {
        "reach_rate": float(reach),
        "cace_reduction": itt["reduction"] / reach,
        "cace_ci_low": itt["ci_low"] / reach,
        "cace_ci_high": itt["ci_high"] / reach,
    }


def economics(
    itt: dict, cost_per_contact: float, value_per_save: float, n_boot: int = 20_000, seed: int = 0
) -> dict:
    """Cost per cancellation prevented (headline) and net value per contact (decision metric).

    Cost per save = cost / reduction is a ratio: when the CI of the reduction includes 0 its CI is
    unbounded, so the go / no-go decision uses net value per contact = reduction * value - cost,
    whose CI is a linear transform of the reduction CI.
    """
    red = itt["reduction"]
    rng = np.random.default_rng(seed)
    bt = rng.binomial(itt["n_t"], itt["churn_treatment"], n_boot) / itt["n_t"]
    bc = rng.binomial(itt["n_c"], itt["churn_control"], n_boot) / itt["n_c"]
    boot_red = bc - bt
    cps = np.where(boot_red > 0, cost_per_contact / np.where(boot_red > 0, boot_red, 1), np.inf)
    share_pos = float((boot_red > 0).mean())
    cps_ci = (
        float(np.percentile(cps, 2.5)),
        float(np.percentile(cps, 97.5)) if share_pos > 0.975 else float("inf"),
    )
    nv = lambda r: r * value_per_save - cost_per_contact  # noqa: E731
    return {
        "cost_per_contact": cost_per_contact,
        "value_per_save": value_per_save,
        "saves_per_100_contacts": 100 * red,
        "cost_per_save": cost_per_contact / red if red > 0 else float("inf"),
        "cost_per_save_ci": cps_ci,
        "net_value_per_contact": nv(red),
        "net_value_ci": (nv(itt["ci_low"]), nv(itt["ci_high"])),
        "net_value_per_100_contacts": 100 * nv(red),
        "break_even_reduction": cost_per_contact / value_per_save,
    }


def bayes_prob_exceeds(itt: dict, threshold: float, n_draws: int = 200_000, seed: int = 0) -> float:
    """P(reduction > threshold | data) with uniform Beta(1,1) priors on each arm's churn rate."""
    rng = np.random.default_rng(seed)
    pc = rng.beta(1 + itt["x_c"], 1 + itt["n_c"] - itt["x_c"], n_draws)
    pt = rng.beta(1 + itt["x_t"], 1 + itt["n_t"] - itt["x_t"], n_draws)
    return float(((pc - pt) > threshold).mean())


def decide(econ: dict) -> dict:
    """Pre-registered decision rule on net value per contact (95% CI)."""
    lo, hi = econ["net_value_ci"]
    if lo > 0:
        verdict = "SCALE: even the pessimistic end of the interval is profitable."
    elif hi < 0:
        verdict = "STOP: even the optimistic end of the interval loses money."
    elif econ["net_value_per_contact"] > 0:
        verdict = (
            "ITERATE: point estimate is profitable but the interval includes losses; "
            "keep the program at current capacity and extend or target better (uplift)."
        )
    else:
        verdict = "ITERATE / PAUSE: point estimate is not profitable; redesign the intervention."
    return {"net_value_ci_low": lo, "net_value_ci_high": hi, "verdict": verdict}


def heterogeneity(df: pd.DataFrame, by: str, alpha: float = 0.05) -> pd.DataFrame:
    """ITT reduction by a PRE-TREATMENT segment. Exploratory: many segments => many comparisons."""
    rows = []
    for seg, g in df.groupby(by, observed=True):
        if g["arm"].nunique() < 2 or len(g) < 50:
            continue
        r = itt_effect(g, alpha)
        rows.append(
            {
                by: seg,
                "n": len(g),
                "churn_control": r["churn_control"],
                "churn_treatment": r["churn_treatment"],
                "reduction": r["reduction"],
                "ci_low": r["ci_low"],
                "ci_high": r["ci_high"],
            }
        )
    return pd.DataFrame(rows)


def cumulative_looks(df: pd.DataFrame) -> pd.DataFrame:
    """What a weekly 'peek' would have shown. For illustration only: the pre-registered analysis
    is a single readout after the last enrollment week's outcome window closes."""
    rows = []
    for wk in sorted(df["assigned_week"].unique()):
        sub = df[df["assigned_week"] <= wk]
        r = itt_effect(sub)
        rows.append(
            {
                "through_week": wk,
                "n": len(sub),
                "reduction": r["reduction"],
                "ci_low": r["ci_low"],
                "ci_high": r["ci_high"],
                "p_value": r["p_value"],
            }
        )
    return pd.DataFrame(rows)
