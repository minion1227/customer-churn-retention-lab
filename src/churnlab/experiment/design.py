"""Pre-registered experiment design: minimum worthwhile effect, sample size and duration."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


def break_even_reduction(cost_per_contact: float, value_per_save: float) -> float:
    """Absolute churn reduction at which outreach pays for itself: cost / value."""
    return cost_per_contact / value_per_save


def n_per_arm(
    p_control: float, reduction: float, alpha: float = 0.05, power: float = 0.80, ratio: float = 1.0
) -> tuple[int, int]:
    """Sample size for a two-sided two-proportion test (Cohen's h, normal approximation).

    Returns (n_treatment, n_control) where n_control = ratio * n_treatment.
    """
    if not 0 < reduction < p_control:
        raise ValueError(
            f"a {reduction:.1%} reduction is impossible from a {p_control:.1%} baseline"
        )
    h = abs(proportion_effectsize(p_control, p_control - reduction))
    n1 = NormalIndPower().solve_power(
        effect_size=h, alpha=alpha, power=power, ratio=ratio, alternative="two-sided"
    )
    return math.ceil(n1), math.ceil(n1 * ratio)


def mde_for_n(
    p_control: float, n_treat: int, alpha: float = 0.05, power: float = 0.80, ratio: float = 1.0
) -> float:
    """Smallest absolute reduction detectable with n_treat treated accounts."""
    h = NormalIndPower().solve_power(
        nobs1=n_treat, alpha=alpha, power=power, ratio=ratio, alternative="two-sided"
    )
    # invert Cohen's h: h = 2 asin(sqrt(p0)) - 2 asin(sqrt(p1))
    # clamp at 0: with too few accounts only eliminating churn entirely would be detectable
    p1 = math.sin(max(math.asin(math.sqrt(p_control)) - h / 2, 0.0)) ** 2
    return p_control - p1


def weeks_needed(n_treat: int, treat_per_week: int, horizon_days: int = 30) -> dict[str, float]:
    enroll = n_treat / treat_per_week
    return {"enrollment_weeks": enroll, "readout_weeks": enroll + horizon_days / 7}


def design_table(
    p_control: float,
    treat_per_week: int,
    alpha: float = 0.05,
    reductions=(0.02, 0.03, 0.04, 0.05),
    powers=(0.8, 0.9),
    ratios=(1.0, 2.0),
) -> pd.DataFrame:
    rows = []
    # a reduction at or above the baseline would need negative churn (small worlds hit this)
    for r in (r for r in reductions if r < p_control):
        for pw in powers:
            for ratio in ratios:
                n1, n2 = n_per_arm(p_control, r, alpha, pw, ratio)
                w = weeks_needed(n1, treat_per_week)
                rows.append(
                    {
                        "reduction_pp": round(100 * r, 1),
                        "power": pw,
                        "control_to_treat": ratio,
                        "n_treatment": n1,
                        "n_control": n2,
                        "enrollment_weeks": round(w["enrollment_weeks"], 1),
                        "weeks_to_readout": round(w["readout_weeks"], 1),
                    }
                )
    return pd.DataFrame(rows)


def mde_over_time(
    p_control: float, treat_per_week: int, weeks=range(4, 53, 4), alpha=0.05, power=0.8, ratio=1.0
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "weeks": w,
                "n_treatment": w * treat_per_week,
                "mde_pp": 100 * mde_for_n(p_control, w * treat_per_week, alpha, power, ratio),
            }
            for w in weeks
        ]
    )


THRESHOLD_GRID = (0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)


def dry_run(
    history: pd.DataFrame, scores: np.ndarray, pool_size: int, thresholds=THRESHOLD_GRID
) -> pd.DataFrame:
    """Replay the sticky, threshold-based enrollment on recent weeks whose labels have closed
    (no outreach happened then). For each risk threshold: how many NEW accounts qualify per week
    (excluding the first week's backlog) and what their 30-day churn was = the expected control
    rate. This is the planning baseline: it already reflects that re-scored accounts are never
    re-enrolled, so the pool does not stay as risky as a fresh top-N list."""
    h = history.assign(_s=scores)
    h = h[h["in_dunning"] == 0]
    rows = []
    for thr in thresholds:
        seen: set = set()
        sizes, ys = [], []
        for _, g in h.groupby("scoring_date", sort=True):
            e = g[(g["_s"] >= thr) & ~g["account_id"].isin(seen)]
            e = e.sort_values("_s", ascending=False).head(pool_size)
            seen |= set(e["account_id"])
            sizes.append(len(e))
            ys += e["churn_30d"].tolist()
        rows.append(
            {
                "threshold": thr,
                "first_week_cohort": sizes[0],
                "new_per_week": float(np.mean(sizes[1:])),
                "min_per_week": int(min(sizes[1:])),
                "control_churn": float(np.mean(ys)) if ys else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(dr: pd.DataFrame, pool_size: int) -> pd.Series:
    """Highest threshold whose weekly flow of new eligible accounts fills ~90% of the cohort
    (2 x capacity); otherwise the lowest threshold in the grid."""
    ok = dr[dr["new_per_week"] >= 0.9 * pool_size]
    return ok.iloc[-1] if len(ok) else dr.iloc[0]


def build_design(
    exp_cfg: dict,
    horizon_days: int = 30,
    p0: float | None = None,
    treated_per_week: float | None = None,
) -> dict:
    p0 = float(p0 if p0 is not None else exp_cfg["baseline_churn"])
    tpw = float(treated_per_week or exp_cfg["treat_per_week"])
    mde = float(exp_cfg["mde_pp"])
    be = break_even_reduction(exp_cfg["cost_per_contact"], exp_cfg["value_per_save"])
    n1, n2 = n_per_arm(p0, mde, exp_cfg["alpha"], exp_cfg["power"])
    w = weeks_needed(n1, tpw, horizon_days)
    return {
        "expected_treated_per_week": tpw,
        "baseline_churn": p0,
        "mde_reduction": mde,
        "break_even_reduction": be,
        "mde_vs_break_even": "MDE above break-even: a detectable effect would also be profitable"
        if mde > be
        else "MDE below break-even: even a detectable effect might not pay",
        "alpha": exp_cfg["alpha"],
        "power": exp_cfg["power"],
        "cohens_h": float(abs(proportion_effectsize(p0, p0 - mde))),
        "n_treatment": n1,
        "n_control": n2,
        "enrollment_weeks": w["enrollment_weeks"],
        "weeks_to_readout": w["readout_weeks"],
        "planned_enrollment_weeks": exp_cfg["enrollment_weeks"],
        "planned_n_per_arm": int(exp_cfg["enrollment_weeks"] * tpw),
        # The MDE above is an intent-to-treat effect (per ASSIGNED account). If instead the
        # 3 pp were the effect per REACHED account, the ITT effect shrinks by the reach rate and
        # the required sample grows by roughly 1 / reach_rate^2.
        "n_treatment_if_mde_were_per_reached_account": n_per_arm(
            p0, mde * float(exp_cfg["reach_rate"]), exp_cfg["alpha"], exp_cfg["power"]
        )[0],
    }


# --------------------------------------------------------------------------- decision-rule power
def _wilson(x: np.ndarray, n: float, z: float) -> tuple[np.ndarray, np.ndarray]:
    p = x / n
    den = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return mid - half, mid + half


def newcombe_reduction_ci(
    x_c: np.ndarray, n_c: float, x_t: np.ndarray, n_t: float, alpha: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Newcombe (hybrid Wilson) CI for p_control - p_treatment: the interval the readout
    uses (statsmodels `method="newcomb"`), fast enough for tens of thousands of simulated trials."""
    from scipy import stats

    z = stats.norm.ppf(1 - alpha / 2)
    pc, pt = x_c / n_c, x_t / n_t
    lc, uc = _wilson(x_c, n_c, z)
    lt, ut = _wilson(x_t, n_t, z)
    d = pc - pt
    return d - np.sqrt((pc - lc) ** 2 + (ut - pt) ** 2), d + np.sqrt(
        (uc - pc) ** 2 + (pt - lt) ** 2
    )


def decision_probabilities(
    p0: float,
    n_t: int,
    n_c: int,
    true_reduction: float,
    break_even: float,
    alpha: float = 0.05,
    n_sims: int = 20_000,
    seed: int = 0,
) -> dict[str, float]:
    """How often the pre-registered rule says SCALE / ITERATE / STOP when the true ITT reduction is
    `true_reduction`. SCALE needs the lower 95% bound of the reduction above break-even (= net value
    per assigned account > 0); STOP needs the upper bound below it. `significant` is the usual power:
    the interval excludes zero on the positive side."""
    rng = np.random.default_rng(seed)
    p1 = min(max(p0 - true_reduction, 0.0), 1.0)
    xc = rng.binomial(n_c, p0, n_sims).astype(float)
    xt = rng.binomial(n_t, p1, n_sims).astype(float)
    lo, hi = newcombe_reduction_ci(xc, n_c, xt, n_t, alpha)
    scale, stop = lo > break_even, hi < break_even
    return {
        "true_reduction_pp": round(100 * true_reduction, 2),
        "p_scale": float(scale.mean()),
        "p_iterate": float((~scale & ~stop).mean()),
        "p_stop": float(stop.mean()),
        "p_significant_vs_zero": float((lo > 0).mean()),
    }


def n_per_arm_for_decision(
    p0: float, true_reduction: float, break_even: float, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Accounts per arm (1:1) so the rule says SCALE with probability `power` when the true reduction
    is `true_reduction`: the test is against break-even, not against zero. Infinite at or below it."""
    from scipy import stats

    margin = true_reduction - break_even
    if margin <= 0:
        return float("inf")
    p1 = p0 - true_reduction
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(math.ceil(z**2 * (p0 * (1 - p0) + p1 * (1 - p1)) / margin**2))


def decision_power_table(
    p0: float,
    n_t: int,
    n_c: int,
    break_even: float,
    treated_per_week: float,
    reductions=(0.0, 0.01, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06),
    alpha: float = 0.05,
    n_sims: int = 20_000,
    seed: int = 0,
) -> pd.DataFrame:
    """P(scale / iterate / stop) at the achieved sample size across true effects, plus the sample
    size and enrollment time the profitability rule would need for 80% P(scale)."""
    rows = []
    for i, r in enumerate(reductions):
        d = decision_probabilities(p0, n_t, n_c, r, break_even, alpha, n_sims, seed + i)
        need = n_per_arm_for_decision(p0, r, break_even, alpha)
        d["n_per_arm_for_80pct_scale"] = need
        d["enrollment_weeks_needed"] = need / treated_per_week if math.isfinite(need) else need
        rows.append(d)
    return pd.DataFrame(rows)
