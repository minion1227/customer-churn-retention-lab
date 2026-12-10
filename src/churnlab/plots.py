"""Static (matplotlib/seaborn) and interactive (plotly) charts used in the reports."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

# Headless backend for the CLI/CI; keep the notebook's inline backend when running under IPython.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

PALETTE = {
    "usage_drop_rule": "#8c8c8c",
    "logistic_regression": "#4C72B0",
    "decision_tree": "#937860",
    "random_forest": "#55A868",
    "xgboost": "#C44E52",
    "mlp_torch": "#8172B3",
    "random": "#cccccc",
}
LABELS = {
    "usage_drop_rule": "Usage-drop rule",
    "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree (depth-limited)",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
    "mlp_torch": "MLP (PyTorch)",
}

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def weekly_precision(
    weekly: pd.DataFrame, k: int, path: Path, labels: dict[str, str] | None = None
) -> Path:
    labels = {**LABELS, **(labels or {})}
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name in ["usage_drop_rule", "logistic_regression", "random_forest", "xgboost"]:
        w = weekly[weekly["model"] == name]
        if len(w):
            ax.plot(
                w["scoring_date"],
                w["precision_at_k"] * 100,
                marker="o",
                lw=2 if name == "xgboost" else 1.3,
                color=PALETTE[name],
                label=labels[name],
            )
    base = weekly[weekly["model"] == "usage_drop_rule"]
    ax.plot(
        base["scoring_date"],
        base["base_rate"] * 100,
        ls="--",
        color="#999",
        label="Random list (base rate)",
    )
    ax.set_ylabel(f"Churners in the top {k} (%)")
    ax.set_title(f"Hits per {k} calls, each test Monday")
    ax.legend(fontsize=8, ncol=2)
    return _save(fig, path)


def gains(curves: dict[str, pd.DataFrame], k: int, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, c in curves.items():
        ax.plot(
            c["k"], c["cum_hits"], color=PALETTE.get(name, "#333"), label=LABELS.get(name, name)
        )
    ax.axvline(k, color="#333", ls=":", lw=1)
    ax.text(k + 5, ax.get_ylim()[1] * 0.05, f"capacity = {k}", fontsize=8)
    ax.set_xlabel("Accounts contacted (ranked list, one test week, averaged)")
    ax.set_ylabel("Churners reached")
    ax.set_title("Cumulative gains")
    ax.legend(fontsize=8)
    return _save(fig, path)


def segment_bars(seg: pd.DataFrame, by: str, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    m = seg.melt(
        id_vars=by,
        value_vars=["share_of_churners", "share_of_list"],
        var_name="measure",
        value_name="share",
    )
    m["measure"] = m["measure"].map(
        {"share_of_churners": "share of all churners", "share_of_list": "share of top-100 slots"}
    )
    sns.barplot(data=m, x=by, y="share", hue="measure", ax=ax, palette=["#4C72B0", "#C44E52"])
    ax.set_ylabel("share")
    ax.set_xlabel("")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=15)
    return _save(fig, path)


def importance(imp: pd.Series, path: Path, top: int = 12) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    s = imp.head(top)[::-1]
    ax.barh(s.index, s.values, color="#C44E52")
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title("What drives the XGBoost risk score (test weeks)")
    return _save(fig, path)


def calibration(tab: pd.DataFrame, path: Path) -> Path:
    """Reliability on score-percentile bands that resolve the tail; log axes so 0.5% and 50% both read."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    lo = min(tab["pred"].min(), tab["obs"].min()) * 0.8
    hi = max(tab["pred"].max(), tab["obs"].max()) * 1.2
    ax.plot([lo, hi], [lo, hi], color="#c2c2c2", lw=1)
    ax.plot(tab["pred"], tab["obs"], marker="o", color="#257de0", lw=2)
    for _, r in tab.iterrows():
        ax.annotate(
            r["band"],
            (r["pred"], r["obs"]),
            textcoords="offset points",
            xytext=(6, -10),
            fontsize=7,
            color="#666",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("predicted 30-day churn probability")
    ax.set_ylabel("observed churn rate")
    ax.set_title("Calibration by score percentile (experiment weeks)")
    return _save(fig, path)


def experiment_ci(itt: dict, adj: dict, truth: float, break_even: float, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3))
    rows = [
        ("Unadjusted ITT (Newcombe)", itt["reduction"], itt["ci_low"], itt["ci_high"]),
        ("Covariate-adjusted ITT (Lin, HC2)", adj["reduction"], adj["ci_low"], adj["ci_high"]),
    ]
    for i, (_lab, est, lo, hi) in enumerate(rows):
        ax.errorbar(
            est * 100,
            i,
            xerr=[[100 * (est - lo)], [100 * (hi - est)]],
            fmt="o",
            color="#4C72B0",
            capsize=5,
        )
        ax.text(
            hi * 100 + 0.2,
            i,
            f"{est * 100:.1f} pp [{lo * 100:.1f}, {hi * 100:.1f}]",
            va="center",
            fontsize=8,
        )
    ax.axvline(0, color="#333", lw=1)
    ax.axvline(
        break_even * 100,
        color="#C44E52",
        ls="--",
        lw=1,
        label=f"break-even ({break_even * 100:.1f} pp)",
    )
    ax.axvline(
        truth * 100,
        color="#55A868",
        ls=":",
        lw=1.5,
        label=f"true simulated effect ({truth * 100:.1f} pp)",
    )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("Reduction in 30-day churn (percentage points)")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, path)


def decision_power(
    table: pd.DataFrame, n_per_arm: int, break_even: float, path: Path, mde: float | None = None
) -> Path:
    """How often the pre-registered rule fires at the achieved sample size, by true effect."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = table["true_reduction_pp"]
    series = [
        ("p_significant_vs_zero", "CI excludes 0 (usual power)", "#8c8c8c", "--"),
        ("p_scale", "SCALE: lower bound > break-even", "#4C72B0", "-"),
        ("p_stop", "STOP: upper bound < break-even", "#DD8452", "-"),
    ]
    for col, lab, color, ls in series:
        ax.plot(x, 100 * table[col], color=color, ls=ls, lw=2, marker="o", ms=4)
        ax.text(
            x.iloc[-1] + 0.1, 100 * table[col].iloc[-1], lab, color="#333", fontsize=8, va="center"
        )
    ax.axvline(100 * break_even, color="#333", lw=1, ls=":")
    ax.text(100 * break_even, 103, f"break-even {100 * break_even:.1f} pp", ha="center", fontsize=8)
    if mde is not None:
        row = table.loc[(table["true_reduction_pp"] - 100 * mde).abs().idxmin()]
        ax.annotate(
            f"P(scale) at {100 * mde:.0f} pp = {100 * row['p_scale']:.0f}%",
            (row["true_reduction_pp"], 100 * row["p_scale"]),
            xytext=(10, 25),
            textcoords="offset points",
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": "#333", "lw": 0.8},
        )
    ax.set_xlim(x.min() - 0.2, x.max() + 3.2)
    ax.set_ylim(-3, 110)
    ax.set_xlabel("True reduction in 30-day churn (pp)")
    ax.set_ylabel("Share of simulated trials (%)")
    ax.set_title(f"Decision rule at the achieved sample size ({n_per_arm:,} per arm)", fontsize=10)
    return _save(fig, path)


def cumulative_looks(looks: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.fill_between(
        looks["through_week"],
        looks["ci_low"] * 100,
        looks["ci_high"] * 100,
        alpha=0.25,
        color="#4C72B0",
    )
    ax.plot(looks["through_week"], looks["reduction"] * 100, color="#4C72B0")
    ax.axhline(0, color="#333", lw=1)
    ax.set_ylabel("reduction (pp), 95% CI")
    ax.set_title("What weekly peeking would show (decision is made only at the planned readout)")
    return _save(fig, path)


def plotly_dashboard(weekly: pd.DataFrame, path: Path) -> Path:
    import plotly.express as px

    fig = px.line(
        weekly,
        x="scoring_date",
        y="precision_at_k",
        color="model",
        markers=True,
        title="Precision@100 by test week (interactive)",
        labels={"precision_at_k": "precision@100", "scoring_date": "scoring Monday"},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path, include_plotlyjs="cdn")
    return path
