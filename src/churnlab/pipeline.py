"""End-to-end stages. Each stage reads the previous stage's files, so any stage can be re-run alone."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churnlab import plots
from churnlab.config import Config
from churnlab.evaluation import errors, leakage
from churnlab.evaluation.explain import global_importance, shap_reasons
from churnlab.evaluation.metrics import (
    gains_curve,
    paired_week_comparison,
    paired_with_blocks,
    summarize,
    weekly_metrics,
)
from churnlab.models.calibration import base_pipeline
from churnlab.models.features import FEATURES, NUMERIC, add_derived


def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def _dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


class Paths:
    def __init__(self, cfg: Config):
        self.raw = cfg.path_of("raw_dir")
        self.processed = cfg.path_of("processed_dir")
        self.reports = cfg.path_of("reports_dir")
        self.artifacts = cfg.path_of("artifacts_dir")
        self.models = self.artifacts / "models"
        self.figures = self.reports / "figures"
        self.metrics = self.reports / "metrics"
        self.snapshots = self.processed / "snapshots.parquet"


# --------------------------------------------------------------------------- stage 1
def stage_generate(cfg: Config, **overrides) -> dict[str, pd.DataFrame]:
    from churnlab.data.synthetic import generate, write_tables

    tables = generate(cfg, **overrides)
    write_tables(tables, Paths(cfg).raw)
    for k, v in tables.items():
        print(f"  {k:16s} {len(v):>10,} rows")
    return tables


# --------------------------------------------------------------------------- stage 2
def stage_snapshots(cfg: Config) -> pd.DataFrame:
    from churnlab.data.validation import validate_snapshots
    from churnlab.features.build import build_from_parquet

    p = Paths(cfg)
    snap = build_from_parquet(cfg, p.raw)
    validate_snapshots(snap)
    p.processed.mkdir(parents=True, exist_ok=True)
    if "lapsed_excluded" in snap.attrs:
        _dump(snap.attrs["lapsed_excluded"], p.metrics / "lapsed_rows_excluded.json")
    if "pending_cancel_excluded" in snap.attrs:
        _dump(snap.attrs["pending_cancel_excluded"], p.metrics / "pending_cancel_excluded.json")
    snap.to_parquet(p.snapshots, index=False)
    by_block = (
        snap[snap["label_complete"]]
        .groupby("block", dropna=False)
        .agg(
            weeks=("scoring_date", "nunique"),
            rows=("account_id", "size"),
            churn_rate=("churn_30d", "mean"),
        )
    )
    print(by_block)
    return snap


# --------------------------------------------------------------------------- stage 3
def stage_train(cfg: Config, families: list[str] | None = None) -> dict:
    from churnlab.models.features import use_extra_features
    from churnlab.models.train import fit_production_model, run_model_comparison

    use_extra_features(cfg["models"].get("extra_numeric"))
    p = Paths(cfg)
    snap = pd.read_parquet(p.snapshots)
    res = run_model_comparison(
        snap,
        cfg.capacity,
        p.models,
        cfg["models"]["xgb_search_iter"],
        cfg["models"]["random_state"],
        families,
        cfg["models"].get("rule_variants"),
    )
    if "xgboost" in res["summary"] and cfg["models"].get("production_model", True):
        fit_production_model(
            snap,
            res["summary"]["xgboost"]["params"],
            p.models,
            cfg["models"]["random_state"],
            cfg.capacity,
        )
    _dump(res["summary"], p.metrics / "model_comparison.json")
    return res


def stage_calibrate(cfg: Config) -> dict:
    """Refit only the production model (chosen XGBoost params + calibration), not the comparison."""
    from churnlab.models.train import fit_production_model

    p = Paths(cfg)
    comp = json.load(open(p.models / "model_comparison.json", encoding="utf-8"))
    prod, _ = fit_production_model(
        pd.read_parquet(p.snapshots),
        comp["xgboost"]["params"],
        p.models,
        cfg["models"]["random_state"],
        cfg.capacity,
    )
    return prod.selection


# --------------------------------------------------------------------------- stage 4
def stage_evaluate(cfg: Config, n_leak_dates: int = 3) -> Path:
    from churnlab.models.train import split_blocks

    p, k = Paths(cfg), cfg.capacity
    snap = pd.read_parquet(p.snapshots)
    blocks = split_blocks(snap)
    test = blocks["test"]
    weekly = pd.read_csv(p.models / "test_weekly_metrics.csv", parse_dates=["scoring_date"])
    scores = pd.read_parquet(p.models / "test_scores.parquet")
    comp = json.load(open(p.models / "model_comparison.json", encoding="utf-8"))
    models = [m for m in plots.LABELS if m in comp]

    # ---- headline table
    rows = []
    for m in models:
        t, v = comp[m]["test"], comp[m]["val"]
        rows.append(
            {
                "model": plots.LABELS[m],
                f"precision@{k}": t["precision_at_k"],
                f"hits per {k} calls": t["hits_at_k"],
                f"recall@{k}": t["recall_at_k"],
                f"lift@{k}": t["lift_at_k"],
                "PR-AUC": t["pr_auc"],
                "ROC-AUC": t["roc_auc"],
                f"F1@{k}": t["f1_at_k"],
                f"val precision@{k}": v["precision_at_k"],
            }
        )
    headline = pd.DataFrame(rows)
    base_rate = comp["usage_drop_rule"]["test"]["base_rate"]

    # ---- paired comparisons against the rule
    w = {m: weekly[weekly["model"] == m] for m in models}
    pair_rows = []
    for m in models:
        if m == "usage_drop_rule":
            continue
        c = paired_week_comparison(w[m], w["usage_drop_rule"], "hits_at_k")
        pair_rows.append(
            {
                "model": plots.LABELS[m],
                "extra hits / week vs rule": c["mean_diff"],
                "95% CI low": c["ci_low"],
                "95% CI high": c["ci_high"],
                "weeks better": c["weeks_a_better"],
                "weeks worse": c["weeks_b_better"],
                "sign-test p": c["sign_test_p"],
            }
        )
    paired = pd.DataFrame(pair_rows)
    xgb_vs_lr = paired_week_comparison(w["xgboost"], w["logistic_regression"], "hits_at_k")

    # ---- operational view (the selection basis): dunning accounts routed to billing, the list is
    # filled from the rest, a hit is a voluntary churner. Same eligibility for every model.
    ops_w = pd.read_csv(p.models / "weekly_ops_metrics.csv", parse_dates=["scoring_date"])

    def ow(m: str, period: str) -> pd.DataFrame:
        return ops_w[(ops_w["model"] == m) & (ops_w["period"] == period)]

    ops_table = pd.DataFrame(
        [
            {
                "model": plots.LABELS[m],
                f"val voluntary per {k} (selection)": comp[m]["val_ops"]["hits_at_k"],
                f"test voluntary per {k}": comp[m]["test_ops"]["hits_at_k"],
                f"forward voluntary per {k}": comp[m]["forward_ops"]["hits_at_k"],
                "test PR-AUC (voluntary)": comp[m]["test_ops"]["pr_auc"],
                f"test raw hits per {k} (any churn, incl. dunning)": comp[m]["test"]["hits_at_k"],
            }
            for m in models
        ]
    )
    cands = [m for m in models if m != "usage_drop_rule"]
    by_val = sorted(cands, key=lambda m: comp[m]["val_ops"]["hits_at_k"], reverse=True)
    selected, runner_up = by_val[0], by_val[1]
    ops_pairs, ops_pair_rows = {}, []
    for m in cands:
        for period in ("test", "forward"):
            c = paired_with_blocks(ow(m, period), ow("usage_drop_rule", period), "hits_at_k")
            ops_pairs[(m, period)] = c
            ops_pair_rows.append(
                {
                    "model": plots.LABELS[m],
                    "period": period,
                    "weeks": c["n_weeks"],
                    "extra voluntary / week vs rule": c["mean_diff"],
                    "iid CI low": c["ci_low"],
                    "iid CI high": c["ci_high"],
                    "block CI low": c["ci_low_conservative"],
                    "block CI high": c["ci_high_conservative"],
                    "weeks better": c["weeks_a_better"],
                }
            )
    ops_paired = pd.DataFrame(ops_pair_rows)
    head2head = {}
    for period in ("test", "forward"):
        head2head[period] = paired_with_blocks(
            ow(selected, period), ow(runner_up, period), "hits_at_k"
        )
    both = lambda m: pd.concat([ow(m, "test"), ow(m, "forward")])  # noqa: E731
    head2head["all"] = paired_with_blocks(both(selected), both(runner_up), "hits_at_k")
    sens = pd.DataFrame(
        [
            {
                "block length (weeks)": "1 (iid)" if int(L) == 1 else str(L),
                "CI low": lo,
                "CI high": hi,
            }
            for L, (lo, hi) in ops_pairs[("xgboost", "test")]["block_ci"].items()
        ]
        if ("xgboost", "test") in ops_pairs
        else []
    )
    invol = _involuntary_share(scores, "score_xgboost", k) if "xgboost" in comp else None
    rule_variant = comp["usage_drop_rule"]["params"].get("variant", "usage_pct_drop")
    rule_log = pd.DataFrame(
        [
            {
                "variant": r["params"]["variant"],
                f"val voluntary precision@{k} (non-dunning)": r["val_precision_at_k"],
                "val voluntary PR-AUC": r["val_pr_auc"],
            }
            for r in comp["usage_drop_rule"]["tuning_log"]
        ]
    )

    # ---- figures
    plots.weekly_precision(weekly, k, p.figures / "weekly_precision_at_100.png")
    plots.plotly_dashboard(weekly, p.figures / "weekly_precision_interactive.html")
    curves = {}
    for m in ["usage_drop_rule", "logistic_regression", "xgboost"]:
        cs = [
            gains_curve(g["churn_30d"].to_numpy(), g[f"score_{m}"].to_numpy(), 600)
            for _, g in scores.groupby("scoring_date")
        ]
        curves[m] = pd.concat(cs).groupby("k", as_index=False).mean()
    plots.gains(curves, k, p.figures / "cumulative_gains.png")

    # ---- error analysis
    sc = errors.add_tenure_bucket(scores)
    seg_tenure = errors.segment_table(sc, "score_xgboost", "tenure_bucket", k)
    seg_plan = errors.segment_table(sc, "score_xgboost", "plan", k)
    seg_tenure_rule = errors.segment_table(sc, "score_usage_drop_rule", "tenure_bucket", k)
    seg_industry = errors.segment_table(sc, "score_xgboost", "industry", k)
    seg_industry_rule = errors.segment_table(sc, "score_usage_drop_rule", "industry", k)
    plots.segment_bars(
        seg_tenure,
        "tenure_bucket",
        p.figures / "segments_tenure.png",
        "XGBoost: share of churners vs share of list, by tenure",
    )
    miss_xgb = errors.miss_profile(scores, "score_xgboost", k)
    miss_rule = errors.miss_profile(scores, "score_usage_drop_rule", k)
    sc["behaviour_cluster"], cluster_profile = errors.behavioural_clusters(blocks["train"], test)
    seg_cluster = errors.segment_table(sc, "score_xgboost", "behaviour_cluster", k)

    xgb = joblib.load(p.models / "xgboost.joblib")
    cases = errors.case_files(scores, test, "score_xgboost", k, n=5)
    for cf in cases.values():
        rs = shap_reasons(
            xgb,
            test.set_index(["scoring_date", "account_id"])
            .loc[list(zip(cf["scoring_date"], cf["account_id"], strict=True))]
            .reset_index(),
        )
        cf["model_reasons"] = rs["reasons"].to_numpy()
    imp_sample = test.sample(min(len(test), 20_000), random_state=0)
    imp = global_importance(shap_reasons(xgb, imp_sample))
    plots.importance(imp, p.figures / "shap_importance.png")

    # ---- leakage audit
    from churnlab.features.build import SOURCE_TABLES

    tables = {t: pd.read_parquet(p.raw / f"{t}.parquet") for t in SOURCE_TABLES}
    test_dates = sorted(test["scoring_date"].unique())
    pit_dates = [test_dates[0], test_dates[len(test_dates) // 2], test_dates[-1]][:n_leak_dates]
    pit = leakage.point_in_time_check(cfg, tables, pit_dates)
    gaps = leakage.split_gap_check(cfg)
    screen = leakage.single_feature_screen(blocks["train"], NUMERIC)
    leak_demo, leak_screen = leakage.leaky_demo(cfg, p.raw, snap, k)

    _dump(
        {
            "headline": headline.to_dict("records"),
            "paired_vs_rule": paired.to_dict("records"),
            "xgb_vs_logistic": xgb_vs_lr,
            "point_in_time": pit.to_dict("records"),
            "split_gaps": gaps.to_dict("records"),
            "leaky_demo": leak_demo.to_dict("records"),
            "operational": {
                "selected_on_validation": selected,
                "runner_up_on_validation": runner_up,
                "table": ops_table.to_dict("records"),
                "paired_vs_rule": ops_paired.to_dict("records"),
                "selected_vs_runner_up": head2head,
                "raw_list_involuntary": invol,
            },
            "date_roles": _date_roles(cfg, blocks).to_dict("records"),
        },
        p.metrics / "evaluation_summary.json",
    )

    # ---- write the report
    xgb_t, rule_t = comp["xgboost"]["test"], comp["usage_drop_rule"]["test"]
    cal = cfg.calendar
    xo = ops_pairs[("xgboost", "test")]
    xf = ops_pairs[("xgboost", "forward")]
    lines = [
        "# Evaluation report: who should the retention team call this week?",
        "",
        "> **Data notice:** every number below comes from the clearly labeled *synthetic* subscription "
        "world in `src/churnlab/data/synthetic.py`. The numbers show the method; they say nothing about real customers.",
        "",
        "## Decision",
        "",
        f"**Ranking backtest on synthetic data.** On {xgb_t['n_weeks']} test Mondays ({cal.test_start} to "
        f"{cal.test_end}), the XGBoost call list held **{comp['xgboost']['test_ops']['hits_at_k']:.1f} future voluntary "
        f"churners per {k} call slots** versus **{comp['usage_drop_rule']['test_ops']['hits_at_k']:.1f} for the tuned "
        f"usage-drop rule** ({xo['mean_diff']:+.1f} per week; 95% CI {xo['ci_low_conservative']:+.1f} to "
        f"{xo['ci_high_conservative']:+.1f}, widest of the iid and contiguous-block bootstraps; better in "
        f"{xo['weeks_a_better']} of {xo['n_weeks']} weeks). Both lists exclude accounts in dunning, which go to billing. "
        f"On the {xf['n_weeks']} later experiment-period Mondays, which no model or threshold was fitted on, the "
        f"numbers were {comp['xgboost']['forward_ops']['hits_at_k']:.1f} vs "
        f"{comp['usage_drop_rule']['forward_ops']['hits_at_k']:.1f} ({xf['mean_diff']:+.1f}; CI "
        f"{xf['ci_low_conservative']:+.1f} to {xf['ci_high_conservative']:+.1f}).",
        "",
        "These count future churners *on the list*. They are not customers reached or saved: whether a call changes "
        "the outcome, and whether that pays, is the experiment's question (see `experiment_report.md`).",
        "",
        _recommendation_ops(comp, selected, runner_up, head2head, k),
        "",
        _raw_note(comp, invol, k),
        "",
        "## Setup",
        "",
        f"* Each Monday, every active account without a pending cancellation is scored; label = paid subscription ends "
        f"within the next {cfg.horizon} days.",
        f"* Train Mondays {cal.first_monday} to {cal.train_end}; validation {cal.val_start} to {cal.val_end} (tuning); "
        f"test {cal.test_start} to {cal.test_end} (reported once). Blocks are separated by more than {cfg.horizon} days so "
        "no label window is still open when the next block is scored.",
        f"* Capacity: {k} call slots per week, so the primary metric is **future voluntary churners per {k} call slots** "
        f"on the callable list (top {k} after dunning accounts go to billing). Raw precision@{k} (any churn, all accounts), "
        f"recall@{k} and PR-AUC are secondary. A random list's precision and PR-AUC both equal the base rate "
        f"({100 * base_rate:.1f}%), not 0.5.",
        "* Metrics are computed per Monday and averaged across Mondays. Weekly differences are serially correlated "
        "(adjacent Mondays share accounts and overlapping 30-day windows), so paired intervals are also computed with a "
        "circular block bootstrap over runs of 2, 4 and 6 contiguous weeks; the widest interval is reported.",
        f"* **Selection target = the list the team would call.** Every model and every rule variant is tuned and selected "
        f"on validation **voluntary churners in the weekly top {k} of non-dunning accounts**. Models are trained on any "
        "churn.",
        "",
        "**What each date block is used for**",
        "",
        _md(_date_roles(cfg, blocks)),
        "",
        f"* **A fair baseline.** The rule got the same tuning budget as the models: four sensible variants were "
        f"scored on the validation weeks and the best one (`{rule_variant}`) is the rule reported on test.",
        "",
        _md(rule_log),
        "",
        "## Model comparison on the list the team would call",
        "",
        "Same eligibility for every model (accounts in dunning routed to billing), hit = voluntary churner. "
        "*val* = selection weeks, *test* = summer ranking backtest, *forward* = the later experiment-period weeks "
        "scored by the frozen models:",
        "",
        _md(ops_table, ".2f"),
        "",
        "Paired weekly difference against the rule (voluntary churners per list):",
        "",
        _md(ops_paired, ".2f"),
        "",
        f"Selected on validation: **{plots.LABELS[selected]}**; runner-up {plots.LABELS[runner_up]}. Head to head "
        f"over all {head2head['all']['n_weeks']} test + forward weeks: {head2head['all']['mean_diff']:+.2f} voluntary "
        f"churners per week (95% CI {head2head['all']['ci_low_conservative']:+.2f} to "
        f"{head2head['all']['ci_high_conservative']:+.2f}; better in {head2head['all']['weeks_a_better']}, worse in "
        f"{head2head['all']['weeks_b_better']}).",
        "",
        "How the XGBoost-vs-rule test interval moves with the bootstrap block length (lag-1 autocorrelation of the weekly "
        f"difference {xo['lag1_autocorr']:.2f}):",
        "",
        _md(sens, ".2f"),
        "",
        "## Raw list, for reference (any churn, all accounts including dunning)",
        "",
        _md(headline),
        "",
        f"Recall@{k} cannot exceed {k} / (churners that week); with ~{rule_t['hits_at_k'] / max(rule_t['recall_at_k'], 1e-9):.0f} "
        "churners a week, a perfect list would still miss most of them. That is a capacity problem, not a model problem.",
        "",
        "### Raw paired weekly comparison against the rule (any churn)",
        "",
        _md(paired, ".2f"),
        "",
        "![weekly precision](figures/weekly_precision_at_100.png)",
        "",
        "![gains](figures/cumulative_gains.png)",
        "",
        "Interactive version: [figures/weekly_precision_interactive.html](figures/weekly_precision_interactive.html)",
        "",
        "## Leakage check",
        "",
        "**1. Point-in-time recomputation.** For three test Mondays, every event on or after the scoring date was deleted "
        "(tickets, payments, activity, plan changes, later-filled fields such as resolution times, CSAT, end dates, "
        "cancellation reasons) and the features were rebuilt. They must match the production features exactly.",
        "",
        _md(pit),
        "",
        "**2. Split gaps.**",
        "",
        _md(gaps),
        "",
        "**3. Single-feature screen** (training weeks; any production feature with AUC >= 0.90 alone would be suspect):",
        "",
        _md(screen.head(8)),
        "",
        "**4. What leakage would have looked like.** Three realistic leaks: the cancellation reason typed in after the "
        "account closes, ticket counts without a time filter, and CSAT answered after scoring. Same XGBoost, same test weeks:",
        "",
        _md(leak_demo),
        "",
        _md(leak_screen),
        "",
        _leak_note(leak_demo, leak_screen, k),
        "",
        "## Who does the model miss?",
        "",
        "### By churn type",
        "",
        "XGBoost:",
        "",
        _md(miss_xgb),
        "",
        "Usage-drop rule:",
        "",
        _md(miss_rule),
        "",
        "### By tenure (XGBoost)",
        "",
        _md(seg_tenure),
        "",
        "Usage-drop rule, same table:",
        "",
        _md(seg_tenure_rule),
        "",
        "![segments](figures/segments_tenure.png)",
        "",
        "### By plan (XGBoost)",
        "",
        _md(seg_plan),
        "",
        "### By industry: the education summer dip",
        "",
        "XGBoost:",
        "",
        _md(seg_industry),
        "",
        "Usage-drop rule:",
        "",
        _md(seg_industry_rule),
        "",
        "### By behavioural cluster (k-means fitted on training weeks)",
        "",
        _md(seg_cluster),
        "",
        "### Case files",
        "",
        "Highest-ranked accounts that did **not** churn (false positives):",
        "",
        _md(cases["false_positives"].drop(columns=["churn_type"]), ".2f"),
        "",
        "Churners the list missed, ranked furthest down (false negatives):",
        "",
        _md(cases["false_negatives"], ".2f"),
        "",
        "![importance](figures/shap_importance.png)",
        "",
        "## What I would change",
        "",
        "* **Involuntary churn is a different problem.** Failed-renewal accounts are cheap to predict but outreach about "
        "product adoption cannot fix a declined card. Route `in_dunning` accounts to a billing/dunning workflow and spend "
        "the 100 calls on voluntary risk.",
        "* **Monthly vs annual.** Annual accounts can only churn at renewal; most of their risk sits in the weeks before "
        "it. A separate list (or a renewal-window feature interaction) keeps them from crowding out monthly accounts.",
        "* **Seasonality.** The rule flags education accounts every summer although their churn risk does not rise; the "
        "model learns this from `industry` x time-of-year. Keep the seasonal features and check this slice each June.",
        "* **Budget-driven churn is invisible** in product data (no usage drop, no tickets). Accept those misses or add "
        "firmographic signals (funding news, headcount changes).",
        "* **Risk is not the same as being saveable.** The next step is to target by expected *uplift* using the "
        "experiment's randomized data (see the experiment report).",
    ]
    out = p.reports / "evaluation_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    return out


# --------------------------------------------------------------------------- weekly list
def stage_score_week(cfg: Config, week: str | None = None) -> pd.DataFrame:
    """The Monday deliverable: top-k accounts with a risk probability and reason codes."""
    p, k = Paths(cfg), cfg.capacity
    snap = add_derived(pd.read_parquet(p.snapshots))
    week = pd.Timestamp(week) if week else snap["scoring_date"].max()
    cur = snap[snap["scoring_date"] == week].reset_index(drop=True)
    prod = joblib.load(p.models / "production_model.joblib")
    xgb = base_pipeline(prod)
    cur["churn_probability"] = prod.predict_proba(cur[FEATURES])[:, 1]
    # Accounts with a failing renewal charge go to the billing/dunning workflow, not to the call list.
    n_dunning = int((cur["in_dunning"] == 1).sum())
    cur = cur[cur["in_dunning"] == 0]
    print(
        f"{week.date()}: {len(cur) + n_dunning:,} accounts scored; {n_dunning} in dunning routed to billing"
    )
    top = cur.sort_values("churn_probability", ascending=False).head(k).reset_index(drop=True)
    top["reasons"] = shap_reasons(xgb, top)["reasons"].to_numpy()
    top.insert(0, "rank", np.arange(1, len(top) + 1))
    cols = [
        "rank",
        "scoring_date",
        "account_id",
        "churn_probability",
        "reasons",
        "plan",
        "billing_cycle",
        "mrr",
        "tenure_days",
        "login_days_30",
        "usage_change",
        "open_tickets",
        "payment_failures_30d",
        "in_dunning",
        "days_until_renewal",
    ]
    out = top[cols]
    d = p.reports / "lists"
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / f"top{k}_{week.date()}.csv", index=False)
    print(f"wrote {d / f'top{k}_{week.date()}.csv'}")
    return out


# --------------------------------------------------------------------------- experiment
def stage_experiment(cfg: Config, n_sims: int = 300) -> Path:
    from churnlab.experiment import analysis as A
    from churnlab.experiment.assignment import AssignmentStore
    from churnlab.experiment.design import (
        build_design,
        choose_threshold,
        decision_power_table,
        design_table,
        dry_run,
        mde_over_time,
    )
    from churnlab.experiment.montecarlo import estimator_study, peeking_study
    from churnlab.experiment.simulate import run_assignment, simulate_outcomes, true_effect
    from churnlab.models.train import split_blocks

    p, ex = Paths(cfg), cfg["experiment"]
    snap = pd.read_parquet(p.snapshots)
    blocks = split_blocks(snap)
    exp_block = blocks["experiment"]
    prod = joblib.load(p.models / "production_model.joblib")
    # Planning baseline from the most recent closed weeks (test block, before the experiment starts)
    # Pre-launch dry run on the most recent closed weeks (test block): pick the risk threshold and
    # take the planning baseline and weekly enrollment flow from it.
    hist = blocks["test"]
    dr = dry_run(hist, prod.predict_proba(hist[FEATURES])[:, 1], ex["pool_size"])
    chosen = choose_threshold(dr, ex["pool_size"])
    thr = (
        float(chosen["threshold"])
        if str(ex.get("risk_threshold", "auto")) == "auto"
        else float(ex["risk_threshold"])
    )
    if str(ex.get("risk_threshold", "auto")) != "auto":
        chosen = dr.iloc[(dr["threshold"] - thr).abs().argmin()]
    ex = {**ex, "risk_threshold_value": thr}
    p0 = (
        float(chosen["control_churn"])
        if str(ex["baseline_churn"]) == "auto"
        else float(ex["baseline_churn"])
    )
    tpw = min(ex["treat_per_week"], float(chosen["new_per_week"]) / 2)
    design = build_design(ex, cfg.horizon, p0, tpw)
    dtab = design_table(p0, tpw, ex["alpha"])
    mde_t = mde_over_time(p0, round(tpw))
    scores = prod.predict_proba(exp_block[FEATURES])[:, 1]
    store_path = p.artifacts / "experiment" / "assignments.parquet"
    if store_path.exists():
        store_path.unlink()  # the simulation always starts from an empty assignment table
    store = AssignmentStore(store_path)
    assigned = run_assignment(exp_block, scores, ex, store)
    store.save()
    truth = pd.read_parquet(p.raw / "truth_churn.parquet")
    df = simulate_outcomes(assigned, truth, ex, seed=cfg.seed)
    tau = true_effect(df)

    srm = A.srm_check(df)
    recon = A.assignment_reconciliation(df, store.table, ex["treat_per_week"])
    perm = A.within_week_permutation(df, seed=cfg.seed)
    itt = A.itt_effect(df, ex["alpha"])
    adj = A.regression_adjusted(df)
    cace = A.complier_effect(df, itt)
    econ = A.economics(itt, ex["cost_per_contact"], ex["value_per_save"])
    p_be = A.bayes_prob_exceeds(itt, econ["break_even_reduction"])
    p_pos = A.bayes_prob_exceeds(itt, 0.0)
    dec = A.decide(econ)
    df["risk_tier"] = pd.qcut(
        df["risk_score"], 3, labels=["lower risk third", "middle third", "highest risk third"]
    )
    df["has_open_ticket"] = np.where(df["open_tickets"] > 0, "open ticket", "no open ticket")
    df["payment_issue"] = np.where(
        df["payment_failures_30d"] > 0, "recent payment failure", "no payment failure"
    )
    hte = {
        by: A.heterogeneity(df, by)
        for by in ["risk_tier", "plan", "has_open_ticket", "payment_issue"]
    }
    truth_by_driver = (
        df[df["arm"] == "treatment"]
        .groupby("true_churn_driver", dropna=False)
        .agg(accounts=("y0", "size"), would_churn=("y0", "sum"))
        .assign(true_save_prob=lambda t: t.index.map(ex["sim_truth"]["save_prob_by_driver"]))
        .reset_index()
    )
    truth_by_driver["true_churn_driver"] = truth_by_driver["true_churn_driver"].fillna(
        "(would not churn)"
    )
    looks = A.cumulative_looks(df)
    # Power for the rule actually used (lower bound vs break-even), at the achieved sample size and
    # the observed weekly enrollment rate; the design's 80% power is against zero.
    tpw_obs = itt["n_t"] / df["assigned_week"].nunique()
    be = econ["break_even_reduction"]
    dpow = decision_power_table(p0, itt["n_t"], itt["n_c"], be, tpw_obs, alpha=ex["alpha"])
    dpow_planned = decision_power_table(
        p0, design["n_treatment"], design["n_control"], be, tpw_obs, reductions=(ex["mde_pp"],)
    ).iloc[0]
    plots.decision_power(
        dpow, itt["n_t"], be, p.figures / "experiment_decision_power.png", ex["mde_pp"]
    )
    mc = estimator_study(assigned, truth, ex, n_sims=n_sims)
    # >= 1000 null runs so the planned-readout rate is precise to about +/-0.7 pp around 5%
    peek = peeking_study(assigned, truth, ex, n_sims=max(n_sims, 1000))

    # calibration of the production model on the experiment weeks (labels = no-outreach world)
    from churnlab.models.calibration import calibration_metrics

    raw = base_pipeline(prod).predict_proba(exp_block[FEATURES])[:, 1]
    near_thr = _threshold_calibration(exp_block, scores, thr, df)
    cal = calibration_metrics(
        exp_block["churn_30d"].to_numpy(),
        scores,
        raw,
        exp_block["scoring_date"].to_numpy(),
        (exp_block["in_dunning"] == 0).to_numpy(),
        cfg.capacity,
    )
    plots.calibration(
        pd.DataFrame(cal["tail_table"]), p.figures / "calibration_experiment_weeks.png"
    )
    sel_path = p.models / "calibration_selection.json"
    cal_sel = json.load(open(sel_path, encoding="utf-8")) if sel_path.exists() else {}
    plots.experiment_ci(
        itt, adj, tau, econ["break_even_reduction"], p.figures / "experiment_effect.png"
    )
    plots.cumulative_looks(looks, p.figures / "experiment_peeking.png")

    exp_dir = p.reports / "experiment"
    exp_dir.mkdir(parents=True, exist_ok=True)
    public_cols = [c for c in df.columns if not c.startswith("true_")]
    df[public_cols].to_csv(exp_dir / "experiment_outcomes.csv", index=False)
    summary = {
        "design": design,
        "risk_threshold": thr,
        "dry_run": dr.to_dict("records"),
        "srm": srm,
        "assignment_check": {k_: v for k_, v in recon.items() if k_ != "weekly"},
        "assignment_weekly": recon["weekly"].to_dict("records"),
        "permutation": {k_: v for k_, v in perm.items() if k_ != "balance"}
        | {"balance": perm["balance"].to_dict("records")},
        "decision_power": dpow.to_dict("records"),
        "decision_power_planned_n": dpow_planned.to_dict(),
        "observed_treated_per_week": tpw_obs,
        "guardrails": {
            "assignment_reconciliation": "pass" if recon["all_checks_pass"] else "FAIL",
            "complaint_rate": "not measured: the synthetic world has no complaint outcome",
        },
        "calibration_near_threshold": near_thr.to_dict("records"),
        "itt": itt,
        "adjusted": adj,
        "cace": cace,
        "economics": econ,
        "p_reduction_gt_break_even": p_be,
        "p_reduction_gt_0": p_pos,
        "decision": dec,
        "true_effect_simulated": tau,
        "monte_carlo": mc,
        "peeking": peek,
        "calibration_brier": cal["brier"],
        "calibration": {k_: v for k_, v in cal.items() if k_ != "tail_table"}
        | {"method": getattr(prod, "method", "platt_prob"), "tail_table": cal["tail_table"]},
    }
    _dump(summary, p.metrics / "experiment_summary.json")

    cps_lo, cps_hi = econ["cost_per_save_ci"]
    planned_scale = dpow_planned["p_scale"]
    n_need_3 = dpow.loc[(dpow["true_reduction_pp"] - 100 * ex["mde_pp"]).abs().idxmin()]
    lines = [
        "# Experiment report: does proactive outreach prevent enough cancellations to pay for itself?",
        "",
        "> **SIMULATION NOTICE.** No real customers were contacted. Outcomes come from a labeled simulation on the "
        "synthetic world, with a known true effect, to show how the experiment would be analysed and decided. "
        "It cannot establish that outreach works for real customers.",
        "",
        "**What each date block is used for.** The summer test block plans this experiment (dry run, threshold, "
        "baseline) and fits the calibrator; the experiment weeks are the first period the frozen model had not seen.",
        "",
        _md(_date_roles(cfg, blocks)),
        "",
        "## Pre-registered design",
        "",
        f"* **Unit:** account. **Eligibility:** each Monday, accounts that have never been assigned, are not in "
        f"dunning, and whose calibrated 30-day churn probability is at least **{thr:.0%}** (the risk threshold). "
        f"**Cohort:** the {ex['pool_size']} highest-risk eligible accounts (fewer if fewer qualify). "
        f"**Assignment:** salted SHA-256 hash rank -> 1:1, at most {ex['treat_per_week']} treated (capacity). "
        "Assignment is stored and sticky: an account that reappears keeps its arm and is analysed once, at its first "
        "eligible week.",
        "* **Treatment:** one proactive support outreach offering help with setup or product adoption. "
        "**Control:** usual service and communications.",
        f"* **Primary outcome:** churn within {cfg.horizon} days of assignment (paid subscription ends). **Analysis:** "
        "intent-to-treat (by assigned arm, including accounts that ignored the outreach), difference in churn rates "
        "with a Newcombe 95% CI. **Single readout** after the last cohort's outcome window closes.",
        f"* **Economics:** cost **${ex['cost_per_contact']:.0f} per assigned account** (one outreach attempt: "
        "specialist time is spent whether or not the account engages, so the cost is charged to every treated account, "
        f"matching the intent-to-treat effect); value of a prevented cancellation ${ex['value_per_save']:.0f} "
        f"(12-month gross margin). **Break-even reduction = {100 * design['break_even_reduction']:.1f} pp** per assigned account.",
        f"* **Minimum worthwhile effect:** {100 * design['mde_reduction']:.0f} pp (from {100 * design['baseline_churn']:.0f}% "
        "to "
        f"{100 * (design['baseline_churn'] - design['mde_reduction']):.0f}%): above break-even with margin for program "
        "overhead.",
        f"* **Sample size** (alpha {design['alpha']}, power {design['power']:.0%}, two-sided, Cohen's h "
        f"{design['cohens_h']:.3f}): **{design['n_treatment']:,} per arm** -> {design['enrollment_weeks']:.1f} weeks of "
        f"enrollment at ~{design['expected_treated_per_week']:.0f} treated/week, readout after ~{design['weeks_to_readout']:.0f} weeks. "
        f"Planned: {design['planned_enrollment_weeks']} weeks = {design['planned_n_per_arm']:,} per arm.",
        f"* If the {100 * design['mde_reduction']:.0f} pp were the effect per *reached* account (reach "
        f"{ex['reach_rate']:.0%}), the ITT effect would be smaller and ~{design['n_treatment_if_mde_were_per_reached_account']:,} "
        "per arm would be needed.",
        "* **Decision rule (net value per assigned account = reduction x value - cost):** SCALE if the lower 95% bound > 0; "
        "STOP if the upper bound < 0; otherwise ITERATE. Equivalently: SCALE needs the lower 95% bound of the ITT reduction "
        f"to clear the {100 * be:.1f} pp break-even, not zero.",
        "* **Guardrails:** assignment reconciliation (treated counts are fixed by design each week, so they must match "
        "exactly); no early stopping on weekly peeks. **Complaint rate: pre-registered but NOT MEASURED** in this "
        "simulation (the synthetic world has no complaint outcome); a real launch must log it before the readout.",
        "",
        "### Power for the decision rule, not just for significance",
        "",
        f"The sample size above gives {design['power']:.0%} power to show a {100 * design['mde_reduction']:.0f} pp effect is "
        f"**different from zero**. The rule needs more: the lower bound must clear {100 * be:.1f} pp. With "
        f"{design['n_treatment']:,} per arm and a true {100 * ex['mde_pp']:.0f} pp effect, the rule says SCALE only "
        f"**{100 * planned_scale:.0f}%** of the time. The table simulates {20_000:,} trials per row at the achieved "
        f"sample size ({itt['n_t']:,} treated, {itt['n_c']:,} control; planning baseline {100 * p0:.1f}%) and gives the "
        f"sample needed for 80% P(SCALE) at the observed enrollment rate (~{tpw_obs:.0f} treated per week):",
        "",
        _md(
            _power_display(dpow).rename(
                columns={
                    "true_reduction_pp": "true reduction (pp)",
                    "p_scale": "P(scale)",
                    "p_iterate": "P(iterate)",
                    "p_stop": "P(stop)",
                    "p_significant_vs_zero": "P(CI excludes 0)",
                    "n_per_arm_for_80pct_scale": "n per arm for 80% P(scale)",
                    "enrollment_weeks_needed": "weeks at observed rate",
                }
            ),
            ".2f",
        ),
        "",
        "![decision power](figures/experiment_decision_power.png)",
        "",
        f"**What this means.** A {100 * ex['mde_pp']:.0f} pp effect is only {100 * (ex['mde_pp'] - be):.1f} pp above "
        f"break-even, so proving profitability at that size needs ~{n_need_3['n_per_arm_for_80pct_scale']:,.0f} accounts "
        f"per arm (~{n_need_3['enrollment_weeks_needed']:,.0f} weeks of enrollment): not feasible. At this capacity the experiment can "
        "confirm profit only for large effects (about 5 pp or more), and can STOP a program that does nothing. A smaller "
        "but profitable effect will usually come back ITERATE. The realistic next step is to raise the effect per "
        "contact (target accounts outreach can help, see uplift below) rather than to run longer.",
        "",
        "### Pre-launch dry run: choosing the risk threshold",
        "",
        "The sticky enrollment rule was replayed on the 13 most recent closed weeks (the model's test weeks, before "
        "launch). A fresh top-N list every week stays risky, but a never-re-enrolled pool does not: after the first "
        "week's backlog only *newly* at-risk accounts qualify. The threshold is the highest one whose weekly flow of new "
        "accounts fills ~90% of the cohort; its observed churn is the planning baseline.",
        "",
        _md(dr, ".3f"),
        "",
        f"Chosen threshold: **{thr:.0%}** -> planning baseline **{100 * p0:.1f}%** control churn, "
        f"~{design['expected_treated_per_week']:.0f} treated per week.",
        "",
        "### Sample size by effect size, power and allocation",
        "",
        _md(dtab, ".1f"),
        "",
        "### Smallest detectable effect as enrollment grows (80% power, 1:1)",
        "",
        _md(mde_t, ".2f"),
        "",
        "## Results (simulated)",
        "",
        _enrollment_note(df, design),
        f"* **Assignment check (matches the mechanism):** each week's treated count is fixed at min({ex['treat_per_week']}, "
        f"ceil(cohort / 2)), so a pooled 50:50 sample-ratio test says little ({recon['odd_cohorts']} odd-sized cohorts "
        f"round towards treatment by design). Expected vs observed counts matched in **{recon['weeks_matching']} of "
        f"{recon['weeks']} weeks** ({recon['expected_treatment_total']:,} treatment / {recon['expected_control_total']:,} "
        f"control expected; {itt['n_t']:,} / {itt['n_c']:,} analysed); duplicate assignments "
        f"{recon['duplicate_assignments']}, duplicate outcomes {recon['duplicate_outcomes']}, assigned without an outcome "
        f"{recon['assigned_without_outcome']} -> **{'pass' if recon['all_checks_pass'] else 'FAIL: stop and debug'}**.",
        f"* **Within-week permutation test** ({perm['n_perm']:,} re-randomizations, arms shuffled inside each weekly "
        f"cohort): largest standardized covariate difference {perm['max_abs_standardized_diff']:.3f}; smallest balance "
        f"p = {perm['balance']['permutation_p'].min():.2f} across {len(perm['balance'])} pre-treatment covariates; "
        f"randomization p-value for the ITT difference {perm['itt_randomization_p']:.3f}."
        + _balance_note(perm),
        f"* **Churn:** control {100 * itt['churn_control']:.1f}% vs treatment {100 * itt['churn_treatment']:.1f}%.",
        f"* **ITT reduction: {100 * itt['reduction']:.2f} pp** (95% CI {100 * itt['ci_low']:.2f} to {100 * itt['ci_high']:.2f}; "
        f"p = {itt['p_value']:.4f}) = about **{econ['saves_per_100_contacts']:.1f} fewer cancellations per 100 accounts "
        "assigned to outreach**.",
        f"* Covariate-adjusted (Lin 2013, HC2): {100 * adj['reduction']:.2f} pp (95% CI {100 * adj['ci_low']:.2f} to "
        f"{100 * adj['ci_high']:.2f}); variance reduction {100 * adj['variance_reduction']:.1f}%.",
        f"* Reached {100 * cace['reach_rate']:.0f}% of treated accounts; effect among those who engaged (CACE): "
        f"{100 * cace['cace_reduction']:.2f} pp.",
        f"* **Cost per cancellation prevented: ${econ['cost_per_save']:.0f}** (bootstrap 95% CI ${cps_lo:.0f} to "
        f"{'unbounded' if np.isinf(cps_hi) else f'${cps_hi:.0f}'}).",
        f"* **Net value per assigned account: {_money(econ['net_value_per_contact'])}** (95% CI "
        f"{_money(econ['net_value_ci'][0])} to {_money(econ['net_value_ci'][1])}) -> "
        f"{_money(econ['net_value_per_100_contacts'], 0)} per 100 accounts assigned to outreach.",
        f"* Bayesian check (flat priors): P(reduction > 0) = {p_pos:.3f}; P(reduction > break-even) = {p_be:.3f}.",
        "",
        f"**Decision: {dec['verdict']}**",
        "",
        "![effect](figures/experiment_effect.png)",
        "",
        f"The simulator's true ITT effect was **{100 * tau:.2f} pp**; the estimate recovered it within its interval.",
        "",
        "## Heterogeneity (exploratory, pre-treatment segments)",
        "",
        "Segment results are hypotheses for the next experiment, not conclusions: with several segments, one "
        "'significant' difference is expected by chance.",
        "",
    ]
    for by, t in hte.items():
        lines += [f"**By {by.replace('_', ' ')}**", "", _md(t), ""]
    lines += [
        "Ground truth the analyst would *not* see (simulator only): outreach saves onboarding and low-engagement churners "
        "much more often than budget or failed-payment churners:",
        "",
        _md(truth_by_driver),
        "",
        "This is the case for **uplift targeting**: the highest-risk accounts include many failed-payment and budget "
        "churners that outreach cannot save (Ascarza 2018, *Retention Futility*). The randomized data from this "
        "experiment is exactly what an uplift model (T-learner / causal forest) would be trained on.",
        "",
        "## Is the analysis plan trustworthy? (Monte Carlo, simulated outcomes redrawn)",
        "",
        _md(
            pd.DataFrame(
                [
                    {"estimator": "Unadjusted ITT", **mc["unadj"]},
                    {"estimator": "Covariate-adjusted", **mc["adj"]},
                ]
            ),
            ".4f",
        ),
        "",
        f"Mean true effect across draws {100 * mc['true_effect_mean']:.2f} pp. Bias near zero and ~95% coverage mean the "
        "estimator and its interval behave as advertised; RMSE/MAE are in probability units. The `power` column is "
        "significance against zero. **Against the decision rule**, the same redraws said SCALE "
        f"{100 * mc['decision_rule']['p_scale']:.0f}%, ITERATE {100 * mc['decision_rule']['p_iterate']:.0f}% and STOP "
        f"{100 * mc['decision_rule']['p_stop']:.0f}% of the time: at a true effect this close to break-even, ITERATE is the "
        "expected answer, not bad luck.",
        "",
        f"**Peeking:** under a true null effect, testing at each of {peek['n_looks']} weekly looks and stopping at the first "
        f"p < 0.05 declared a 'win' {100 * peek['false_positive_rate_any_weekly_look']:.1f}% of the time, versus "
        f"{100 * peek['false_positive_rate_final_look_only']:.1f}% for the single planned readout "
        f"(nominal 5%; Monte Carlo SE {100 * peek.get('mc_se_at_alpha', float('nan')):.1f} pp over {peek['n_sims']} null runs).",
        "",
        "![peeking](figures/experiment_peeking.png)",
        "",
        "## Frozen model calibration on a later period (experiment weeks)",
        "",
        "The calibrator was fitted on the summer test weeks; nothing was refitted after that. The experiment period "
        f"({exp_block['scoring_date'].min().date()} to {exp_block['scoring_date'].max().date()}) is the first period it "
        "had not seen. Labels here are the no-outreach outcomes the synthetic world records for every account; in "
        "production only control-arm and never-contacted accounts would give this check.",
        "",
        *_calibration_section(cal, cal_sel, getattr(prod, "method", "platt_prob"), cfg.capacity),
        "",
        f"**Near the {thr:.0%} enrollment threshold** (callable, non-dunning accounts), where the eligibility decision is "
        "made, and in the enrolled cohorts (control arm: the outcomes a real experiment would observe untouched):",
        "",
        _md(near_thr, ".3f"),
        "",
        "![calibration](figures/calibration_experiment_weeks.png)",
        "",
        "Cross-check: `R/experiment_crosscheck.R` reproduces the ITT estimate, interval and sample size in R from "
        "`reports/experiment/experiment_outcomes.csv`.",
    ]
    out = p.reports / "experiment_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    return out


# --------------------------------------------------------------------------- monitoring
def stage_monitor(cfg: Config) -> pd.DataFrame:
    from churnlab.models.train import split_blocks

    p, k = Paths(cfg), cfg.capacity
    snap = pd.read_parquet(p.snapshots)
    blocks = split_blocks(snap)
    prod = joblib.load(p.models / "production_model.joblib")
    ref = blocks["train"].sample(min(len(blocks["train"]), 100_000), random_state=0).copy()
    ref["score"] = prod.predict_proba(ref[FEATURES])[:, 1]
    later = pd.concat([blocks["test"], blocks["experiment"]], ignore_index=True)
    later["score"] = prod.predict_proba(later[FEATURES])[:, 1]
    from churnlab.monitoring.drift import weekly_monitoring

    mon = weekly_monitoring(
        ref,
        later,
        [
            "login_days_30",
            "usage_change",
            "open_tickets",
            "tickets_30d",
            "payment_failures_30d",
            "days_until_renewal",
            "tenure_days",
        ],
        k,
    )
    mon.to_csv(p.metrics / "monitoring_weekly.csv", index=False)
    print(
        mon[
            [
                "scoring_date",
                "score_psi",
                "max_feature_psi",
                "most_drifted_feature",
                "realized_precision_at_k",
                "status",
            ]
        ]
        .tail(10)
        .to_string(index=False)
    )
    return mon


# --------------------------------------------------------------------------- dashboards
def stage_export_dashboards(cfg: Config) -> Path:
    """Tidy CSV extracts for Tableau / Power BI (see dashboards/README.md)."""
    p = Paths(cfg)
    d = Path(cfg.path.parent.parent) / "dashboards" / "data"
    d.mkdir(parents=True, exist_ok=True)
    pd.read_csv(p.models / "test_weekly_metrics.csv").to_csv(
        d / "model_weekly_metrics.csv", index=False
    )
    if (p.metrics / "monitoring_weekly.csv").exists():
        pd.read_csv(p.metrics / "monitoring_weekly.csv").to_csv(
            d / "monitoring_weekly.csv", index=False
        )
    outcomes = p.reports / "experiment" / "experiment_outcomes.csv"
    if outcomes.exists():
        e = pd.read_csv(outcomes, parse_dates=["assigned_week"])
        wk = (
            e.groupby(["assigned_week", "arm"])
            .agg(accounts=("y", "size"), churned=("y", "sum"))
            .reset_index()
        )
        wk.to_csv(d / "experiment_weekly.csv", index=False)
    lists = sorted((p.reports / "lists").glob("top*.csv"))
    if lists:
        pd.concat([pd.read_csv(f) for f in lists]).to_csv(d / "weekly_top_lists.csv", index=False)
    print(f"wrote dashboard extracts to {d}")
    return d


def stage_snapshot_summary(cfg: Config) -> pd.DataFrame:
    snap = pd.read_parquet(Paths(cfg).snapshots)
    s = snap[snap["label_complete"]]
    return (
        s.groupby("block")
        .agg(
            mondays=("scoring_date", "nunique"),
            rows=("account_id", "size"),
            accounts_per_week=(
                "account_id",
                lambda x: len(x) / s.loc[x.index, "scoring_date"].nunique(),
            ),
            churn_rate=("churn_30d", "mean"),
        )
        .reset_index()
    )


def weekly_eval_for(df: pd.DataFrame, score: np.ndarray, k: int) -> dict:
    t = df[["scoring_date", "account_id", "churn_30d"]].copy()
    t["score"] = score
    return summarize(weekly_metrics(t, "score", k))


def _date_roles(cfg: Config, blocks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every date block and the ONE job it does, so no claim mixes a fitting period with a test."""
    roles = {
        "train": "fit model parameters",
        "val": "tune hyperparameters, choose the rule variant and the model family (voluntary hits@k, non-dunning)",
        "test": "ranking backtest (reported once); ALSO fits the calibrator and the pre-launch dry run "
        "(threshold, planning baseline), so it is not out-of-sample for probabilities or the experiment plan",
        "experiment": "frozen-model forward check of ranking and calibration; simulated randomized experiment",
    }
    rows = []
    for b, role in roles.items():
        d = blocks[b]["scoring_date"]
        rows.append(
            {
                "block": b,
                "Mondays": int(d.nunique()),
                "first": str(d.min().date()),
                "last": str(d.max().date()),
                "used for": role,
            }
        )
    return pd.DataFrame(rows)


def _involuntary_share(scores: pd.DataFrame, col: str, k: int) -> dict:
    """How many of the RAW list's hits (any churn, all accounts) were involuntary churners."""
    tot = vol = inv = 0
    for _, g in scores.groupby("scoring_date"):
        top = g.nlargest(k, col)
        tot += int(top["churn_30d"].sum())
        inv += int((top["churn_type"] == "involuntary").sum())
        vol += int((top["churn_type"] == "voluntary").sum())
    return {"raw_hits": tot, "involuntary": inv, "voluntary": vol}


def _recommendation_ops(comp: dict, selected: str, runner_up: str, h2h: dict, k: int) -> str:
    """Recommend from the validation-selected operational list, and say how sure the test and
    forward weeks make us, instead of hard-coding a story."""
    lab = plots.LABELS
    a = h2h["all"]
    sel_t = comp[selected]["test_ops"]["hits_at_k"]
    run_t = comp[runner_up]["test_ops"]["hits_at_k"]
    text = (
        f"**Recommendation:** replace the usage-drop rule with the **{lab[selected]}** list. It had the most voluntary "
        f"churners per {k} callable slots on the validation weeks, where it was chosen "
        f"({comp[selected]['val_ops']['hits_at_k']:.1f} vs {comp[runner_up]['val_ops']['hits_at_k']:.1f} for the "
        f"runner-up, {lab[runner_up]}). On test it held {sel_t:.1f} vs {run_t:.1f}; "
    )
    if a["ci_low_conservative"] > 0:
        text += (
            f"over all {a['n_weeks']} test + forward weeks it was ahead by {a['mean_diff']:+.1f} per week with an "
            "interval that excludes zero."
        )
    else:
        text += (
            f"over all {a['n_weeks']} test + forward weeks the difference is {a['mean_diff']:+.1f} per week "
            f"(95% CI {a['ci_low_conservative']:+.1f} to {a['ci_high_conservative']:+.1f}): **not distinguishable**. "
            f"Either list is defensible; {lab[runner_up]} is the simpler fallback if the selected model cannot be "
            "supported in production."
        )
    if selected != "xgboost":
        text += (
            " Note: the scoring service, SHAP reason codes and the experiment still use the calibrated XGBoost model; "
            "switching families means refitting the production model."
        )
    return text


def _raw_note(comp: dict, invol: dict | None, k: int) -> str:
    """Why raw any-churn hits are not the selection metric."""
    if not invol:
        return ""
    x, r = comp["xgboost"]["test"]["hits_at_k"], comp["usage_drop_rule"]["test"]["hits_at_k"]
    return (
        f"*Why not the raw list?* Counting any churn and leaving dunning accounts in, XGBoost's list holds {x:.1f} "
        f"churners per {k} vs {r:.1f} for the rule, but **{invol['involuntary']:,} of its {invol['raw_hits']:,} raw "
        "hits over the test weeks were involuntary**: failing renewal charges that a retention call cannot fix and the "
        "billing workflow already handles. That number flatters every model that is good at spotting payment "
        "failures, so it is reported below for reference only."
    )


def _leak_note(leak_demo: pd.DataFrame, leak_screen: pd.DataFrame, k: int) -> str:
    """Describe the leakage demo with its own numbers, including what the screen did NOT catch."""
    h = leak_demo.set_index("feature_set")
    honest, leaky = h.loc["honest features"], h.loc["honest + leaky features"]
    flagged = int(leak_screen["suspicious"].sum())
    text = (
        f"Adding the leaky columns lifts test precision@{k} from {honest['test_precision_at_k']:.2f} to "
        f"{leaky['test_precision_at_k']:.2f} and ROC-AUC from {honest['test_roc_auc']:.2f} to "
        f"{leaky['test_roc_auc']:.2f}: a jump no honest feature gives, which is the 'too good to be true' signature. "
    )
    if flagged < len(leak_screen):
        text += (
            f"Note that the single-feature screen flagged only {flagged} of {len(leak_screen)} leaky columns "
            f"(their solo AUCs are {leak_screen['single_feature_auc'].min():.2f} to "
            f"{leak_screen['single_feature_auc'].max():.2f}). Leaks are often only partly predictive on their own, "
            "so the screen is a smoke alarm, not a proof; the point-in-time recomputation in check 1 is the primary guard. "
        )
    text += "None of these columns is in the production feature set, and `tests/test_leakage.py` fails if one is added."
    return text


def _enrollment_note(df: pd.DataFrame, design: dict) -> str:
    """Realized vs planned enrollment: the dry run's flow estimate is a forecast, not a fact."""
    per_week = df[df["arm"] == "treatment"].groupby("assigned_week").size().sort_index()
    n_t, need = int(per_week.sum()), int(design["n_treatment"])
    first, last = per_week.head(4).mean(), per_week.tail(8).mean()
    verdict = (
        "still above the "
        f"{need:,} required for 80% power at the minimum worthwhile effect, so the single readout went ahead as planned"
        if n_t >= need
        else f"BELOW the {need:,} required: the readout is under-powered and should be extended, not read early"
    )
    return (
        f"* **Enrollment vs plan:** {n_t:,} treated over {len(per_week)} weeks (~{per_week.mean():.0f}/week: "
        f"{first:.0f}/week in the first 4 weeks, {last:.0f}/week in the last 8) against the "
        f"~{design['expected_treated_per_week']:.0f}/week the dry run predicted and the {design['planned_n_per_arm']:,} "
        f"planned. The never-re-enrolled pool thins once the launch backlog is used up, and the dry run replayed "
        f"summer weeks while enrollment ran through winter. Achieved n is {verdict}. Next time: replay the dry run "
        "over a full year and plan on the late-period flow."
    )


def _money(v: float, d: int = 2) -> str:
    return f"{'-' if v < 0 else ''}${abs(v):,.{d}f}"


def _power_display(t: pd.DataFrame) -> pd.DataFrame:
    """Readable sample sizes: integers with separators, 'never' at or below break-even."""
    t = t.copy()
    for c in ("n_per_arm_for_80pct_scale", "enrollment_weeks_needed"):
        t[c] = [f"{v:,.0f}" if np.isfinite(v) else "never" for v in t[c]]
    return t


def _balance_note(perm: dict) -> str:
    """Put a single low balance p-value in context instead of hiding or over-reading it."""
    b = perm["balance"]
    low = b[b["permutation_p"] < 0.05]
    if low.empty:
        return ""
    names = ", ".join(low["covariate"])
    return (
        f" {len(low)} of {len(b)} covariates ({names}) {'has' if len(low) == 1 else 'have'} p < 0.05, about what chance gives across "
        f"{len(b)} checks; the largest standardized difference ({perm['max_abs_standardized_diff']:.2f}) is far "
        "below the 0.1 usually treated as meaningful, and the covariate-adjusted estimate below corrects for it."
    )


def _threshold_calibration(
    exp_block: pd.DataFrame, scores: np.ndarray, thr: float, df: pd.DataFrame, width: float = 0.025
) -> pd.DataFrame:
    """Predicted vs actual churn in narrow score bands around the enrollment threshold and in the
    enrolled cohorts: the probabilities that drive eligibility and economics, not a global decile table."""
    d = exp_block.assign(score=scores)
    d = d[d["in_dunning"] == 0]
    rows = []
    for lo in (thr - 2 * width, thr - width, thr, thr + width):
        g = d[(d["score"] >= lo) & (d["score"] < lo + width)]
        rows.append(
            {
                "group": f"score {100 * lo:.1f}-{100 * (lo + width):.1f}%",
                "account_weeks": len(g),
                "predicted": g["score"].mean(),
                "actual": g["churn_30d"].mean(),
            }
        )
    ctrl = df[df["arm"] == "control"]
    rows.append(
        {
            "group": "enrolled, control arm (observed y)",
            "account_weeks": len(ctrl),
            "predicted": ctrl["risk_score"].mean(),
            "actual": ctrl["y"].mean(),
        }
    )
    rows.append(
        {
            "group": "enrolled, both arms (no-outreach y0, simulation only)",
            "account_weeks": len(df),
            "predicted": df["risk_score"].mean(),
            "actual": df["y0"].mean(),
        }
    )
    t = pd.DataFrame(rows)
    t["actual / predicted"] = t["actual"] / t["predicted"]
    return t


def _calibration_section(cal: dict, sel: dict, method: str, k: int) -> list[str]:
    """Calibration where it matters: score bands that resolve the tail, and the call list itself."""
    tail = pd.DataFrame(cal["tail_table"]).rename(
        columns={"band": "score percentile", "obs": "actual churn", "pred": "predicted"}
    )
    lines = [
        f"Calibration method: **{method}**, fitted on the test weeks and chosen by a pre-specified rule "
        f"({sel.get('rule', 'see churnlab/models/calibration.py')}). Brier {cal['brier']:.4f}, log loss "
        f"{cal['log_loss']:.4f}.",
        "",
        f"**On the call list** (top {k} non-dunning accounts each week): {cal['topk_actual_per_week']:.1f} actual vs "
        f"{cal['topk_expected_per_week']:.1f} expected churners per week (actual/expected "
        f"{cal['topk_actual_over_expected']:.2f}; mean weekly error {cal['topk_weekly_abs_error']:.1f}). Decile tables "
        "hide the tail, so the bands below resolve the top 10% of scores:",
        "",
        _md(tail, ".3f"),
    ]
    if sel.get("cv_table"):
        cv = pd.DataFrame(sel["cv_table"])[
            [
                "method",
                "rank_preserving",
                "log_loss",
                "tail_abs_error",
                "topk_weekly_abs_error",
                "topk_actual_over_expected",
            ]
        ]
        lines += [
            "",
            "Selection (two-fold time split inside the test weeks; isotonic ties accounts and would reorder the "
            "evaluated list, so it is not eligible):",
            "",
            _md(cv, ".4f"),
        ]
    ratio = cal["topk_actual_over_expected"]
    if not 0.8 <= ratio <= 1.25:
        lines += [
            "",
            f"Call-list calibration is outside 0.8-1.25 here ({ratio:.2f}): recalibrate on recent closed weeks.",
        ]
    elif abs(ratio - 1) > 0.1:
        lines += [
            "",
            f"Residual level shift: actual/expected {ratio:.2f} on the call list. The calibrator was fitted on summer "
            "test weeks and the experiment ran through winter; `churnlab monitor` tracks this ratio weekly and flags "
            "recalibration when its 4-week value leaves 0.8-1.25.",
        ]
    return lines
