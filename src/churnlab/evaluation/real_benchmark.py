"""Real-data benchmark report (KKBox), following docs/real_data_validation.md section 4.

The synthetic evaluation report leans on things only the synthetic world has (industries, support
tickets, failed charges, a voluntary/involuntary split, planted leaks). This report uses only what a
real dataset supplies and states plainly what it cannot test.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from churnlab import plots
from churnlab.config import DEFAULT_CONFIG, Config, load_config
from churnlab.evaluation import errors, leakage
from churnlab.evaluation.explain import global_importance, shap_reasons
from churnlab.evaluation.metrics import paired_with_blocks, top_k_mask
from churnlab.features.build import SOURCE_TABLES, extra_tables
from churnlab.models.train import split_blocks

PRICE_BINS = [-1, 99.5, 139.5, 179.5, 1e9]
PRICE_LABELS = ["< 100", "100-139", "140-179", "180+"]
# Constant on KKBox (no industries, tickets, failed charges or churn reasons; lapsed rows excluded).
CONSTANT_ON_KKBOX = [
    "churn_type",
    "industry",
    "open_tickets",
    "payment_failures_30d",
    "in_dunning",
]


def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def _sample_tables(
    raw: Path, n_accounts: int, seed: int, extra: list[str] | None = None
) -> dict[str, pd.DataFrame]:
    """Source tables restricted to a fixed random set of accounts, so the point-in-time check can
    reuse `leakage.truncate_world` unchanged without loading every activity row into memory."""
    con = duckdb.connect()
    ids = con.execute(
        f"SELECT account_id FROM read_parquet('{(raw / 'accounts.parquet').as_posix()}') "
        f"USING SAMPLE reservoir({n_accounts} ROWS) REPEATABLE ({seed})"
    ).df()
    con.register("ids", ids)
    out = {}
    for t in SOURCE_TABLES + list(extra or []):
        path = (raw / f"{t}.parquet").as_posix()
        out[t] = con.execute(
            f"SELECT * FROM read_parquet('{path}') WHERE account_id IN (SELECT account_id FROM ids)"
        ).df()
    return out


def _prevalence(snap: pd.DataFrame) -> pd.DataFrame:
    s = snap[snap["label_complete"] & snap["block"].notna()]
    wk = s.groupby(["block", "scoring_date"]).agg(
        eligible=("account_id", "size"), churners=("churn_30d", "sum")
    )
    wk["rate"] = wk["churners"] / wk["eligible"]
    out = wk.groupby("block").agg(
        mondays=("eligible", "size"),
        eligible_per_monday=("eligible", "mean"),
        churners_per_monday=("churners", "mean"),
        churn_rate=("rate", "mean"),
        churn_rate_min=("rate", "min"),
        churn_rate_max=("rate", "max"),
    )
    order = ["train", "val", "test"]
    return out.reindex([b for b in order if b in out.index]).reset_index()


def _call_list_calibration(
    scores: pd.DataFrame, models: list[str], k: int, LABEL: dict[str, str]
) -> pd.DataFrame:
    rows = []
    for m in models:
        col = f"score_{m}"
        act, exp = [], []
        for _, g in scores.groupby("scoring_date"):
            top = top_k_mask(g[col].to_numpy(), k)
            act.append(g["churn_30d"].to_numpy()[top].sum())
            exp.append(g[col].to_numpy()[top].sum())
        rows.append(
            {
                "model": LABEL[m],
                f"actual churners per {k}": float(np.mean(act)),
                f"expected (sum of probabilities) per {k}": float(np.mean(exp)),
                "actual / expected": float(np.sum(act) / max(np.sum(exp), 1e-9)),
            }
        )
    return pd.DataFrame(rows)


def _verdict(c: dict, a: str, b: str) -> str:
    lo, hi = c["ci_low_conservative"], c["ci_high_conservative"]
    if lo > 0:
        return f"{a} put more churners on the list than {b}"
    if hi < 0:
        return f"{b} put more churners on the list than {a}"
    return f"no clear difference between {a} and {b} (the interval includes zero)"


def _rule_key(model: str) -> str:
    """Rows of different runs name the rule differently (by variant, or the generic label)."""
    return "Rule" if model.startswith(("Rule", "Usage-drop rule")) else model


def _plan_days(plan: pd.Series) -> pd.Series:
    return pd.to_numeric(plan.str.rstrip("d"), errors="coerce").fillna(0).astype(int)


def _sanity_checks(
    scores: pd.DataFrame,
    test: pd.DataFrame,
    raw: Path,
    sel: str,
    k: int,
    LABEL: dict[str, str],
    val: pd.DataFrame | None = None,
    variants: list[str] | None = None,
) -> dict:
    """Post-hoc checks on a surprisingly strong result (not part of the pre-registered protocol):
    who fills the list, how the methods compare on regular (30-day-plus) subscribers, and whether
    labelled churners keep listening after lapsing (label noise in KKBox's transaction-based label).

    With `val`, the rule is also re-tuned on the validation weeks' regular subscribers only (same
    variants as the main run), so the models face a rule fitted to the group it is judged on."""
    from churnlab.evaluation.metrics import summarize, weekly_metrics
    from churnlab.models.baseline import select_rule

    d = scores.merge(test[["scoring_date", "account_id", "mrr"]], on=["scoring_date", "account_id"])
    d["plan_days"] = _plan_days(d["plan"])
    d["trial"] = d["plan_days"].between(1, 29)
    d["in_list"] = errors.flag_top_k(d, f"score_{sel}", k)
    comp = {
        "list_slots_on_short_plans": float(d.loc[d["in_list"], "trial"].mean()),
        "short_plan_median_price": float(d.loc[d["trial"], "mrr"].median()),
        "short_plan_share_of_members": float(d["trial"].mean()),
        "short_plan_churn_rate": float(d.loc[d["trial"], "churn_30d"].mean()),
    }
    reg = d[~d["trial"]]
    models = [c.removeprefix("score_") for c in d.columns if c.startswith("score_")]
    reg_rule = None
    if val is not None:
        vreg = val[~_plan_days(val["plan"]).between(1, 29)]
        rule, rlog = select_rule(vreg, k, "churn_30d", variants)
        treg = test[~_plan_days(test["plan"]).between(1, 29)]
        rs = treg[["scoring_date", "account_id"]].assign(
            score_regular_rule=rule.predict_score(treg)
        )
        reg = reg.merge(rs, on=["scoring_date", "account_id"], how="left")
        LABEL = {**LABEL, "regular_rule": f"Rule re-tuned on regular subscribers ({rule.variant})"}
        models.append("regular_rule")
        reg_rule = {
            "variant": rule.variant,
            "tuning_log": [
                {
                    "variant": r["params"]["variant"],
                    "val_churners_per_k": r["val_precision_at_k"] * k,
                }
                for r in rlog
            ],
        }
    bar = "regular_rule" if reg_rule else "usage_drop_rule"
    wk = {m: weekly_metrics(reg, f"score_{m}", k) for m in models}
    reg_rows, reg_pairs = [], {}
    for m in models:
        sm = summarize(wk[m])
        row = {
            "model": LABEL[m],
            f"churners per {k}": sm["hits_at_k"],
            "PR-AUC": sm["pr_auc"],
        }
        if m not in ("usage_drop_rule", "regular_rule"):
            c = paired_with_blocks(wk[m], wk[bar], "hits_at_k")
            reg_pairs[m] = c
            row |= {
                f"vs {'re-tuned ' if reg_rule else ''}rule": c["mean_diff"],
                "CI low": c["ci_low_conservative"],
                "CI high": c["ci_high_conservative"],
                "weeks better": c["weeks_a_better"],
            }
        reg_rows.append(row)
    xl = (
        paired_with_blocks(wk["xgboost"], wk["logistic_regression"], "hits_at_k")
        if {"xgboost", "logistic_regression"} <= set(models)
        else None
    )
    con = duckdb.connect()
    post = con.execute(
        f"""SELECT s.account_id,
                   COUNT(a.activity_date) FILTER (WHERE a.activity_date > s.end_date + INTERVAL 30 DAY) > 0
                       AS listens_after_grace
            FROM read_parquet('{(raw / "subscriptions.parquet").as_posix()}') s
            LEFT JOIN read_parquet('{(raw / "activity_daily.parquet").as_posix()}') a USING (account_id)
            WHERE s.end_date IS NOT NULL GROUP BY 1"""
    ).df()
    ch = d[d["churn_30d"] == 1].merge(post, on="account_id")
    noise = {
        "churners": int(ch["account_id"].nunique()),
        "listen_after_grace_on_list": float(ch.loc[ch["in_list"], "listens_after_grace"].mean()),
        "listen_after_grace_not_on_list": float(
            ch.loc[~ch["in_list"], "listens_after_grace"].mean()
        ),
    }
    return {
        "composition": comp,
        "regular": pd.DataFrame(reg_rows),
        "regular_base_rate": float(reg["churn_30d"].mean()),
        "regular_per_week": float(len(reg) / reg["scoring_date"].nunique()),
        "regular_xgb_vs_lr": xl,
        "regular_rule": reg_rule,
        "regular_pairs": reg_pairs,
        "label_noise": noise,
    }


def _synthetic_reference() -> dict | None:
    """The synthetic run's test numbers, for the side-by-side table (None if not built)."""
    syn = load_config(DEFAULT_CONFIG)
    path = syn.path_of("artifacts_dir") / "models" / "model_comparison.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def stage_benchmark(cfg: Config, n_pit_accounts: int = 20_000) -> Path:
    from churnlab.models.features import use_extra_features
    from churnlab.pipeline import Paths, _dump

    use_extra_features(cfg["models"].get("extra_numeric"))
    p, k = Paths(cfg), cfg.capacity
    kk = cfg.raw.get("kkbox", {})
    snap = pd.read_parquet(p.snapshots)
    blocks = split_blocks(snap)
    train, test = blocks["train"], blocks["test"]
    comp = json.loads((p.models / "model_comparison.json").read_text(encoding="utf-8"))
    ops_w = pd.read_csv(p.models / "weekly_ops_metrics.csv", parse_dates=["scoring_date"])
    weekly = pd.read_csv(p.models / "test_weekly_metrics.csv", parse_dates=["scoring_date"])
    scores = pd.read_parquet(p.models / "test_scores.parquet")
    models = [m for m in plots.LABELS if m in comp]
    cands = [m for m in models if m != "usage_drop_rule"]
    # On KKBox the tuned "usage-drop" rule may well be an expiry-date variant: name it by its variant.
    LABEL = {
        **plots.LABELS,
        "usage_drop_rule": f"Rule ({comp['usage_drop_rule']['params']['variant']})",
    }
    lapsed_path = p.metrics / "lapsed_rows_excluded.json"
    lapsed = json.loads(lapsed_path.read_text(encoding="utf-8")) if lapsed_path.exists() else None
    pend_path = p.metrics / "pending_cancel_excluded.json"
    pending = json.loads(pend_path.read_text(encoding="utf-8")) if pend_path.exists() else None
    flags = "auto_renew_on" in cfg["models"].get("extra_numeric", [])

    def ow(m: str) -> pd.DataFrame:
        return ops_w[(ops_w["model"] == m) & (ops_w["period"] == "test")]

    # ---- 1. prevalence
    prev = _prevalence(snap)

    # ---- 2. baseline: rule variants on validation
    rule_variant = comp["usage_drop_rule"]["params"]["variant"]
    rule_log = pd.DataFrame(
        [
            {
                "variant": r["params"]["variant"],
                f"val churners per {k} (precision@{k} x {k})": r["val_precision_at_k"] * k,
                "val PR-AUC": r["val_pr_auc"],
            }
            for r in comp["usage_drop_rule"]["tuning_log"]
        ]
    )

    # ---- 3. top-k performance and paired comparisons
    top = pd.DataFrame(
        [
            {
                "model": LABEL[m],
                f"val churners per {k} (selection)": comp[m]["val_ops"]["hits_at_k"],
                f"test churners per {k}": comp[m]["test_ops"]["hits_at_k"],
                f"test recall@{k}": comp[m]["test_ops"]["recall_at_k"],
                "test PR-AUC": comp[m]["test_ops"]["pr_auc"],
                "test ROC-AUC": comp[m]["test_ops"]["roc_auc"],
                "test base rate": comp[m]["test_ops"]["base_rate"],
            }
            for m in models
        ]
    )
    pairs, pair_rows = {}, []
    for m in cands:
        c = paired_with_blocks(ow(m), ow("usage_drop_rule"), "hits_at_k")
        pairs[m] = c
        pair_rows.append(
            {
                "model": LABEL[m],
                "weeks": c["n_weeks"],
                f"extra churners per {k} vs rule": c["mean_diff"],
                "iid CI low": c["ci_low"],
                "iid CI high": c["ci_high"],
                "block CI low": c["ci_low_conservative"],
                "block CI high": c["ci_high_conservative"],
                "weeks better": c["weeks_a_better"],
                "weeks worse": c["weeks_b_better"],
            }
        )
    paired = pd.DataFrame(pair_rows)
    by_val = sorted(cands, key=lambda m: comp[m]["val_ops"]["hits_at_k"], reverse=True)
    selected = by_val[0]
    xgb_vs_lr = (
        paired_with_blocks(ow("xgboost"), ow("logistic_regression"), "hits_at_k")
        if {"xgboost", "logistic_regression"} <= set(comp)
        else None
    )

    # ---- 4. secondary: calibration of the call list (raw model probabilities, not recalibrated)
    calib = _call_list_calibration(scores, cands, k, LABEL)

    # ---- 5. failure analysis
    extra = test[["scoring_date", "account_id", "mrr", "acquisition_channel"]]
    sc = errors.add_tenure_bucket(scores.merge(extra, on=["scoring_date", "account_id"]))
    sc["plan_price"] = pd.cut(sc["mrr"], PRICE_BINS, labels=PRICE_LABELS)
    scol = f"score_{selected}"
    seg = {
        by: (
            errors.segment_table(sc, scol, by, k),
            errors.segment_table(sc, "score_usage_drop_rule", by, k),
        )
        for by in ("tenure_bucket", "plan_price", "billing_cycle")
    }
    cases, imp = None, None
    if "xgboost" in comp:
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
        imp = global_importance(
            shap_reasons(xgb, test.sample(min(len(test), 20_000), random_state=0))
        )
        plots.importance(imp, p.figures / "shap_importance.png")
    plots.weekly_precision(weekly, k, p.figures / "weekly_precision_at_100.png", LABEL)

    # ---- leakage checks
    gaps = leakage.split_gap_check(cfg)
    gaps = gaps[gaps["later_block"] != "experiment"]  # no experiment block on KKBox
    tables = _sample_tables(p.raw, n_pit_accounts, cfg.seed, extra_tables(cfg))
    test_dates = sorted(test["scoring_date"].unique())
    pit_dates = [test_dates[0], test_dates[len(test_dates) // 2], test_dates[-1]]
    pit = leakage.point_in_time_check(cfg, tables, pit_dates)
    screen = leakage.single_feature_screen(train, [c for c in leakage_features() if c in train])

    sanity = _sanity_checks(
        scores, test, p.raw, selected, k, LABEL, blocks["val"], cfg["models"].get("rule_variants")
    )
    syn = _synthetic_reference()
    summary = {
        "sample": {"fraction": kk.get("sample_frac"), "salt": kk.get("sample_salt")},
        "prevalence": prev.to_dict("records"),
        "lapsed_rows_excluded": lapsed,
        "pending_cancel_excluded": pending,
        "rule_variant": rule_variant,
        "rule_log": rule_log.to_dict("records"),
        "top_k": top.to_dict("records"),
        "paired_vs_rule": pairs,
        "xgb_vs_logistic": xgb_vs_lr,
        "selected_on_validation": selected,
        "call_list_calibration": calib.to_dict("records"),
        "split_gaps": gaps.to_dict("records"),
        "point_in_time": pit.to_dict("records"),
        "sanity_post_hoc": {
            "composition": sanity["composition"],
            "regular_subscribers": sanity["regular"]
            .astype(object)
            .where(sanity["regular"].notna(), None)
            .to_dict("records"),
            "regular_base_rate": sanity["regular_base_rate"],
            "regular_xgb_vs_lr": sanity["regular_xgb_vs_lr"],
            "regular_rule": sanity["regular_rule"],
            "regular_vs_retuned_rule": sanity["regular_pairs"],
            "label_noise": sanity["label_noise"],
        },
    }
    _dump(summary, p.metrics / "benchmark_summary.json")

    # ---- report
    cal = cfg.calendar
    rule_t = comp["usage_drop_rule"]["test_ops"]
    lines = [
        "# KKBox real-data benchmark: does the pipeline hold up on real dated records?",
        "",
        "> **Data:** KKBox WSDM Cup 2018 (Kaggle), a consumer music-streaming service. The raw data is not "
        "redistributable and is not in this repository; this report contains only aggregate results. "
        f"Fixed member sample: {100 * float(kk.get('sample_frac', 1)):.0f}% by a salted hash of the member id "
        f"(salt `{kk.get('sample_salt')}`), drawn before any label was looked at. Protocol, written before the data "
        "was opened: `docs/real_data_validation.md`.",
        "",
        "## Headline",
        "",
    ]
    for m in cands:
        c = pairs[m]
        lines.append(
            f"* **{LABEL[m]} vs the tuned rule (`{rule_variant}`):** {comp[m]['test_ops']['hits_at_k']:.1f} vs "
            f"{rule_t['hits_at_k']:.1f} churners per {k} list slots on {c['n_weeks']} test Mondays "
            f"({cal.test_start} to {cal.test_end}); difference {c['mean_diff']:+.1f} per week (95% CI "
            f"{c['ci_low_conservative']:+.1f} to {c['ci_high_conservative']:+.1f}, widest of the iid and block "
            f"bootstraps; better in {c['weeks_a_better']} of {c['n_weeks']} weeks). "
            f"Verdict: {_verdict(c, LABEL[m], 'the rule')}."
        )
    if xgb_vs_lr is not None:
        lines.append(
            f"* **XGBoost vs logistic regression:** {xgb_vs_lr['mean_diff']:+.1f} per week (95% CI "
            f"{xgb_vs_lr['ci_low_conservative']:+.1f} to {xgb_vs_lr['ci_high_conservative']:+.1f}). Verdict: "
            f"{_verdict(xgb_vs_lr, 'XGBoost', 'logistic regression')}."
        )
    lines += [
        f"* Selected on validation (most churners per {k} on the validation weeks): **{LABEL[selected]}**.",
        "",
        "These count future churners on a weekly list of "
        f"{k}. KKBox has no outreach data, so nothing here says whether contacting them would keep them.",
        "",
        "## What differs from the synthetic run",
        "",
        "* **Label:** KKBox's own definition: the paid membership expires within the 30 days starting on the "
        "Monday and is not renewed within 30 days of expiry. Labels are final 60 days after the Monday, so "
        "blocks are separated by more than 60 days. Only a member's first churn counts; a member who "
        "churned before the Monday is not scored again.",
        "* **No voluntary / involuntary split, no failed charges, no support tickets.** The 'operational' list "
        "falls back to any churn; ticket and payment-failure features are constant zero.",
        "* **Eligibility:** members paid through the Monday. A member whose paid period ended before the Monday "
        "is in the 30-day renewal grace window; the raw population keeps them only if they later renew (a "
        "churner's end date is already in the past), so they would be selected on the future. Those rows, and "
        "members whose period ends on the Monday itself, are excluded."
        + (
            f" Ended before the Monday: {lapsed['rows_ended_before_monday']:,} rows (label-complete weeks), "
            f"churn rate {100 * (lapsed['churn_rate_ended_before_monday'] or 0):.2f}%, against "
            f"{100 * lapsed['churn_rate_paid_through']:.2f}% for members paid through the Monday: that is the "
            f"leak in numbers. Ending on the Monday: {lapsed['rows_ending_on_monday']:,} rows, churn rate "
            f"{100 * (lapsed['churn_rate_ending_on_monday'] or 0):.2f}%."
            if lapsed and "rows_ended_before_monday" in lapsed
            else ""
        ),
        (
            "* **Auto-renew and cancellations** (amendment 11, added after the first published result, which "
            "lacked them; that run is compared below): KKBox-only table `member_events`, read by "
            "`sql/kkbox/05_member_flags.sql`. `auto_renew_on` (the flag on the latest payment before the Monday) "
            "is a feature for every model and drives the `auto_renew_off` rule variant. A member whose latest "
            "transaction before the Monday was a cancellation without a new payment has already said they are "
            "leaving: that goes to a save desk, not a prediction model, so those rows are excluded (protocol "
            "section 2)."
            + (
                f" Excluded: {pending['rows']:,} rows (label-complete weeks), churn rate "
                f"{100 * (pending['churn_rate'] or 0):.1f}% against {100 * pending['churn_rate_kept']:.2f}% "
                "for the members kept."
                if pending
                else ""
            )
            if flags
            else "* **Not mapped (deviations from the protocol):** KKBox's auto-renew flag and its cancellation "
            "transactions (`is_cancel`) do not fit the shared schema, so they are neither features nor an "
            "eligibility filter, and the protocol's 'auto-renew off' rule variant could not be run. Both are "
            "strong churn signals on KKBox, so every list here is weaker than one that used them; the "
            "comparison is still like for like."
        ),
        "* **No forward block:** the labels of the weeks after the test block are not final by the end of the "
        "data (2017-03-31).",
        "",
        "## 1. Weekly prevalence",
        "",
        _md(prev, ".3f"),
        "",
        "## 2. Baseline: the rule, tuned like the models",
        "",
        f"Every variant was scored on the validation weeks; the best (`{rule_variant}`) is the rule on test. "
        "`soonest_renewal` (fewest days until the paid period ends) was added for KKBox before the data was "
        "opened, as the protocol's 'days to expiry' variant"
        + (
            "; `auto_renew_off` (auto-renew off first, then the soonest expiry) is the protocol's "
            "'auto-renew off' variant, run once the flag was mapped (amendment 11)."
            if flags
            else "."
        ),
        "",
        _md(rule_log, ".3f"),
        "",
        "## 3. Top-k performance",
        "",
        _md(top, ".3f"),
        "",
        f"A random list's precision and PR-AUC both equal the base rate ({100 * rule_t['base_rate']:.2f}%).",
        "",
        "Paired weekly difference against the rule:",
        "",
        _md(paired, ".2f"),
        "",
        "![weekly precision](figures/weekly_precision_at_100.png)",
        "",
        "## 4. Calibration of the call list",
        "",
        "Raw model probabilities (fitted on train + validation weeks, not recalibrated) summed over each week's "
        "list, against the churners actually on it:",
        "",
        _md(calib, ".2f"),
        "",
        "## 5. Who does the selected model miss?",
        "",
    ]
    for by, title in (
        ("tenure_bucket", "tenure"),
        ("plan_price", "plan price (list price per 30 days, NTD)"),
        ("billing_cycle", "billing cycle (of the first paid plan)"),
    ):
        lines += [
            f"### By {title}",
            "",
            f"{LABEL[selected]}:",
            "",
            _md(seg[by][0]),
            "",
            "Rule:",
            "",
            _md(seg[by][1]),
            "",
        ]
    if cases is not None:
        # Member-level rows stay local: the competition rules (section 7B) forbid publishing the
        # data, and a row describing one member is data. artifacts/ is git-ignored.
        local = p.artifacts / "benchmark_case_files.md"
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(
            "\n".join(
                [
                    "# KKBox case files (LOCAL ONLY: member-level rows, never commit or share)",
                    "",
                    "Highest-ranked members who did **not** churn (XGBoost):",
                    "",
                    _md(cases["false_positives"].drop(columns=CONSTANT_ON_KKBOX), ".2f"),
                    "",
                    "Churners the list missed, ranked furthest down:",
                    "",
                    _md(cases["false_negatives"].drop(columns=CONSTANT_ON_KKBOX), ".2f"),
                ]
            ),
            encoding="utf-8",
        )
        lines += [
            "### What drives the XGBoost score",
            "",
            "![importance](figures/shap_importance.png)",
            "",
            f"Ranked by mean absolute SHAP value on test weeks: {', '.join(f'`{n}`' for n in imp.index[:5])}. "
            f"`{imp.index[0]}` dominates ({imp.iloc[0] / imp.iloc[1]:.1f}x the next feature). Recent listening "
            "ranks lower than in the synthetic world, partly because expiry, auto-renew and plan already "
            "separate the clearest cases.",
            "",
            "Member-level case files (top false positives, furthest-ranked missed churners, with SHAP "
            "reasons) were reviewed locally but are not published: the competition rules forbid making the "
            "data available, and a row describing one member is data. Only aggregates appear in this report.",
            "",
        ]
    leaky_path = p.metrics / "leaky_first_run.json"
    if leaky_path.exists():
        lk = json.loads(leaky_path.read_text(encoding="utf-8"))
        before = {_rule_key(r["model"]): r for r in lk["top_k"]}
        nf_path = p.metrics / "no_flags_run.json"
        # With the flags mapped, "after the fix" is the run that fixed the leak and nothing else.
        fixed = (
            json.loads(nf_path.read_text(encoding="utf-8"))["top_k"]
            if flags and nf_path.exists()
            else top.to_dict("records")
        )
        after_name = "leak fixed (no flags)" if flags and nf_path.exists() else "this run"
        rows = [
            {
                "model": r["model"],
                f"first run: test churners per {k}": before.get(_rule_key(r["model"]), {}).get(
                    f"test churners per {k}"
                ),
                f"{after_name}: test churners per {k}": r[f"test churners per {k}"],
                "first run: test PR-AUC": before.get(_rule_key(r["model"]), {}).get("test PR-AUC"),
                f"{after_name}: test PR-AUC": r["test PR-AUC"],
            }
            for r in fixed
        ]
        lines += [
            "## A leak found in the first run",
            "",
            "The first complete run put 85-91 future churners in every weekly list of 100 at a 3.9% base rate, so "
            "it was investigated before anything was reported. It had a real leak: on KKBox the members file and "
            "the listening logs cover the same members, and that subset leans toward members still present in "
            "2017. A member missing from it has no listening rows at all, so 'no listening data' partly meant "
            "'left early'. The cohort is now members with a members-file record (`docs/real_data_validation.md`, "
            "amendment 10, made after that result and reported as such). Removing the leak barely changed the "
            "headline, so the leak was not what made the lists so strong; the post-hoc checks below show what "
            "does. Same weeks"
            + (
                "; the second run is the one that fixed the leak and changed nothing else (before the "
                "auto-renew and cancellation flags):"
                if after_name != "this run"
                else ", same code:"
            ),
            "",
            _md(pd.DataFrame(rows), ".3f"),
            "",
        ]
    nf_path = p.metrics / "no_flags_run.json"
    if flags and nf_path.exists():
        nf = json.loads(nf_path.read_text(encoding="utf-8"))
        nf_top = {_rule_key(r["model"]): r for r in nf["top_k"]}
        nf_rule = nf.get("rule_variant")
        nf_base = nf["top_k"][0].get("test base rate")
        rows = []
        for r in top.to_dict("records"):
            old = nf_top.get(_rule_key(r["model"]), {})
            is_rule = _rule_key(r["model"]) == "Rule"
            rows.append(
                {
                    "model": f"Rule (`{nf_rule}` -> `{rule_variant}`)" if is_rule else r["model"],
                    f"without flags: test churners per {k}": old.get(f"test churners per {k}"),
                    f"with flags: test churners per {k}": r[f"test churners per {k}"],
                    "without flags: test PR-AUC": old.get("test PR-AUC"),
                    "with flags: test PR-AUC": r["test PR-AUC"],
                }
            )
        rows = pd.DataFrame(rows)
        lines += [
            "## What the auto-renew and cancellation flags changed",
            "",
            "The first published run (commit 3f61d76) had neither flag. Same members, weeks and code otherwise; "
            "the eligible population is smaller now because members with a cancellation on file are excluded, "
            "so the base rates differ and the counts are not a pure feature effect (test base rate "
            + (f"{100 * nf_base:.2f}% without, " if nf_base else "")
            + f"{100 * rule_t['base_rate']:.2f}% with). The rule row compares the tuned rule of each run.",
            "",
            _md(rows.astype(object).where(rows.notna(), ""), ".3f"),
            "",
        ]
    cm, nz = sanity["composition"], sanity["label_noise"]
    reg_x = sanity["regular_xgb_vs_lr"]
    lines += [
        "## Why the lists are so strong: post-hoc checks",
        "",
        "*Not part of the pre-registered protocol; run after the headline was seen, to explain it.*",
        "",
        f"* **Free trials fill much of the list.** {100 * cm['list_slots_on_short_plans']:.0f}% of the "
        f"{LABEL[selected]} list slots go to members on plans shorter than 30 days (mostly 7-day plans; "
        f"median price {cm['short_plan_median_price']:.0f}, i.e. free trials), who are "
        f"{100 * cm['short_plan_share_of_members']:.1f}% of eligible members. A trial that is about to end and "
        "was never used almost never converts, which is real but is a different decision from retaining a "
        "paying subscriber.",
        f"* **Regular subscribers only** (plans of 30 days or more, ~{sanity['regular_per_week']:,.0f} members a "
        f"week, base rate {100 * sanity['regular_base_rate']:.2f}%), same frozen models and test weeks:",
        "",
        _md(
            sanity["regular"]
            .astype({"weeks better": "Int64"} if "weeks better" in sanity["regular"] else {})
            .astype(object)
            .where(sanity["regular"].notna(), ""),
            ".2f",
        ),
        "",
    ]
    rr = sanity["regular_rule"]
    if rr is not None:
        tl = ", ".join(f"`{r['variant']}` {r['val_churners_per_k']:.1f}" for r in rr["tuning_log"])
        lines += [
            "  The main rule was tuned with trials included, so it could be a weak bar here. The rule was "
            "therefore also re-tuned on the validation weeks' regular subscribers only (validation churners per "
            f"{k}: {tl}); `{rr['variant']}` won"
            + (
                ", the same variant as on all members, so the bar is the same rule."
                if rr["variant"] == rule_variant
                else ", and the model comparisons above are against it."
            )
            + " Models were not re-tuned; they keep the settings chosen on all members.",
            "",
        ]
    if reg_x is not None:
        lines += [
            f"  XGBoost vs logistic regression on this group: {reg_x['mean_diff']:+.1f} per week (95% CI "
            f"{reg_x['ci_low_conservative']:+.1f} to {reg_x['ci_high_conservative']:+.1f}).",
            "",
        ]
    lines += [
        f"* **Label noise.** KKBox's churn label comes from transactions. {100 * nz['listen_after_grace_not_on_list']:.1f}% "
        "of labelled churners *not* on the list still listen more than 30 days after their churn date, which "
        "should not happen if the membership really ended, so some of those labels are probably renewals "
        "missing from the files. "
        f"Only {100 * nz['listen_after_grace_on_list']:.1f}% of the churners *on* the list do, so the list's "
        "count is not inflated by bad labels; the noise mostly hides churners the list could not have found anyway.",
        "",
        "## Leakage checks",
        "",
        "**Split gaps** (label lag = 30-day horizon + 30-day grace):",
        "",
        _md(gaps),
        "",
        f"**Point-in-time recomputation** on three test Mondays ({n_pit_accounts:,} randomly chosen members): every "
        "record on or after the Monday deleted, features rebuilt, compared with production:",
        "",
        _md(pit),
        "",
        "**Single-feature screen** (training weeks; AUC >= 0.90 alone would be suspect):",
        "",
        _md(screen.head(8)),
        "",
    ]
    if syn:
        sr = syn["usage_drop_rule"]["test_ops"]
        rows = [
            {
                "": f"rule churners per {k}",
                "synthetic (voluntary, test)": sr["hits_at_k"],
                "KKBox (any churn, test)": rule_t["hits_at_k"],
            },
            {
                "": "base rate",
                "synthetic (voluntary, test)": sr["base_rate"],
                "KKBox (any churn, test)": rule_t["base_rate"],
            },
        ]
        for m in cands:
            if m in syn:
                rows.append(
                    {
                        "": f"{LABEL[m]} churners per {k}",
                        "synthetic (voluntary, test)": syn[m]["test_ops"]["hits_at_k"],
                        "KKBox (any churn, test)": comp[m]["test_ops"]["hits_at_k"],
                    }
                )
                rows.append(
                    {
                        "": f"{LABEL[m]} PR-AUC / base rate",
                        "synthetic (voluntary, test)": syn[m]["test_ops"]["pr_auc"]
                        / sr["base_rate"],
                        "KKBox (any churn, test)": comp[m]["test_ops"]["pr_auc"]
                        / rule_t["base_rate"],
                    }
                )
        lines += [
            "## 6. Next to the synthetic world",
            "",
            "Different businesses, labels and base rates, so the levels are not comparable; the question is "
            "which conclusions carry over.",
            "",
            _md(pd.DataFrame(rows), ".3f"),
            "",
        ]
    out = p.reports / "benchmark_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    return out


def leakage_features() -> list[str]:
    from churnlab.models.features import NUMERIC

    return NUMERIC
