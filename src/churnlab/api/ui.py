"""Read-only JSON endpoints behind the retention dashboard (served at `/`).

They reshape artifacts the pipeline already wrote (model comparison, experiment summary,
monitoring) and score snapshot weeks with the production model. Nothing here trains or writes.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache

import pandas as pd
from fastapi import APIRouter, HTTPException

from churnlab.api.params import ListSize
from churnlab.evaluation.explain import shap_reasons
from churnlab.models.features import FEATURES
from churnlab.plots import LABELS as REPORT_LABELS

router = APIRouter(prefix="/api", tags=["dashboard"])

MODEL_LABELS = {
    "usage_drop_rule": "Usage-drop rule",
    "logistic_regression": "Logistic regression",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "mlp_torch": "PyTorch MLP",
    "xgboost": "XGBoost",
}


def _api():
    # imported lazily: app.py includes this router at import time
    from churnlab.api import app as api

    return api


def _clean(obj):
    """JSON-safe: NaN/inf -> None, timestamps -> YYYY-MM-DD, numpy scalars -> Python."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    if hasattr(obj, "item") and not isinstance(obj, str):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _records(df: pd.DataFrame) -> list[dict]:
    return _clean(df.to_dict("records"))


def _read_json(path) -> dict:
    if not path.exists():
        raise HTTPException(404, f"{path.name} not found: run the pipeline first")
    return json.load(open(path, encoding="utf-8"))


# --------------------------------------------------------------------------- weekly list
@router.get("/weeks")
def weeks():
    _, _, _, _, snap = _api()._state()
    blocks = snap.groupby("scoring_date")["block"].first().sort_index()
    return {
        "latest": str(blocks.index.max().date()),
        "weeks": [
            {"week": str(d.date()), "block": b if isinstance(b, str) else None}
            for d, b in blocks.items()
        ],
    }


@router.get("/week/{week}")
def week_view(week: str, k: ListSize = None):
    api = _api()
    cfg, _, _, xgb, _ = api._state()
    wk = api.parse_week(week)  # validate and canonicalize before touching the cache
    week = str(wk.date())
    k = k or cfg.capacity
    key = f"ui:week:{week}:{k}"
    if (hit := api.cache.get(key)) is not None:
        return hit
    cur = api._score_week(wk)
    top = api.call_list_order(cur).head(k)
    top["reasons"] = shap_reasons(xgb, top)["reasons"].to_numpy()
    closed = bool(cur["label_complete"].all())
    summary = {
        "week": week,
        "block": cur["block"].iloc[0] if isinstance(cur["block"].iloc[0], str) else None,
        "k": k,
        "accounts_scored": len(cur),
        "routed_to_billing": int(cur["in_dunning"].sum()),
        "expected_churners_in_list": float(top["churn_probability"].sum()),
        "expected_churners_all": float(cur["churn_probability"].sum()),
        "list_cutoff": float(top["churn_probability"].min()),
        "labels_closed": closed,
        "actual_churners_in_list": int(top["churn_30d"].sum()) if closed else None,
        "actual_churners_all": int(cur["churn_30d"].sum()) if closed else None,
    }
    rows = []
    for i, r in enumerate(top.itertuples()):
        rows.append(
            {
                "rank": i + 1,
                "account_id": int(r.account_id),
                "churn_probability": float(r.churn_probability),
                "reasons": [s for s in str(r.reasons).split("; ") if s],
                "plan": r.plan,
                "billing_cycle": r.billing_cycle,
                "industry": r.industry,
                "mrr": r.mrr,
                "tenure_days": r.tenure_days,
                "days_until_renewal": r.days_until_renewal,
                "login_days_30": r.login_days_30,
                "usage_change": r.usage_change,
                "open_tickets": r.open_tickets,
                "outcome": (None if not closed else ("churned" if r.churn_30d == 1 else "stayed")),
                "churn_type": r.churn_type if closed and r.churn_30d == 1 else None,
            }
        )
    out = _clean({"summary": summary, "accounts": rows})
    api.cache.set(key, out)
    return out


# --------------------------------------------------------------------------- one account
@router.get("/accounts/{account_id}/history")
def account_history(account_id: int):
    api = _api()
    _, p, prod, _, snap = api._state()
    rows = snap[snap["account_id"] == account_id].sort_values("scoring_date")
    if rows.empty:
        raise HTTPException(404, f"account {account_id} was never active on a scoring Monday")
    rows = rows.assign(churn_probability=prod.predict_proba(rows[FEATURES])[:, 1])
    last = rows.iloc[-1]
    arm = None
    path = p.artifacts / "experiment" / "assignments.parquet"
    if path.exists():
        a = pd.read_parquet(path)
        hit = a[a["account_id"] == account_id]
        if not hit.empty:
            arm = {
                "arm": hit["arm"].iloc[0],
                "assigned_week": str(pd.Timestamp(hit["assigned_week"].iloc[0]).date()),
            }
    churned = bool(last["label_complete"]) and last["churn_30d"] == 1
    history = [
        {
            "week": str(r.scoring_date.date()),
            "churn_probability": r.churn_probability,
            "in_dunning": bool(r.in_dunning),
            "login_days_30": r.login_days_30,
            "open_tickets": r.open_tickets,
            "outcome": (
                None if not r.label_complete else ("churned" if r.churn_30d == 1 else "stayed")
            ),
        }
        for r in rows.itertuples()
    ]
    profile = {
        c: last[c]
        for c in [
            "plan",
            "billing_cycle",
            "mrr",
            "seats",
            "industry",
            "company_size",
            "region",
            "acquisition_channel",
            "tenure_days",
        ]
    }
    return _clean(
        {
            "account_id": account_id,
            "profile": profile,
            "first_week": history[0]["week"],
            "last_week": history[-1]["week"],
            "churned": churned,
            "churn_type": last["churn_type"] if churned else None,
            "experiment": arm,
            "history": history,
        }
    )


# --------------------------------------------------------------------------- models
@lru_cache
def _models_payload() -> dict:
    cfg, p, _, _, _ = _api()._state()
    k = cfg.capacity
    comp = _read_json(p.models / "model_comparison.json")
    weekly = pd.read_csv(p.models / "test_weekly_metrics.csv")
    ev_path = p.metrics / "evaluation_summary.json"
    ev = json.load(open(ev_path, encoding="utf-8")) if ev_path.exists() else {}

    # the operational list (dunning routed to billing, hit = voluntary churner): the selection basis
    op = ev.get("operational", {})
    pairs = {(r["model"], r["period"]): r for r in op.get("paired_vs_rule", [])}
    ops = []
    for m, d in comp.items():
        if "test_ops" not in d:
            continue
        lab = MODEL_LABELS.get(m, m)
        # the evaluation summary names models with the report's labels (churnlab.plots.LABELS)
        rep_lab = REPORT_LABELS.get(m, lab)
        t, f = pairs.get((rep_lab, "test"), {}), pairs.get((rep_lab, "forward"), {})
        ops.append(
            {
                "model": m,
                "label": lab,
                "val_per_k": d["val_ops"]["hits_at_k"],
                "voluntary_per_k": d["test_ops"]["hits_at_k"],
                "forward_per_k": d["forward_ops"]["hits_at_k"],
                "pr_auc": d["test_ops"]["pr_auc"],
                "raw_hits_per_k": d["test"]["hits_at_k"],
                "vs_rule": t.get("extra voluntary / week vs rule"),
                "vs_rule_lo": t.get("block CI low"),
                "vs_rule_hi": t.get("block CI high"),
                "vs_rule_weeks_better": t.get("weeks better"),
                "forward_vs_rule": f.get("extra voluntary / week vs rule"),
                "forward_vs_rule_lo": f.get("block CI low"),
                "forward_vs_rule_hi": f.get("block CI high"),
                "forward_weeks_better": f.get("weeks better"),
                "forward_weeks": f.get("weeks"),
            }
        )
    ops_weekly_path = p.models / "weekly_ops_metrics.csv"
    ops_weekly = []
    if ops_weekly_path.exists():
        ow = pd.read_csv(ops_weekly_path)
        ow["week"] = ow["scoring_date"].astype(str).str[:10]
        ops_weekly = _records(ow[["model", "period", "week", "hits_at_k", "n_churners"]])

    models = [
        {
            "model": m,
            "label": MODEL_LABELS.get(m, m),
            "test": {kk: v for kk, v in d["test"].items() if isinstance(v, int | float)},
            "val_precision_at_k": d.get("val", {}).get("precision_at_k"),
            "params": d.get("params", {}),
        }
        for m, d in comp.items()
    ]
    weekly["week"] = weekly["scoring_date"].astype(str)
    return _clean(
        {
            "k": k,
            "models": models,
            "weekly": _records(
                weekly[["model", "week", "hits_at_k", "precision_at_k", "n_churners", "base_rate"]]
            ),
            "ops": ops,
            "ops_weekly": ops_weekly,
            "selected": op.get("selected_on_validation"),
            "runner_up": op.get("runner_up_on_validation"),
            "selected_vs_runner_up": op.get("selected_vs_runner_up"),
            "raw_list_involuntary": op.get("raw_list_involuntary"),
            "date_roles": ev.get("date_roles", []),
            "paired_vs_rule": ev.get("paired_vs_rule", []),
            "xgb_vs_logistic": ev.get("xgb_vs_logistic"),
            "point_in_time": ev.get("point_in_time", []),
            "split_gaps": ev.get("split_gaps", []),
            "leaky_demo": ev.get("leaky_demo", []),
            "test_weeks": [weekly["week"].min(), weekly["week"].max()],
        }
    )


@router.get("/models")
def models():
    return _models_payload()


# --------------------------------------------------------------------------- experiment
@lru_cache
def _experiment_payload() -> dict:
    from churnlab.experiment import analysis as A

    _, p, _, _, _ = _api()._state()
    s = _read_json(p.metrics / "experiment_summary.json")
    out_path = p.reports / "experiment" / "experiment_outcomes.csv"
    df = pd.read_csv(out_path, parse_dates=["assigned_week"]) if out_path.exists() else None
    enrollment, hte = [], {}
    if df is not None:
        e = df.groupby(["assigned_week", "arm"]).size().unstack(fill_value=0).reset_index()
        enrollment = [
            {"week": str(r.assigned_week.date()), "treatment": r.treatment, "control": r.control}
            for r in e.itertuples()
        ]
        for seg in ["risk_tier", "plan", "has_open_ticket", "payment_issue"]:
            if seg in df:
                t = A.heterogeneity(df, seg).rename(columns={seg: "segment"})
                hte[seg] = _records(t)
    keep = [
        "design",
        "risk_threshold",
        "dry_run",
        "srm",
        "assignment_check",
        "permutation",
        "decision_power",
        "decision_power_planned_n",
        "observed_treated_per_week",
        "guardrails",
        "calibration_near_threshold",
        "calibration",
        "itt",
        "adjusted",
        "cace",
        "economics",
        "p_reduction_gt_break_even",
        "p_reduction_gt_0",
        "decision",
        "true_effect_simulated",
        "monte_carlo",
        "peeking",
        "calibration_brier",
    ]
    return _clean({**{k: s.get(k) for k in keep}, "enrollment": enrollment, "hte": hte})


@router.get("/experiment")
def experiment():
    return _experiment_payload()


# --------------------------------------------------------------------------- monitoring
@router.get("/monitoring")
def monitoring():
    _, p, _, _, _ = _api()._state()
    path = p.metrics / "monitoring_weekly.csv"
    if not path.exists():
        raise HTTPException(404, "monitoring_weekly.csv not found: run `churnlab monitor`")
    m = pd.read_csv(path)
    m = m.rename(columns={c: "tenure_psi" for c in m.columns if c.startswith("tenure_days_psi")})
    m["week"] = m.pop("scoring_date").astype(str)
    cfg = _api()._state()[0]
    return {"weeks": _records(m), "thresholds": {"watch": 0.10, "act": 0.25}, "k": cfg.capacity}
