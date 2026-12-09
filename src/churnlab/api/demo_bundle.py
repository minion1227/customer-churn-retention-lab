"""Export the dashboard's data as a small static bundle for the hosted demo on GitHub Pages.

    churnlab export-demo                      # writes demo/bundle/ (committed, ~7 MB)
    churnlab build-site                       # bundle + dashboard -> _site/ (see static_site.py)

The hosted demo is the same dashboard, served as static files, so it needs no model, no
XGBoost and no server. Every number comes from the same functions the API's dashboard
endpoints use (churnlab.api.ui), so the two can't disagree.

Contents
  meta.json          weeks, blocks, capacity, latest week
  summaries.json     one summary per scoring Monday (the tiles above the call list)
  lists.parquet      every week's call list with SHAP reasons and outcomes
  history.parquet    weekly risk, call-list rank and activity for every account that was ever listed
  accounts.parquet   profile, outcome and experiment arm for those accounts
  models.json / experiment.json / monitoring.json   the other three dashboard pages
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from churnlab.config import PROJECT_ROOT
from churnlab.models.features import FEATURES

DEFAULT_OUT = PROJECT_ROOT / "demo" / "bundle"
PROFILE = [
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


def _write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _outcome(complete: pd.Series, churned: pd.Series) -> pd.Series:
    out = pd.Series(None, index=complete.index, dtype="object")
    out[complete.astype(bool)] = "stayed"
    out[complete.astype(bool) & (churned == 1)] = "churned"
    return out


def history_frame(api, ids: set[int]) -> pd.DataFrame:
    """Weekly rows for `ids`, matching /api/accounts/{id}/history, plus that week's call-list rank.

    Scores the whole snapshot table once instead of once per account.
    """
    _, _, prod, _, snap = api._state()
    scored = snap.assign(churn_probability=prod.predict_proba(snap[FEATURES])[:, 1])
    # rank on the list the team calls (dunning accounts go to billing and get no rank), in the
    # API's own order; "eligible" counts everyone scored that Monday, as /accounts/{id} does
    ranks = []
    for _, cur in scored.groupby("scoring_date", sort=True):
        ordered = api.call_list_order(cur.reset_index(drop=True))
        ranks.append(
            ordered[["account_id", "scoring_date"]].assign(
                call_list_rank=range(1, len(ordered) + 1)
            )
        )
    rows = scored[scored["account_id"].isin(ids)].merge(
        pd.concat(ranks, ignore_index=True), on=["account_id", "scoring_date"], how="left"
    )
    rows["eligible_accounts"] = (
        scored.groupby("scoring_date").size().reindex(rows["scoring_date"]).to_numpy()
    )
    return pd.DataFrame(
        {
            "account_id": rows["account_id"].astype("int64"),
            "week": rows["scoring_date"].dt.strftime("%Y-%m-%d"),
            "churn_probability": rows["churn_probability"].astype("float64"),
            "in_dunning": rows["in_dunning"].astype(bool),
            "login_days_30": rows["login_days_30"],
            "open_tickets": rows["open_tickets"],
            "outcome": _outcome(rows["label_complete"], rows["churn_30d"]),
            "call_list_rank": rows["call_list_rank"].astype("Int64"),
            "eligible_accounts": rows["eligible_accounts"].astype("int64"),
        }
    ).sort_values(["account_id", "week"], ignore_index=True)


def accounts_frame(api, ids: set[int]) -> pd.DataFrame:
    """One row per account: profile from its last active Monday, outcome and experiment arm."""
    _, p, _, _, snap = api._state()
    rows = snap[snap["account_id"].isin(ids)].sort_values(["account_id", "scoring_date"])
    last = rows.groupby("account_id").tail(1).set_index("account_id")
    first = rows.groupby("account_id")["scoring_date"].min()
    churned = last["label_complete"].astype(bool) & (last["churn_30d"] == 1)
    out = last[PROFILE].copy()
    out["first_week"] = first.dt.strftime("%Y-%m-%d")
    out["last_week"] = last["scoring_date"].dt.strftime("%Y-%m-%d")
    out["churned"] = churned
    out["churn_type"] = last["churn_type"].where(churned, None)
    out["arm"] = None
    out["assigned_week"] = None
    path = p.artifacts / "experiment" / "assignments.parquet"
    if path.exists():
        a = pd.read_parquet(path).drop_duplicates("account_id").set_index("account_id")
        a = a.reindex(out.index)
        out["arm"] = a["arm"].where(a["arm"].notna(), None)
        out["assigned_week"] = pd.to_datetime(a["assigned_week"]).dt.strftime("%Y-%m-%d")
    return out.reset_index()


def export(out: Path = DEFAULT_OUT, config: str | None = None) -> dict:
    """Write the bundle to `out` and return a short manifest."""
    if config:
        os.environ["CHURNLAB_CONFIG"] = str(config)
    from churnlab.api import app as api
    from churnlab.api import ui

    api._state.cache_clear()
    ui._models_payload.cache_clear()
    ui._experiment_payload.cache_clear()
    cfg = api._state()[0]

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    weeks = ui.weeks()
    summaries, lists = [], []
    for w in weeks["weeks"]:
        view = ui.week_view(w["week"], cfg.capacity)
        summaries.append(view["summary"])
        for a in view["accounts"]:
            lists.append({"week": w["week"], **a, "reasons": "; ".join(a["reasons"])})
    lists = pd.DataFrame(lists)
    ids = set(lists["account_id"].astype(int))

    _write_json({**weeks, "k": cfg.capacity, "data": "synthetic"}, out / "meta.json")
    _write_json(summaries, out / "summaries.json")
    lists.to_parquet(out / "lists.parquet", index=False)
    history_frame(api, ids).to_parquet(out / "history.parquet", index=False)
    accounts_frame(api, ids).to_parquet(out / "accounts.parquet", index=False)
    _write_json(ui.models(), out / "models.json")
    _write_json(ui.experiment(), out / "experiment.json")
    _write_json(ui.monitoring(), out / "monitoring.json")

    files = sorted(out.iterdir())
    return {
        "out": str(out),
        "weeks": len(summaries),
        "accounts": len(ids),
        "bytes": sum(f.stat().st_size for f in files),
        "files": [f.name for f in files],
    }
