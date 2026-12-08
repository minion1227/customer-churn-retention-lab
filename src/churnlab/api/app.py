"""REST API for the retention team's tools.

    uvicorn churnlab.api.app:app --reload

Dashboard
  GET  /                             retention dashboard (static HTML/JS, data from /api/*)

Endpoints
  GET  /health
  GET  /lists/latest                 this week's ranked top-k list with reason codes
  GET  /lists/{week}                 list for a given scoring Monday (YYYY-MM-DD)
  GET  /accounts/{account_id}        risk and reasons for one account (latest or ?week=)
  POST /score                        score a feature payload with the production model
  GET  /experiment/assignment/{id}   sticky experiment arm for an account
  GET  /metrics/models               offline model comparison summary
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from churnlab.api.cache import Cache
from churnlab.config import load_config
from churnlab.evaluation.explain import shap_reasons
from churnlab.models.calibration import base_pipeline
from churnlab.models.features import FEATURES, add_derived
from churnlab.pipeline import Paths

app = FastAPI(
    title="Churn & Retention Lab API",
    version="0.1.0",
    description="Weekly churn-risk list and experiment assignments. Data is SYNTHETIC.",
)
cache = Cache()


@lru_cache
def _state():
    cfg = load_config()
    p = Paths(cfg)
    prod = joblib.load(p.models / "production_model.joblib")
    snap = add_derived(pd.read_parquet(p.snapshots))
    return cfg, p, prod, base_pipeline(prod), snap


def _score_week(week: pd.Timestamp) -> pd.DataFrame:
    cfg, _, prod, xgb, snap = _state()
    cur = snap[snap["scoring_date"] == week].reset_index(drop=True)
    if cur.empty:
        raise HTTPException(404, f"no snapshot for {week.date()}")
    cur["churn_probability"] = prod.predict_proba(cur[FEATURES])[:, 1]
    return cur


@app.get("/health")
def health():
    return {"status": "ok", "cache": cache.backend}


@app.get("/lists/latest")
def latest_list(k: int | None = None):
    _, _, _, _, snap = _state()
    return weekly_list(str(snap["scoring_date"].max().date()), k)


@app.get("/lists/{week}")
def weekly_list(week: str, k: int | None = None):
    cfg = _state()[0]
    k = k or cfg.capacity
    key = f"list:{week}:{k}"
    if (hit := cache.get(key)) is not None:
        return hit
    cur = _score_week(pd.Timestamp(week))
    cur = cur[cur["in_dunning"] == 0]  # failing renewals -> billing workflow, not the call list
    top = cur.sort_values("churn_probability", ascending=False).head(k).reset_index(drop=True)
    top["reasons"] = shap_reasons(_state()[3], top)["reasons"].to_numpy()
    out = {
        "scoring_date": week,
        "k": k,
        "data": "synthetic",
        "accounts": [
            {
                "rank": i + 1,
                "account_id": int(r.account_id),
                "churn_probability": round(float(r.churn_probability), 4),
                "reasons": r.reasons,
                "plan": r.plan,
                "billing_cycle": r.billing_cycle,
            }
            for i, r in enumerate(top.itertuples())
        ],
    }
    cache.set(key, out)
    return out


@app.get("/accounts/{account_id}")
def account_risk(account_id: int, week: str | None = None):
    _, _, _, xgb, snap = _state()
    wk = pd.Timestamp(week) if week else snap["scoring_date"].max()
    cur = _score_week(wk)
    row = cur[cur["account_id"] == account_id]
    if row.empty:
        raise HTTPException(
            404, "account not eligible that week (inactive or pending cancellation)"
        )
    # Rank on the same list the team calls: accounts in dunning go to billing, not the call list.
    in_dunning = bool(row["in_dunning"].iloc[0])
    callable_ = cur[cur["in_dunning"] == 0]
    p = row["churn_probability"].iloc[0]
    return {
        "account_id": account_id,
        "scoring_date": str(wk.date()),
        "churn_probability": round(float(p), 4),
        "in_dunning": in_dunning,
        "call_list_rank": None
        if in_dunning
        else int((callable_["churn_probability"] > p).sum()) + 1,
        "routed_to": "billing (dunning workflow)" if in_dunning else "retention call list",
        "eligible_accounts": len(cur),
        "reasons": shap_reasons(xgb, row.reset_index(drop=True))["reasons"].iloc[0],
    }


class ScoreRequest(BaseModel):
    features: dict = Field(
        ..., description="one snapshot row: raw feature columns as produced by the SQL pipeline"
    )


@app.post("/score")
def score(req: ScoreRequest):
    _, _, prod, _, _ = _state()
    row = pd.DataFrame([req.features])
    try:
        row = add_derived(row)
        p = float(prod.predict_proba(row[FEATURES])[:, 1][0])
    except KeyError as e:
        raise HTTPException(422, f"missing feature: {e}") from e
    return {"churn_probability": round(p, 4)}


@app.get("/experiment/assignment/{account_id}")
def assignment(account_id: int):
    _, p, _, _, _ = _state()
    path = p.artifacts / "experiment" / "assignments.parquet"
    if not path.exists():
        raise HTTPException(404, "no experiment assignments yet")
    a = pd.read_parquet(path)
    row = a[a["account_id"] == account_id]
    if row.empty:
        return {"account_id": account_id, "arm": None, "note": "never in the eligible pool"}
    r = row.iloc[0]
    return {
        "account_id": account_id,
        "arm": r["arm"],
        "assigned_week": str(pd.Timestamp(r["assigned_week"]).date()),
    }


@app.get("/metrics/models")
def model_metrics():
    _, p, _, _, _ = _state()
    comp = json.load(open(p.models / "model_comparison.json", encoding="utf-8"))
    return {
        m: {"test": {k: v for k, v in d["test"].items() if isinstance(v, int | float)}}
        for m, d in comp.items()
    }


# --------------------------------------------------------------------------- dashboard
from churnlab.api.ui import router as ui_router  # noqa: E402

STATIC_DIR = Path(__file__).parent / "static"
app.include_router(ui_router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC_DIR / "index.html")
