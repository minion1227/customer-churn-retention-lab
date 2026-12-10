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
import mimetypes
import re
from datetime import date
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from churnlab.api.cache import Cache
from churnlab.api.params import ListSize
from churnlab.config import load_config
from churnlab.evaluation.explain import shap_reasons
from churnlab.models.calibration import base_pipeline
from churnlab.models.features import FEATURES, NUMERIC, add_derived
from churnlab.pipeline import Paths

app = FastAPI(
    title="Churn & Retention Lab API",
    version="0.1.0",
    description="Weekly churn-risk list and experiment assignments. Data is SYNTHETIC.",
)
cache = Cache()

_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def invalid(loc: tuple, msg: str, value=None) -> RequestValidationError:
    """A 422 shaped like FastAPI's own validation errors, as the OpenAPI schema declares."""
    return RequestValidationError([{"type": "value_error", "loc": loc, "msg": msg, "input": value}])


def parse_week(week: str, loc: tuple = ("path", "week")) -> pd.Timestamp:
    """A scoring Monday written exactly as YYYY-MM-DD: no time of day, no zone, no 'today'.

    Strict on purpose: one spelling per week keeps responses and cache keys canonical.
    """
    try:
        if not _ISO_DATE.fullmatch(week):
            raise ValueError(week)
        return pd.Timestamp(date.fromisoformat(week))
    except (ValueError, OverflowError):  # bad shape, impossible date, or year 0000
        raise invalid(loc, f"invalid week {week!r}: expected a date as YYYY-MM-DD", week) from None


def call_list_order(cur: pd.DataFrame) -> pd.DataFrame:
    """The call list in the one order every endpoint uses: accounts in dunning go to billing, the
    rest by risk (highest first), exact ties broken by account id so ranks never disagree."""
    return (
        cur[cur["in_dunning"] == 0]
        .sort_values(["churn_probability", "account_id"], ascending=[False, True], kind="stable")
        .reset_index(drop=True)
    )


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
    return {"status": "ok", "cache": cache.status()}


@app.get("/lists/latest")
def latest_list(k: ListSize = None):
    _, _, _, _, snap = _state()
    return weekly_list(str(snap["scoring_date"].max().date()), k)


@app.get("/lists/{week}")
def weekly_list(week: str, k: ListSize = None):
    cfg = _state()[0]
    wk = parse_week(week)  # validate and canonicalize before touching the cache
    week = str(wk.date())
    k = k or cfg.capacity
    key = f"list:{week}:{k}"
    if (hit := cache.get(key)) is not None:
        return hit
    top = call_list_order(_score_week(wk)).head(k)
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
    wk = parse_week(week, ("query", "week")) if week else snap["scoring_date"].max()
    cur = _score_week(wk)
    row = cur[cur["account_id"] == account_id]
    if row.empty:
        if not (snap["account_id"] == account_id).any():
            raise HTTPException(404, f"account {account_id} not found")
        raise HTTPException(
            404, "account not eligible that week (inactive or pending cancellation)"
        )
    # Rank on the same list the team calls: accounts in dunning go to billing, not the call list.
    in_dunning = bool(row["in_dunning"].iloc[0])
    p = row["churn_probability"].iloc[0]
    rank = None
    if not in_dunning:
        order = call_list_order(cur)["account_id"].to_numpy()
        rank = int(np.flatnonzero(order == account_id)[0]) + 1
    return {
        "account_id": account_id,
        "scoring_date": str(wk.date()),
        "churn_probability": round(float(p), 4),
        "in_dunning": in_dunning,
        "call_list_rank": rank,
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
    loc = ("body", "features")
    # Check and convert the payload first: problems here are the caller's (422) ...
    try:
        x = add_derived(pd.DataFrame([req.features]))[FEATURES]
        x[NUMERIC] = x[NUMERIC].apply(pd.to_numeric).astype(float)
        if np.isinf(x[NUMERIC].to_numpy()).any():
            raise ValueError("numeric features must be finite")
    except KeyError as e:
        raise invalid(loc, f"missing feature: {e}") from None
    except (ValueError, TypeError, OverflowError) as e:  # e.g. a count sent as text, or 1e400
        raise invalid(loc, f"invalid feature value: {e}") from None
    # ... but a failure inside the model is ours, so it stays a 500 that alerting can see.
    p = float(prod.predict_proba(x)[:, 1][0])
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
ASSETS = ("app.css", "charts.js", "app.js")
app.include_router(ui_router)
# the dashboard photos are WebP, which some platforms' MIME tables (Windows among them) do not list
mimetypes.add_type("image/webp", ".webp")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def revalidate_static(request, call_next):
    """Browsers may reuse a cached asset without asking; make them check (a cheap 304)."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def dashboard_html() -> str:
    """index.html with each asset URL tagged by the file's last change, so a new stylesheet or
    script is a new URL: the page can never pair fresh HTML with a stale cached asset."""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    for name in ASSETS:
        version = (STATIC_DIR / name).stat().st_mtime_ns
        html = html.replace(f'/static/{name}"', f'/static/{name}?v={version}"')
    return html


@app.get("/", include_in_schema=False)
def dashboard():
    return HTMLResponse(dashboard_html(), headers={"Cache-Control": "no-cache"})
