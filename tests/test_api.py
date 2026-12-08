"""API contract tests against the sample world's trained artifacts.

Skipped until the sample pipeline has run (CI runs the smoke pipeline, then this file).
"""

from __future__ import annotations

import json

import pytest

from churnlab.config import PROJECT_ROOT, load_config
from churnlab.pipeline import Paths

SAMPLE = PROJECT_ROOT / "configs" / "sample.yaml"


@pytest.fixture(scope="module")
def client():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    if not (Paths(load_config(SAMPLE)).models / "production_model.joblib").exists():
        pytest.skip("sample artifacts not built: run the sample pipeline first")
    mp = pytest.MonkeyPatch()
    mp.setenv("CHURNLAB_CONFIG", str(SAMPLE))
    mp.delenv("REDIS_URL", raising=False)
    from churnlab.api import app as api

    api._state.cache_clear()
    yield TestClient(api.app), api
    api._state.cache_clear()
    mp.undo()


def test_health(client):
    c, _ = client
    assert c.get("/health").json()["status"] == "ok"


def test_latest_list_respects_capacity_and_excludes_dunning(client):
    c, api = client
    cfg, _, _, _, snap = api._state()
    body = c.get("/lists/latest").json()
    assert body["k"] == cfg.capacity and body["data"] == "synthetic"
    accts = body["accounts"]
    assert 0 < len(accts) <= cfg.capacity
    probs = [a["churn_probability"] for a in accts]
    assert probs == sorted(probs, reverse=True)
    latest = snap[snap["scoring_date"] == snap["scoring_date"].max()].set_index("account_id")
    assert (latest.loc[[a["account_id"] for a in accts], "in_dunning"] == 0).all()
    assert all(a["reasons"] for a in accts)


def test_account_endpoint_and_unknown_week(client):
    c, _ = client
    top = c.get("/lists/latest").json()["accounts"][0]
    r = c.get(f"/accounts/{top['account_id']}").json()
    assert r["churn_probability"] == pytest.approx(top["churn_probability"])
    assert r["call_list_rank"] == 1 and r["in_dunning"] is False  # same ranking as the list
    assert c.get("/lists/1999-01-04").status_code == 404


def test_score_endpoint_validates_payload(client):
    c, api = client
    _, _, _, _, snap = api._state()
    row = snap.iloc[0].drop(["churn_30d", "churn_type"], errors="ignore")
    payload = json.loads(row.to_json(date_format="iso"))  # numpy/NaN/Timestamp -> plain JSON
    ok = c.post("/score", json={"features": payload})
    assert ok.status_code == 200 and 0 <= ok.json()["churn_probability"] <= 1
    assert c.post("/score", json={"features": {"plan": "pro"}}).status_code == 422


def test_dashboard_page_and_assets_are_served(client):
    c, _ = client
    page = c.get("/")
    assert page.status_code == 200 and "Retention Lab" in page.text
    for asset in ["/static/app.js", "/static/charts.js", "/static/app.css"]:
        assert c.get(asset).status_code == 200, asset


def test_dashboard_data_endpoints_are_json_safe(client):
    """Every /api route the dashboard calls must return strict JSON (no NaN), including gap weeks."""
    c, _ = client
    weeks = c.get("/api/weeks").json()
    assert weeks["latest"] and all("week" in w for w in weeks["weeks"])
    wk = c.get(f"/api/week/{weeks['latest']}").json()
    s, accts = wk["summary"], wk["accounts"]
    assert s["accounts_scored"] >= len(accts) > 0
    assert [a["rank"] for a in accts] == list(range(1, len(accts) + 1))
    hist = c.get(f"/api/accounts/{accts[0]['account_id']}/history").json()
    assert hist["history"][-1]["week"] == hist["last_week"]
    assert c.get("/api/accounts/999999999/history").status_code == 404
    assert c.get("/api/models").json()["models"]
    for path in ["/api/experiment", "/api/monitoring"]:  # optional pipeline stages
        assert c.get(path).status_code in (200, 404), path
