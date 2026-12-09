"""API contract tests against the sample world's trained artifacts.

Skipped until the sample pipeline has run (CI runs the smoke pipeline, then this file).
"""

from __future__ import annotations

import json

import pandas as pd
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
    assert page.headers["cache-control"] == "no-cache"
    for asset in ["/static/app.js", "/static/charts.js", "/static/app.css"]:
        # versioned in the page, so an updated file is never served from a stale cache
        assert f"{asset}?v=" in page.text, asset
        r = c.get(asset)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache", asset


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


def _detail_text(r) -> str:
    return " ".join(e["msg"] for e in r.json()["detail"])


def _payload(api) -> dict:
    row = api._state()[4].iloc[0].drop(["churn_30d", "churn_type"], errors="ignore")
    return json.loads(row.to_json(date_format="iso"))


def test_bad_input_is_a_client_error_not_a_crash(client):
    """Malformed dates, out-of-range list sizes and bad feature values are 422s shaped like
    FastAPI's own validation errors (as /openapi.json declares), never 500s."""
    c, api = client
    latest = str(api._state()[4]["scoring_date"].max().date())
    bad_weeks = [
        "not-a-date",
        "nat",
        "today",
        "-1",
        "0000-01-01",
        "2024-13-45",
        f"{latest}T23:59",  # time of day
        f"{latest}T00:00Z",  # zone
        "1677-09-21T00:12:43.145224193",  # used to overflow when floored to midnight
    ]
    for wk in bad_weeks:
        for path, loc in [
            (f"/lists/{wk}", ["path", "week"]),
            (f"/api/week/{wk}", ["path", "week"]),
            (f"/accounts/1?week={wk}", ["query", "week"]),
        ]:
            r = c.get(path)
            assert r.status_code == 422, path
            assert r.json()["detail"][0]["loc"] == loc and "YYYY-MM-DD" in _detail_text(r), path
    for k in [0, -5, 1001]:
        assert c.get(f"/lists/latest?k={k}").status_code == 422, k
        assert c.get(f"/api/week/{latest}?k={k}").status_code == 422, k
    assert len(c.get("/lists/latest?k=3").json()["accounts"]) == 3
    assert "not found" in c.get("/accounts/999999999").json()["detail"]

    for field, value in [("login_days_30", "lots"), ("mrr", 10**400), ("scoring_month", 10**400)]:
        payload = _payload(api)
        payload[field] = value
        r = c.post("/score", json={"features": payload})
        assert r.status_code == 422 and "invalid feature value" in _detail_text(r), field
    r = c.post("/score", json={"features": {"plan": "pro"}})
    assert r.status_code == 422 and "missing feature" in _detail_text(r)


def test_score_model_failure_is_a_server_error(client, monkeypatch):
    """A fault inside the model is ours: it must stay a 500 so alerting sees it, not a 422."""
    from fastapi.testclient import TestClient

    _, api = client
    prod = api._state()[2]

    def broken(_x):
        raise ValueError("columns are missing: {'open_tickets'}")

    monkeypatch.setattr(prod, "predict_proba", broken)
    r = TestClient(api.app, raise_server_exceptions=False).post(
        "/score", json={"features": _payload(api)}
    )
    assert r.status_code == 500


def test_week_responses_are_canonical_and_callable_directly(client):
    c, api = client
    from churnlab.api import ui

    latest = str(api._state()[4]["scoring_date"].max().date())
    assert c.get(f"/lists/{latest}").json()["scoring_date"] == latest
    # the endpoints still work as plain functions with k omitted (scripts, notebooks)
    cap = api._state()[0].capacity
    assert len(api.weekly_list(latest)["accounts"]) <= cap
    assert api.latest_list()["scoring_date"] == latest
    assert ui.week_view(latest)["summary"]["k"] == cap


def test_tied_scores_rank_the_same_everywhere(client):
    """/lists, /api/week and /accounts share one order: risk descending, then account id."""
    c, api = client
    snap = api._state()[4]
    for week in sorted(snap["scoring_date"].unique())[-30:]:
        cur = api.call_list_order(api._score_week(pd.Timestamp(week)))
        tied = cur[cur["churn_probability"].duplicated(keep=False)]
        if tied.empty:
            continue
        wk = str(pd.Timestamp(week).date())
        k = int(tied.index.max()) + 1  # the list reaches the last tied account
        a = [x["account_id"] for x in c.get(f"/lists/{wk}?k={k}").json()["accounts"]]
        b = [x["account_id"] for x in c.get(f"/api/week/{wk}?k={k}").json()["accounts"]]
        assert a == b == cur["account_id"].head(k).tolist()
        for rank, acct in enumerate(a[-3:], start=k - 2):
            assert c.get(f"/accounts/{acct}?week={wk}").json()["call_list_rank"] == rank
        return
    pytest.skip("no tied scores in the sample's last 30 weeks")
