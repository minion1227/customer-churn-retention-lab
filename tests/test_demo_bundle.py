"""The hosted demo's static bundle must say exactly what the API says.

Skipped until the sample pipeline has run (CI runs the smoke pipeline first).
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from churnlab.config import PROJECT_ROOT, load_config
from churnlab.pipeline import Paths

SAMPLE = PROJECT_ROOT / "configs" / "sample.yaml"


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    if not (Paths(load_config(SAMPLE)).models / "production_model.joblib").exists():
        pytest.skip("sample artifacts not built: run the sample pipeline first")
    mp = pytest.MonkeyPatch()
    mp.setenv("CHURNLAB_CONFIG", str(SAMPLE))
    mp.delenv("REDIS_URL", raising=False)
    from churnlab.api import app as api
    from churnlab.api import ui
    from churnlab.api.demo_bundle import export

    out = tmp_path_factory.mktemp("bundle")
    manifest = export(out)
    yield out, manifest, api, ui
    api._state.cache_clear()
    mp.undo()


def test_bundle_has_every_week_and_file(bundle):
    out, manifest, _, ui = bundle
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["data"] == "synthetic"
    assert [w["week"] for w in meta["weeks"]] == [w["week"] for w in ui.weeks()["weeks"]]
    assert manifest["weeks"] == len(meta["weeks"])
    for name in ["summaries.json", "lists.parquet", "history.parquet", "accounts.parquet",
                 "models.json", "experiment.json", "monitoring.json"]:  # fmt: skip
        assert (out / name).exists(), name


def test_bundle_lists_match_the_api(bundle):
    out, _, _, ui = bundle
    lists = pd.read_parquet(out / "lists.parquet")
    week = json.loads((out / "meta.json").read_text(encoding="utf-8"))["latest"]
    api_rows = ui.week_view(week)["accounts"]
    mine = lists[lists["week"] == week].sort_values("rank")
    assert mine["account_id"].tolist() == [a["account_id"] for a in api_rows]
    assert mine["reasons"].tolist() == ["; ".join(a["reasons"]) for a in api_rows]


def test_bundle_history_matches_the_api(bundle):
    out, _, api, ui = bundle
    hist = pd.read_parquet(out / "history.parquet")
    accts = pd.read_parquet(out / "accounts.parquet").set_index("account_id")
    for account_id in hist["account_id"].drop_duplicates().head(3):
        want = ui.account_history(int(account_id))
        mine = hist[hist["account_id"] == account_id]
        assert mine["week"].tolist() == [h["week"] for h in want["history"]]
        assert mine["churn_probability"].tolist() == pytest.approx(
            [h["churn_probability"] for h in want["history"]]
        )
        assert mine["outcome"].tolist() == [h["outcome"] for h in want["history"]]
        a = accts.loc[account_id]
        assert bool(a["churned"]) == want["churned"]
        assert (a["arm"] if isinstance(a["arm"], str) else None) == (want["experiment"] or {}).get(
            "arm"
        )
        # the rank and denominator the account page shows, for its last week
        last = mine.iloc[-1]
        risk = api.account_risk(int(account_id), last["week"])
        rank = last["call_list_rank"]
        assert (None if pd.isna(rank) else int(rank)) == risk["call_list_rank"]
        assert last["eligible_accounts"] == risk["eligible_accounts"]


# --------------------------------------------------------------------------- the static site
@pytest.fixture(scope="module")
def site(bundle, tmp_path_factory):
    from churnlab.api.static_site import build

    out_bundle, _, api, ui = bundle
    out = tmp_path_factory.mktemp("site")
    build(out, out_bundle)
    return out, api, ui


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_site_page_is_one_file_with_the_shim_first(site):
    """index.html carries the stylesheet, the shim, charts.js and app.js (in that order) and the
    landing data, so drawing the first view needs no request after the page itself."""
    import re

    from churnlab.api.static_site import SHIM, STATIC

    out, _, _ = site
    html = (out / "index.html").read_text(encoding="utf-8")
    assert '="/static/' not in html and 'href="/docs"' not in html  # Pages serves from a subpath
    assert not re.search(r'<script[^>]*\ssrc=|<link[^>]*rel="stylesheet"', html)
    assert (STATIC / "app.css").read_text(encoding="utf-8").strip() in html
    shim, charts, app = (
        html.index(f.read_text(encoding="utf-8").strip())
        for f in [SHIM, STATIC / "charts.js", STATIC / "app.js"]
    )
    assert shim < charts < app
    boot = re.search(r'<script type="application/json" id="site-data">(.*?)</script>', html, re.S)
    assert boot and html.index(boot.group(0)) < shim
    landing = json.loads(boot.group(1))
    assert {"weeks.json", "meta.json"} <= set(landing)
    for name, body in landing.items():  # the same answers the data files give
        assert body == _load(out / "data" / name), name
    for name in ["fonts/inter-latin.woff2", ".nojekyll"]:
        assert (out / name).exists(), name


def test_every_image_the_stylesheet_uses_ships(site):
    """url(img/...) in app.css resolves next to the stylesheet: in the package and in the site."""
    import re

    from churnlab.api.static_site import STATIC

    out, _, _ = site
    css = (STATIC / "app.css").read_text(encoding="utf-8")
    images = set(re.findall(r'url\("(img/[^"]+)"\)', css))
    assert images, "app.css names no photos"
    for rel in sorted(images):
        assert (STATIC / rel).is_file(), f"missing in the package: {rel}"
        assert (out / rel).is_file(), f"missing in the static site: {rel}"


def test_site_data_is_the_api_response(site):
    out, _, ui = site
    data = out / "data"
    assert _load(data / "weeks.json") == ui.weeks()
    week = ui.weeks()["latest"]
    assert _load(data / "week" / f"{week}.json") == ui.week_view(week)
    assert _load(data / "models.json") == ui.models()
    assert _load(data / "experiment.json") == ui.experiment()
    assert _load(data / "monitoring.json") == ui.monitoring()


def test_site_account_shards_decode_to_the_api_history(site):
    out, _, ui = site
    meta = _load(out / "data" / "meta.json")
    checked = 0
    for i in range(meta["shards"]):
        shard = _load(out / "data" / "accounts" / f"{i}.json")
        f = {name: j for j, name in enumerate(shard["fields"])}
        for account_id, a in list(shard["accounts"].items())[:1]:
            assert int(account_id) % meta["shards"] == i
            want = ui.account_history(int(account_id))
            got = [  # the same expansion static-api.js does
                {
                    "week": meta["weeks"][r[f["week"]]],
                    "churn_probability": r[f["churn_probability"]],
                    "in_dunning": r[f["in_dunning"]] == 1,
                    "login_days_30": r[f["login_days_30"]],
                    "open_tickets": r[f["open_tickets"]],
                    "outcome": r[f["outcome"]],
                }
                for r in a["rows"]
            ]
            assert [g["week"] for g in got] == [h["week"] for h in want["history"]]
            for g, h in zip(got, want["history"], strict=True):
                assert g["churn_probability"] == pytest.approx(h["churn_probability"], abs=1e-6)
                assert {k: v for k, v in g.items() if k != "churn_probability"} == {
                    k: v for k, v in h.items() if k != "churn_probability"
                }
            assert a["profile"] == want["profile"]
            assert (a["churned"], a["experiment"]) == (want["churned"], want["experiment"])
            checked += 1
        if checked >= 4:
            break
    assert checked >= 1
