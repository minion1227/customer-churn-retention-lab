"""Build the hosted demo: the real dashboard as a static site for GitHub Pages.

    churnlab build-site                       # demo/bundle/ + api/static/ -> _site/
    python -m http.server -d _site 8090       # preview it

The dashboard's HTML, CSS and JavaScript are copied unchanged. One extra script, site/static-api.js,
loads first and answers the dashboard's data requests (`/api/*`, `/accounts/{id}`) from JSON files
written here, in the same shapes and with the same errors the FastAPI routes return.

Layout of _site/
  index.html, app.css, charts.js, app.js   the dashboard (asset URLs made relative, content-hashed)
  static-api.js                            the request shim
  data/weeks.json                          GET /api/weeks
  data/week/<YYYY-MM-DD>.json              GET /api/week/{week}
  data/models.json, experiment.json, monitoring.json
  data/meta.json                           shard count, week order, accounts scored per week
  data/accounts/<id % shards>.json         compact weekly rows for /api/accounts/{id}/history and
                                           /accounts/{id}?week=
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import pandas as pd

from churnlab.api.demo_bundle import DEFAULT_OUT as BUNDLE
from churnlab.api.demo_bundle import PROFILE
from churnlab.config import PROJECT_ROOT

STATIC = Path(__file__).parent / "static"
SHIM = Path(__file__).parent / "site" / "static-api.js"
DEFAULT_SITE = PROJECT_ROOT / "_site"
REPO_URL = "https://github.com/minion1227/customer-churn-retention-lab"
# ~23 KB gzipped each: opening an account downloads one shard, so smaller is faster
SHARDS = 256
# the field order of /api/week/{week} accounts, so a static answer is byte-for-byte the API's shape
WEEK_FIELDS = [
    "rank",
    "account_id",
    "churn_probability",
    "reasons",
    "plan",
    "billing_cycle",
    "industry",
    "mrr",
    "tenure_days",
    "days_until_renewal",
    "login_days_30",
    "usage_change",
    "open_tickets",
    "outcome",
    "churn_type",
]
ROW_FIELDS = [
    "week",
    "churn_probability",
    "in_dunning",
    "login_days_30",
    "open_tickets",
    "outcome",
    "call_list_rank",
]


def _plain(v):
    """JSON-safe scalar: NaN/NA -> None, numpy -> Python."""
    if v is None or v is pd.NA:
        return None
    if hasattr(v, "item") and not isinstance(v, str):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def _read(bundle: Path, name: str):
    return json.loads((bundle / name).read_text(encoding="utf-8"))


def week_payloads(bundle: Path) -> dict[str, dict]:
    """{week: the /api/week/{week} response} for every scoring Monday."""
    summaries = {s["week"]: s for s in _read(bundle, "summaries.json")}
    lists = pd.read_parquet(bundle / "lists.parquet").sort_values(["week", "rank"])
    out = {}
    for week, rows in lists.groupby("week", sort=True):
        accounts = []
        for r in rows.to_dict("records"):
            a = {f: _plain(r[f]) for f in WEEK_FIELDS}
            a["reasons"] = [s for s in str(r["reasons"]).split("; ") if s]
            accounts.append(a)
        out[week] = {"summary": summaries[week], "accounts": accounts}
    return out


def account_shards(bundle: Path, weeks: list[str], shards: int = SHARDS) -> list[dict]:
    """Accounts split into `shards` files by id; weekly rows as arrays in ROW_FIELDS order."""
    index = {w: i for i, w in enumerate(weeks)}
    hist = pd.read_parquet(bundle / "history.parquet").sort_values(["account_id", "week"])
    accts = pd.read_parquet(bundle / "accounts.parquet").set_index("account_id")
    out = [{"fields": ROW_FIELDS, "accounts": {}} for _ in range(shards)]
    for account_id, rows in hist.groupby("account_id", sort=True):
        a = accts.loc[account_id]
        arm = _plain(a["arm"])
        out[int(account_id) % shards]["accounts"][str(int(account_id))] = {
            "profile": {c: _plain(a[c]) for c in PROFILE},
            "first_week": a["first_week"],
            "last_week": a["last_week"],
            "churned": bool(a["churned"]),
            "churn_type": _plain(a["churn_type"]),
            "experiment": (
                {"arm": arm, "assigned_week": _plain(a["assigned_week"])} if arm else None
            ),
            "rows": [
                [
                    index[w],
                    round(float(p), 6),
                    int(bool(d)),
                    _plain(lg),
                    _plain(t),
                    None if o is None or (isinstance(o, float) and math.isnan(o)) else o,
                    _plain(r),
                ]
                for w, p, d, lg, t, o, r in zip(
                    rows["week"],
                    rows["churn_probability"],
                    rows["in_dunning"],
                    rows["login_days_30"],
                    rows["open_tickets"],
                    rows["outcome"],
                    rows["call_list_rank"],
                    strict=True,
                )
            ],
        }
    return out


def _versioned(name: str, src: Path) -> str:
    return f"{name}?v={hashlib.sha256(src.read_bytes()).hexdigest()[:10]}"


def page_html(preload: list[str] | None = None, shards: int | None = None) -> str:
    """The dashboard's index.html with relative, content-hashed assets and the shim loaded first.

    `preload`: data files (under data/) the browser should start downloading with the page, before any
    script runs (the landing view's weeks index and latest list). `shards`: the account shard count,
    so the shim can fetch an account's shard without waiting for meta.json first."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    hints = "".join(
        f'  <link rel="preload" href="data/{name}" as="fetch" crossorigin>\n'
        for name in preload or []
    )
    shim_attrs = f' data-shards="{shards}"' if shards else ""
    if html.count('href="/static/fonts/') != 3:
        raise ValueError("index.html changed: expected three font preloads under /static/fonts/")
    html = html.replace('href="/static/fonts/', 'href="fonts/')
    swaps = [
        (
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n',
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n' + hints,
        ),
        ('href="/static/app.css"', f'href="{_versioned("app.css", STATIC / "app.css")}"'),
        (
            '<script src="/static/charts.js"></script>',
            f'<script src="{_versioned("static-api.js", SHIM)}"{shim_attrs}></script>\n'
            f'  <script src="{_versioned("charts.js", STATIC / "charts.js")}"></script>',
        ),
        (
            '<script src="/static/app.js"></script>',
            f'<script src="{_versioned("app.js", STATIC / "app.js")}"></script>',
        ),
        (
            '<a href="/docs" target="_blank" rel="noopener">API reference ↗</a>',
            f'<a href="{REPO_URL}" target="_blank" rel="noopener">Code &amp; full API on GitHub ↗</a>',
        ),
        (
            "<p>All data is <strong>synthetic</strong>. Experiment outcomes are simulated.</p>",
            "<p>All data is <strong>synthetic</strong>. Experiment outcomes are simulated. "
            "A read-only snapshot of the pipeline's output.</p>",
        ),
    ]
    for old, new in swaps:
        if html.count(old) != 1:
            raise ValueError(f"index.html changed: expected exactly one {old!r}")
        html = html.replace(old, new)
    return html


def build(out: Path = DEFAULT_SITE, bundle: Path = BUNDLE) -> dict:
    """Write the static site to `out` (replacing it) and return a short manifest."""
    out, bundle = Path(out), Path(bundle)
    if out.exists():
        shutil.rmtree(out)
    data = out / "data"
    data.mkdir(parents=True)

    meta = _read(bundle, "meta.json")
    weeks = [w["week"] for w in meta["weeks"]]
    payloads = week_payloads(bundle)
    if sorted(payloads) != sorted(weeks):
        raise ValueError("bundle is inconsistent: lists.parquet and meta.json disagree on weeks")
    _dump({"latest": meta["latest"], "weeks": meta["weeks"]}, data / "weeks.json")
    for week, body in payloads.items():
        _dump(body, data / "week" / f"{week}.json")
    for name in ["models.json", "experiment.json", "monitoring.json"]:
        _dump(_read(bundle, name), data / name)
    shards = account_shards(bundle, weeks)
    for i, shard in enumerate(shards):
        _dump(shard, data / "accounts" / f"{i}.json")
    _dump(
        {
            "shards": len(shards),
            "weeks": weeks,
            "accounts_scored": [payloads[w]["summary"]["accounts_scored"] for w in weeks],
            "accounts": sum(len(s["accounts"]) for s in shards),
            "repo": REPO_URL,
        },
        data / "meta.json",
    )

    for name in ["app.css", "charts.js", "app.js"]:
        shutil.copy2(STATIC / name, out / name)
    for sub in ["img", "fonts"]:  # photos and fonts; app.css refers to them next to itself
        if (STATIC / sub).is_dir():
            shutil.copytree(STATIC / sub, out / sub)
    shutil.copy2(SHIM, out / "static-api.js")
    landing = ["weeks.json", f"week/{meta['latest']}.json", "meta.json"]
    (out / "index.html").write_text(page_html(landing, len(shards)), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")  # serve files as-is, no Jekyll pass

    files = [f for f in out.rglob("*") if f.is_file()]
    return {
        "out": str(out),
        "weeks": len(weeks),
        "accounts": sum(len(s["accounts"]) for s in shards),
        "files": len(files),
        "bytes": sum(f.stat().st_size for f in files),
    }
