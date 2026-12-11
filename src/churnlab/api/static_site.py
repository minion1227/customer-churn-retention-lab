"""Build the hosted demo: the real dashboard as a static site for GitHub Pages.

    churnlab build-site                       # demo/bundle/ + api/static/ -> _site/
    python -m http.server -d _site 8090       # preview it

The dashboard's HTML, CSS and JavaScript are used unchanged. One extra script, site/static-api.js,
runs first and answers the dashboard's data requests (`/api/*`, `/accounts/{id}`) from JSON files
written here, in the same shapes and with the same errors the FastAPI routes return.

GitHub Pages takes about a second to answer each request from some places, however small the file, so
the page is built to need only one: the stylesheet, the three scripts and the landing view's data
(the weeks index, the latest list, meta.json) are written into index.html itself. Only the fonts and
photos (requested as soon as the page's first bytes arrive) and other views' data are separate files.

Layout of _site/
  index.html                               the dashboard, with app.css, the shim, charts.js, app.js and
                                           the landing data inline
  fonts/, img/                             the three fonts and the photos
  data/weeks.json                          GET /api/weeks
  data/week/<YYYY-MM-DD>.json              GET /api/week/{week}
  data/models.json, experiment.json, monitoring.json
  data/meta.json                           shard count, week order, accounts scored per week
  data/accounts/<id % shards>.json         compact weekly rows for /api/accounts/{id}/history and
                                           /accounts/{id}?week=
"""

from __future__ import annotations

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


def _inline(text: str, tag: str) -> str:
    """Text to put between <tag> and </tag>: refuses anything that would end the element early."""
    low = text.lower()
    if f"</{tag}" in low or "<!--" in low:
        raise ValueError(f"cannot inline: the text contains </{tag} or <!--")
    return text.rstrip("\n")


def _json_for_html(obj) -> str:
    """JSON safe inside <script>: every '<' is escaped (as \u003c, which JSON reads back as '<')."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")


def page_html(data: dict[str, object] | None = None, shards: int | None = None) -> str:
    """The dashboard's index.html as one self-contained page for the static site.

    The stylesheet and scripts are written into the page, so the browser needs no second round trip
    before it can draw. `data`: {file under data/: its JSON} for the shim to answer from without a
    download (the landing view's files). `shards`: the account shard count, so the shim can fetch an
    account's shard without waiting for meta.json first."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    if html.count('href="/static/fonts/') != 3:
        raise ValueError("index.html changed: expected three font preloads under /static/fonts/")
    html = html.replace('href="/static/fonts/', 'href="fonts/')
    css = _inline((STATIC / "app.css").read_text(encoding="utf-8"), "style")
    shim_attrs = f' data-shards="{shards}"' if shards else ""
    boot = (
        f'<script type="application/json" id="site-data">{_json_for_html(data)}</script>\n  '
        if data
        else ""
    )
    scripts = [
        f"<script{shim_attrs}>\n{_inline(SHIM.read_text(encoding='utf-8'), 'script')}\n</script>",
        f"<script>\n{_inline((STATIC / 'charts.js').read_text(encoding='utf-8'), 'script')}\n</script>",
        f"<script>\n{_inline((STATIC / 'app.js').read_text(encoding='utf-8'), 'script')}\n</script>",
    ]
    swaps = [
        ('<link rel="stylesheet" href="/static/app.css">', f"<style>\n{css}\n</style>"),
        (
            '<script src="/static/charts.js"></script>\n  <script src="/static/app.js"></script>',
            boot + "\n  ".join(scripts),
        ),
        ('href="/docs"', f'href="{REPO_URL}"'),
        ('data-label="API reference"', 'data-label="Code and full API on GitHub"'),
        (
            '<span class="nav-text">API reference ↗</span>',
            '<span class="nav-text">Code &amp; full API on GitHub ↗</span>',
        ),
        (
            "Experiment outcomes are simulated.</span>",
            "Experiment outcomes are simulated. A read-only snapshot of the pipeline's output.</span>",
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

    for sub in ["img", "fonts"]:  # photos and fonts; app.css (inline in index.html) refers to them
        if (STATIC / sub).is_dir():
            shutil.copytree(STATIC / sub, out / sub)
    # the landing view's data goes into the page too; the files stay for any later request
    landing = ["weeks.json", f"week/{meta['latest']}.json", "meta.json"]
    inline = {name: json.loads((data / name).read_text(encoding="utf-8")) for name in landing}
    (out / "index.html").write_text(page_html(inline, len(shards)), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")  # serve files as-is, no Jekyll pass

    files = [f for f in out.rglob("*") if f.is_file()]
    return {
        "out": str(out),
        "weeks": len(weeks),
        "accounts": sum(len(s["accounts"]) for s in shards),
        "files": len(files),
        "bytes": sum(f.stat().st_size for f in files),
    }
