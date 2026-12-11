/* Static stand-in for the dashboard's API, used only on the hosted demo (GitHub Pages).
 *
 * The dashboard (app.js) is unchanged: it still calls fetch("/api/..."). Loaded before it, this
 * script answers those calls from the JSON files `churnlab build-site` writes under data/, with
 * the same response shapes, status codes and error messages as the FastAPI routes
 * (src/churnlab/api/app.py and ui.py). Any other URL goes to the real fetch.
 */
(function () {
  "use strict";
  const realFetch = window.fetch.bind(window);
  // shard count written into the page by the build, so an account's shard and meta.json download together
  const SHARDS = Number((document.currentScript && document.currentScript.dataset.shards) || 0);
  const DATA = new URL("data/", document.baseURI).href;
  const files = new Map();
  // the landing view's files, written into the page by the build: answered without a download
  try {
    const boot = document.getElementById("site-data");
    if (boot) for (const [name, body] of Object.entries(JSON.parse(boot.textContent))) files.set(name, Promise.resolve(body));
  } catch (e) { /* fall back to downloading them */ }

  function load(name) {
    if (!files.has(name)) {
      const p = realFetch(DATA + name).then((r) => (r.ok ? r.json() : null));
      p.catch(() => files.delete(name));  // a failed download is retried on the next request
      files.set(name, p);
    }
    return files.get(name);
  }
  const reply = (body, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  const notFound = (detail) => reply({ detail }, 404);
  // a file every page needs: if it can't be read, say so (the dashboard shows a 5xx as an error page)
  async function need(name) {
    const body = await load(name);
    return body ? reply(body) : reply({ detail: `data/${name} is missing from this site` }, 503);
  }
  const invalid = (loc, msg, input) => reply({ detail: [{ type: "value_error", loc, msg, input }] }, 422);
  const notAnInt = (loc, input) => reply({ detail: [{ type: "int_parsing", loc,
    msg: "Input should be a valid integer, unable to parse string as an integer", input }] }, 422);

  // the API's parse_week: exactly YYYY-MM-DD and a real calendar date
  function isWeek(s) {
    if (!/^[0-9]{4}-[0-9]{2}-[0-9]{2}$/.test(s)) return false;
    const [y, m, d] = s.split("-").map(Number);
    const t = new Date(Date.UTC(y, m - 1, d));
    return y >= 1 && t.getUTCFullYear() === y && t.getUTCMonth() === m - 1 && t.getUTCDate() === d;
  }
  const badWeek = (loc, w) => invalid(loc, `invalid week '${w}': expected a date as YYYY-MM-DD`, w);

  async function account(id) {
    const shardOf = (n) => `accounts/${Number(BigInt(id) % BigInt(n))}.json`;
    const early = SHARDS ? load(shardOf(SHARDS)) : null;  // starts before meta.json arrives
    const meta = await load("meta.json");
    if (!meta) throw new Error("data/meta.json is missing from this site");
    const shard = await (SHARDS === meta.shards ? early : load(shardOf(meta.shards)));
    const a = shard && shard.accounts[String(BigInt(id))];
    if (!a) return null;
    const f = Object.fromEntries(shard.fields.map((name, i) => [name, i]));
    const rows = a.rows.map((r) => ({
      week: meta.weeks[r[f.week]],
      churn_probability: r[f.churn_probability],
      in_dunning: r[f.in_dunning] === 1,
      login_days_30: r[f.login_days_30],
      open_tickets: r[f.open_tickets],
      outcome: r[f.outcome],
      call_list_rank: r[f.call_list_rank],
      accounts_scored: meta.accounts_scored[r[f.week]],
    }));
    return { meta, a, rows };
  }
  const notInDemo = (id, meta) => notFound(
    `account ${id} is not in this hosted demo, which includes the ${meta.accounts.toLocaleString("en-US")} ` +
    "accounts that were on at least one weekly call list. The full API (run locally) covers every account.");

  // GET /api/accounts/{id}/history
  async function history(id) {
    const hit = await account(id);
    if (!hit) return notInDemo(id, await load("meta.json"));
    const { a, rows } = hit;
    load(`week/${a.last_week}.json`);  // the account page asks for this week's details next
    return reply({
      account_id: Number(id),
      profile: a.profile,
      first_week: a.first_week,
      last_week: a.last_week,
      churned: a.churned,
      churn_type: a.churned ? a.churn_type : null,
      experiment: a.experiment,
      history: rows.map((r) => ({
        week: r.week, churn_probability: r.churn_probability, in_dunning: r.in_dunning,
        login_days_30: r.login_days_30, open_tickets: r.open_tickets, outcome: r.outcome,
      })),
    });
  }

  // GET /accounts/{id}?week=   (reasons are exported for the weeks the account was on the call list)
  async function risk(id, week) {
    if (week) load(`week/${week}.json`);  // in parallel with the account's shard
    const hit = await account(id);
    if (!hit) return notInDemo(id, await load("meta.json"));
    // no ?week= means the latest scoring Monday overall, as in the API (not this account's last week)
    const wanted = week || hit.meta.weeks[hit.meta.weeks.length - 1];
    const row = hit.rows.find((r) => r.week === wanted);
    if (!row) return notFound("account not eligible that week (inactive or pending cancellation)");
    let reasons = "";
    const list = await load(`week/${row.week}.json`);
    const listed = list && list.accounts.find((x) => x.account_id === Number(id));
    if (listed) reasons = listed.reasons.join("; ");
    return reply({
      account_id: Number(id),
      scoring_date: row.week,
      churn_probability: Math.round(row.churn_probability * 1e4) / 1e4,
      in_dunning: row.in_dunning,
      call_list_rank: row.in_dunning ? null : row.call_list_rank,
      routed_to: row.in_dunning ? "billing (dunning workflow)" : "retention call list",
      eligible_accounts: row.accounts_scored,
      reasons,
    });
  }

  async function route(url) {
    const path = url.pathname;
    let m;
    if (path === "/api/weeks") return need("weeks.json");
    if ((m = path.match(/^\/api\/week\/([^/]*)$/))) {
      const w = decodeURIComponent(m[1]);
      if (!isWeek(w)) return badWeek(["path", "week"], w);
      const body = await load(`week/${w}.json`);
      return body ? reply(body) : notFound(`no snapshot for ${w}`);
    }
    if ((m = path.match(/^\/api\/accounts\/([^/]*)\/history$/))) {
      const id = decodeURIComponent(m[1]);
      return /^[0-9]+$/.test(id) ? history(id) : notAnInt(["path", "account_id"], id);
    }
    if ((m = path.match(/^\/accounts\/([^/]*)$/))) {
      const id = decodeURIComponent(m[1]);
      if (!/^[0-9]+$/.test(id)) return notAnInt(["path", "account_id"], id);
      const week = url.searchParams.get("week");
      if (week !== null && !isWeek(week)) return badWeek(["query", "week"], week);
      return risk(id, week);
    }
    for (const name of ["models", "experiment", "monitoring"]) {
      if (path === `/api/${name}`) return need(`${name}.json`);
    }
    return null;
  }

  window.fetch = function (input, init) {
    const raw = typeof input === "string" ? input : input && input.url;
    // only the dashboard's own absolute API paths ("/api/...", "/accounts/..."); everything else passes
    if (typeof raw === "string" && /^\/(api|accounts)\//.test(raw)) {
      return route(new URL(raw, "http://static.local")).then((res) => res || realFetch(input, init));
    }
    return realFetch(input, init);
  };
})();
