# %% [markdown]
# # 01 · Data and weekly snapshots
#
# **Question this notebook answers:** what does one scoring row look like, and how do we know it only
# uses information available on the Monday it was scored?
#
# > All data here is **synthetic** (`src/churnlab/data/synthetic.py`): a fictional B2B subscription-software
# > company. It is built to behave like real subscription data (seasonality, price changes, failed payments,
# > champion turnover), but the numbers say nothing about any real company.

# %%
import os

os.chdir("..") if os.path.basename(os.getcwd()) == "notebooks" else None

import duckdb
import matplotlib.pyplot as plt
import pandas as pd

from churnlab.config import load_config
from churnlab.pipeline import Paths, stage_snapshot_summary

cfg = load_config()
p = Paths(cfg)
cal = cfg.calendar
print("train:", cal.first_monday, "->", cal.train_end)
print("val:  ", cal.val_start, "->", cal.val_end)
print("test: ", cal.test_start, "->", cal.test_end)
print("experiment enrollment:", cal.exp_start, "->", cal.exp_end)

# %% [markdown]
# ## The warehouse tables

# %%
con = duckdb.connect()
for t in ["accounts", "plan_history", "subscriptions", "billing_periods", "payments", "activity_daily", "tickets"]:
    con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{(p.raw / f'{t}.parquet').as_posix()}')")
con.execute("""
    SELECT 'accounts' AS t, COUNT(*) AS n FROM accounts UNION ALL
    SELECT 'activity_daily', COUNT(*) FROM activity_daily UNION ALL
    SELECT 'tickets', COUNT(*) FROM tickets UNION ALL
    SELECT 'payments', COUNT(*) FROM payments UNION ALL
    SELECT 'churned accounts', COUNT(*) FROM subscriptions WHERE end_date IS NOT NULL
""").df()

# %% [markdown]
# ## One account's story
# A churned account: its usage, tickets and payments, and the date its paid subscription ended.

# %%
acct = con.execute("""
    SELECT s.account_id FROM subscriptions s
    WHERE s.churn_type = 'voluntary' AND s.end_date > DATE '2024-03-01'
      AND (SELECT COUNT(*) FROM tickets t WHERE t.account_id = s.account_id) >= 2
    ORDER BY s.account_id LIMIT 1
""").fetchone()[0]
act = con.execute(f"SELECT activity_date, usage_minutes FROM activity_daily WHERE account_id = {acct}").df()
sub = con.execute(f"SELECT * FROM subscriptions WHERE account_id = {acct}").df()
tk = con.execute(f"SELECT created_at, category, subject FROM tickets WHERE account_id = {acct}").df()
end = sub["end_date"].iloc[0]
w = act[(act["activity_date"] > end - pd.Timedelta(days=180))]
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.bar(w["activity_date"], w["usage_minutes"], width=1, color="#4C72B0")
ax.axvline(end, color="#C44E52", label="paid subscription ends (churn date)")
if pd.notna(sub["cancel_requested_at"].iloc[0]):
    ax.axvline(sub["cancel_requested_at"].iloc[0], color="#DD8452", ls="--", label="cancel requested")
for d in tk["created_at"]:
    if d > end - pd.Timedelta(days=180):
        ax.axvline(d, color="#999", ls=":", lw=1)
ax.set_title(f"Account {acct}: daily usage minutes (dotted = support tickets)")
ax.legend()
plt.show()
tk.tail(5)

# %% [markdown]
# ## From events to weekly snapshots
# `sql/01..04_*.sql` build one row per (account, Monday). Every feature filter is `event_time < scoring_date`;
# the plan and the paid-through date are joined with DuckDB `ASOF` joins; a ticket is *open at t* if it was
# created before t and not resolved before t. The label table (`03_labels.sql`) is separate and is never
# read by the feature SQL.

# %%
print(open("sql/04_features.sql", encoding="utf-8").read()[:1800])

# %%
snap = pd.read_parquet(p.snapshots)
stage_snapshot_summary(cfg)

# %% [markdown]
# Weekly churn rate across the whole timeline. Note the spike after the Basic-plan price increase
# (2024-07-01) and the seasonal pattern; the gap weeks between blocks exist so that no label window
# is still open when the next block is scored.

# %%
wk = snap[snap["label_complete"]].groupby(["scoring_date", "block"], dropna=False)["churn_30d"].mean().reset_index()
fig, ax = plt.subplots(figsize=(10, 3.5))
for b, g in wk.groupby(wk["block"].fillna("gap")):
    ax.plot(g["scoring_date"], 100 * g["churn_30d"], ".", label=b)
ax.axvline(pd.Timestamp(cfg["synthetic"]["price_increase_date"]), color="#999", ls="--")
ax.set_ylabel("30-day churn rate (%)")
ax.legend()
plt.show()

# %% [markdown]
# ## Data contracts
# `churnlab.data.validation` (pandera) enforces: Mondays only, one row per account per Monday,
# 7-day counts <= 30-day counts, no negative counts, binary labels.

# %%
from churnlab.data.validation import validate_snapshots

_ = validate_snapshots(snap.sample(50_000, random_state=0))
print("snapshot contract: OK")
