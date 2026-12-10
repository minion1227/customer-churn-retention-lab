# %% [markdown]
# # 03 · Does reaching out prevent enough cancellations to justify the cost?
#
# > **LABELED SIMULATION.** No real customers were contacted. Outcomes are simulated with a known
# > true effect to show how the experiment would be sized, analysed and decided. A simulation cannot
# > show that outreach works for real customers.
#
# Steps: (1) decide the smallest worthwhile effect from the economics, (2) size the test,
# (3) assign accounts (sticky, capacity-exact), (4) analyse by assigned group, (5) translate into
# cost per cancellation prevented and a decision.

# %%
import os

os.chdir("..") if os.path.basename(os.getcwd()) == "notebooks" else None
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from churnlab.config import load_config
from churnlab.experiment import analysis as A
from churnlab.experiment.design import break_even_reduction, design_table, mde_over_time, n_per_arm
from churnlab.pipeline import Paths

cfg = load_config()
p = Paths(cfg)
ex = cfg["experiment"]
import json

design = json.load(open(p.metrics / "experiment_summary.json"))["design"]
p0 = design["baseline_churn"]  # estimated from the last closed weeks before launch (top-200 pool)

# %% [markdown]
# ## 1. What effect is worth detecting?
# Outreach pays for itself when (reduction in churn per assigned account) x (value of a saved account) >
# (cost per assigned account). The $15 is one outreach attempt, spent whether or not the account answers,
# so it is charged to every treated account, matching the intent-to-treat effect.

# %%
be = break_even_reduction(ex["cost_per_contact"], ex["value_per_save"])
print(f"cost per assigned account ${ex['cost_per_contact']:.0f}, value per save ${ex['value_per_save']:.0f}")
print(f"break-even reduction = {100 * be:.1f} pp  ->  minimum worthwhile effect chosen: {100 * ex['mde_pp']:.0f} pp")

# %% [markdown]
# ## 2. How many accounts, and how long?

# %%
n1, n2 = n_per_arm(p0, ex["mde_pp"], ex["alpha"], ex["power"])
print(f"{100*p0:.1f}% -> {100*(p0-ex['mde_pp']):.1f}%, alpha 0.05, power 80%: {n1:,} per arm = {n1 / ex['treat_per_week']:.1f} weeks at 100 contacts/week")
design_table(p0, ex["treat_per_week"])

# %%
m = mde_over_time(p0, ex["treat_per_week"])
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(m["weeks"], m["mde_pp"], marker="o")
ax.axhline(100 * ex["mde_pp"], color="#C44E52", ls="--", label="target MDE (3 pp)")
ax.axhline(100 * be, color="#999", ls=":", label="break-even (2.5 pp)")
ax.set_xlabel("weeks of enrollment (100 treated / week)")
ax.set_ylabel("smallest detectable reduction (pp)")
ax.legend()
plt.show()

# %% [markdown]
# ## 3. Assignment
# Each Monday: top-200 never-assigned accounts by risk -> rank by salted hash -> 100 treatment / 100 control.
# Stored once; returning accounts keep their arm.

# %%
assign = pd.read_parquet(p.artifacts / "experiment" / "assignments.parquet")
print(assign.groupby("arm").size())
print("accounts assigned more than once:", assign["account_id"].duplicated().sum())
assign.groupby("assigned_week")["risk_score"].mean().plot(figsize=(7, 3), title="Mean risk of the newly assigned pool by week")
plt.show()

# %% [markdown]
# Mean risk of newly assigned accounts drifts down over time: the highest-risk accounts are used up
# early, and later cohorts are drawn from lower-risk accounts. The baseline churn in the pool is therefore
# an empirical question, which is why the analysis uses the observed control rate, not the planning value.

# %% [markdown]
# ## 4. Analysis by assigned group (intent-to-treat)

# %%
df = pd.read_csv(p.reports / "experiment" / "experiment_outcomes.csv", parse_dates=["assigned_week"])
# Treated counts are fixed by design each week (min(100, ceil(cohort / 2))), so instead of a pooled
# 50:50 sample-ratio test, reconcile expected vs observed counts week by week.
recon = A.assignment_reconciliation(df, assign, ex["treat_per_week"])
print({k: v for k, v in recon.items() if k != "weekly"})
perm = A.within_week_permutation(df, n_perm=1000)
print("ITT randomization p (arms shuffled within weeks):", round(perm["itt_randomization_p"], 4))
display(perm["balance"].round(3))
itt = A.itt_effect(df)
adj = A.regression_adjusted(df)
pd.DataFrame([{"estimator": "ITT (Newcombe)", **{k: itt[k] for k in ("reduction", "ci_low", "ci_high", "p_value")}},
              {"estimator": "ITT adjusted (Lin, HC2)", **{k: adj[k] for k in ("reduction", "ci_low", "ci_high", "p_value")}}]).round(4)

# %% [markdown]
# ## 5. Economics and decision

# %%
from IPython.display import Image, display

econ = A.economics(itt, ex["cost_per_contact"], ex["value_per_save"])
dec = A.decide(econ)
print(f"saves per 100 contacts:          {econ['saves_per_100_contacts']:.1f}")
print(f"cost per cancellation prevented: ${econ['cost_per_save']:.0f}  (95% CI ${econ['cost_per_save_ci'][0]:.0f} to {econ['cost_per_save_ci'][1]:.0f})")
print(f"net value per assigned account:  ${econ['net_value_per_contact']:.2f}  (95% CI ${econ['net_value_ci'][0]:.2f} to ${econ['net_value_ci'][1]:.2f})")
print(f"P(reduction > break-even):       {A.bayes_prob_exceeds(itt, be):.3f}")
print("\nDECISION:", dec["verdict"])

# %%
display(Image(str(p.figures / "experiment_effect.png")))
display(Image(str(p.figures / "experiment_peeking.png")))

# %% [markdown]
# ## 6. Was this trial able to say SCALE at all?
# The sample size above gives 80% power against **zero**. The decision rule needs the lower bound above
# the **2.5 pp break-even**. Simulate how often the rule says scale / iterate / stop at the achieved sample
# size, across true effects.

# %%
summ = json.load(open(p.metrics / "experiment_summary.json"))
display(pd.DataFrame(summ["decision_power"]).round(3))
display(Image(str(p.figures / "experiment_decision_power.png")))

# %% [markdown]
# ## Heterogeneity (exploratory)

# %%
df["risk_tier"] = pd.qcut(df["risk_score"], 3, labels=["lower", "middle", "highest"])
A.heterogeneity(df, "risk_tier").round(4)

# %% [markdown]
# The full report, including the Monte Carlo check of bias / RMSE / coverage and the peeking simulation, is
# `reports/experiment_report.md`. The same estimates are reproduced in R by `R/experiment_crosscheck.R`.

# %%
_ = joblib  # (kept for readers who want to load the production model here)
