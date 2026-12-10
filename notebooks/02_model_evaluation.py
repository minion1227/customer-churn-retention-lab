# %% [markdown]
# # 02 · Does the model give the retention team a better list than the usage rule?
#
# The team can make **100 calls a week**. So the question is not "what is the AUC?" but
# "how many of the 100 call slots hold an account that would go on to churn *voluntarily*?", on the
# list the team would actually call: accounts whose renewal charge is failing go to billing first.
# These are churners on the list, not customers reached or saved; the experiment (notebook 03) asks
# whether calling them helps.
#
# > Synthetic data: the numbers demonstrate the method only.

# %%
import os

os.chdir("..") if os.path.basename(os.getcwd()) == "notebooks" else None
import json

import pandas as pd
from IPython.display import Image, Markdown, display

from churnlab.config import load_config
from churnlab.pipeline import Paths

cfg = load_config()
p = Paths(cfg)
comp = json.load(open(p.models / "model_comparison.json"))
ev = json.load(open(p.metrics / "evaluation_summary.json"))

# %% [markdown]
# ## What each date block is used for

# %%
pd.DataFrame(ev["date_roles"])

# %% [markdown]
# ## Headline: the callable list, every model under the same eligibility
# Future voluntary churners per 100 call slots. Selection uses the validation column only; test is the
# summer ranking backtest; forward is the 30 later experiment-period Mondays scored by the frozen models.

# %%
op = ev["operational"]
pd.DataFrame(op["table"]).round(2)

# %% [markdown]
# ## Is the difference real? Paired weekly comparison against the rule
# Each Monday gives one paired observation (same accounts, two lists). Adjacent Mondays share accounts
# and overlapping outcome windows, so besides the iid bootstrap over weeks the interval is recomputed with
# a circular block bootstrap over 2, 4 and 6 contiguous weeks; the block CI columns are the widest.

# %%
pd.DataFrame(op["paired_vs_rule"]).round(2)

# %% [markdown]
# ## For reference: the raw list (any churn, dunning accounts included)
# Most of the raw hits of the strongest models are failing renewal charges, which a call cannot fix.

# %%
display(op["raw_list_involuntary"])
pd.DataFrame(ev["headline"]).round(3)

# %%
display(Image(str(p.figures / "weekly_precision_at_100.png")))
display(Image(str(p.figures / "cumulative_gains.png")))

# %% [markdown]
# ## Tuning log
# Hyperparameters were chosen on the validation Mondays only, by mean weekly voluntary churners in the
# callable top 100 (raw precision is logged for comparison).

# %%
pd.DataFrame(comp["xgboost"]["tuning_log"]).sort_values("val_ops_hits_at_k", ascending=False).head(8)

# %% [markdown]
# ## Leakage check

# %%
display(pd.DataFrame(ev["point_in_time"]))
display(pd.DataFrame(ev["split_gaps"]))
display(Markdown("**What leakage would have looked like** (same model, three post-outcome columns added):"))
pd.DataFrame(ev["leaky_demo"]).round(3)

# %% [markdown]
# ## Who does the model miss?
# The full tables (tenure, plan, industry, behavioural clusters, false-positive and false-negative
# case files with SHAP reason codes) are in `reports/evaluation_report.md`.

# %%
from churnlab.evaluation import errors

scores = pd.read_parquet(p.models / "test_scores.parquet")
display(errors.miss_profile(scores, "score_xgboost", cfg.capacity))
display(errors.miss_profile(scores, "score_usage_drop_rule", cfg.capacity))
errors.segment_table(errors.add_tenure_bucket(scores), "score_xgboost", "tenure_bucket", cfg.capacity).round(3)

# %%
display(Image(str(p.figures / "shap_importance.png")))

# %% [markdown]
# ## This Monday's list (what the team actually receives)

# %%
lists = sorted((p.reports / "lists").glob("top*.csv"))
pd.read_csv(lists[-1]).head(10)
