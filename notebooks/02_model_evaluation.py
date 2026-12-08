# %% [markdown]
# # 02 · Does the model give the retention team a better list than the usage rule?
#
# The team can make **100 calls a week**. So the question is not "what is the AUC?" but
# "how many of the 100 accounts we call would actually have churned?" (precision@100), and
# "what share of all churners can we reach?" (recall@100).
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
# ## Headline: test weeks, averaged per Monday

# %%
pd.DataFrame(ev["headline"]).round(3)

# %% [markdown]
# ## Is the difference real? Paired weekly comparison against the rule
# Each test Monday gives one paired observation (same accounts, two lists). The CI comes from
# resampling weeks.

# %%
pd.DataFrame(ev["paired_vs_rule"]).round(2)

# %%
display(Image(str(p.figures / "weekly_precision_at_100.png")))
display(Image(str(p.figures / "cumulative_gains.png")))

# %% [markdown]
# ## Tuning log
# Hyperparameters were chosen on the validation Mondays only, by mean weekly precision@100.

# %%
pd.DataFrame(comp["xgboost"]["tuning_log"]).sort_values("val_precision_at_k", ascending=False).head(8)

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
