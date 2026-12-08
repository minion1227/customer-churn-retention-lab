"""Who does the model miss? Segment performance, behavioural clusters, and FP/FN case files."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from churnlab.evaluation.metrics import top_k_mask

TENURE_BINS = [-1, 90, 365, 730, 100_000]
TENURE_LABELS = ["0-3 months", "3-12 months", "1-2 years", "2+ years"]
CLUSTER_FEATURES = [
    "login_days_30",
    "usage_change",
    "seat_utilization",
    "open_tickets",
    "tickets_90d",
    "payment_failures_90d",
    "tenure_days",
]


def flag_top_k(scores: pd.DataFrame, score_col: str, k: int) -> pd.Series:
    flags = pd.Series(False, index=scores.index)
    for _, g in scores.groupby("scoring_date"):
        flags.loc[g.index] = top_k_mask(g[score_col].to_numpy(), k)
    return flags


def segment_table(scores: pd.DataFrame, score_col: str, by: str, k: int) -> pd.DataFrame:
    """For each segment: share of all churners vs share of the top-k list, precision and recall
    within the segment. A segment with many churners but few list slots is being missed."""
    d = scores.copy()
    d["in_list"] = flag_top_k(d, score_col, k)
    tot_churn = d["churn_30d"].sum()
    tot_list = d["in_list"].sum()
    g = d.groupby(by, observed=True).agg(
        accounts=("churn_30d", "size"),
        churners=("churn_30d", "sum"),
        list_slots=("in_list", "sum"),
        hits=("churn_30d", lambda s: int((s & d.loc[s.index, "in_list"]).sum())),
    )
    g["churn_rate"] = g["churners"] / g["accounts"]
    g["share_of_churners"] = g["churners"] / tot_churn
    g["share_of_list"] = g["list_slots"] / tot_list
    g["precision_in_list"] = g["hits"] / g["list_slots"].replace(0, np.nan)
    g["recall"] = g["hits"] / g["churners"].replace(0, np.nan)
    return g.reset_index()


def add_tenure_bucket(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["tenure_bucket"] = pd.cut(out["tenure_days"], TENURE_BINS, labels=TENURE_LABELS)
    return out


def behavioural_clusters(
    train: pd.DataFrame, apply_to: pd.DataFrame, n_clusters: int = 5, seed: int = 42
) -> tuple[pd.Series, pd.DataFrame]:
    """K-means on standardized behaviour, fitted on training weeks only and applied to test weeks.
    Clusters are named by their most distinctive standardized feature."""
    scaler = StandardScaler().fit(train[CLUSTER_FEATURES])
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    sample = train.sample(min(len(train), 200_000), random_state=seed)
    km.fit(scaler.transform(sample[CLUSTER_FEATURES]))
    centers = pd.DataFrame(km.cluster_centers_, columns=CLUSTER_FEATURES)
    names = {}
    for i, row in centers.iterrows():
        f = row.abs().idxmax()
        names[i] = f"C{i}: {'high' if row[f] > 0 else 'low'} {f}"
    labels = km.predict(scaler.transform(apply_to[CLUSTER_FEATURES]))
    profile = centers.assign(name=[names[i] for i in range(n_clusters)])
    return pd.Series(
        [names[i] for i in labels], index=apply_to.index, name="behaviour_cluster"
    ), profile


def case_files(
    scores: pd.DataFrame, features: pd.DataFrame, score_col: str, k: int, n: int = 5, seed: int = 0
) -> dict[str, pd.DataFrame]:
    """False positives = highest-ranked non-churners on the list.
    False negatives = churners the list missed, preferring the ones ranked furthest down."""
    d = scores.copy()
    d["in_list"] = flag_top_k(d, score_col, k)
    d["rank"] = d.groupby("scoring_date")[score_col].rank(ascending=False, method="first")
    cols = ["scoring_date", "account_id", "rank", score_col, "churn_30d", "churn_type"]
    fp = d[d["in_list"] & (d["churn_30d"] == 0)].sort_values(score_col, ascending=False)
    fn = d[~d["in_list"] & (d["churn_30d"] == 1)]
    fn = fn.sample(min(len(fn), n * 20), random_state=seed).sort_values("rank", ascending=False)
    feat_cols = [
        "login_days_30",
        "usage_change",
        "tenure_days",
        "days_until_renewal",
        "open_tickets",
        "payment_failures_30d",
        "in_dunning",
        "plan",
        "billing_cycle",
        "industry",
    ]
    f = features.set_index(["scoring_date", "account_id"])[feat_cols]
    join = lambda x: x[cols].join(f, on=["scoring_date", "account_id"]).head(n)  # noqa: E731
    return {"false_positives": join(fp), "false_negatives": join(fn)}


def miss_profile(scores: pd.DataFrame, score_col: str, k: int) -> pd.DataFrame:
    """Break missed churners down by churn type (voluntary vs involuntary)."""
    d = scores.copy()
    d["in_list"] = flag_top_k(d, score_col, k)
    ch = d[d["churn_30d"] == 1]
    return (
        ch.groupby("churn_type")
        .agg(churners=("in_list", "size"), caught=("in_list", "sum"))
        .assign(recall=lambda t: t["caught"] / t["churners"])
        .reset_index()
    )
