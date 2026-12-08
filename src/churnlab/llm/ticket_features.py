"""NLP features from support-ticket text, and an ablation: do they improve the weekly list?

* Ticket subject+body -> embeddings -> k-means "topics" (fitted on tickets created in the
  training period only).
* Per (account, Monday): tickets per topic in the last 30 days and the maximum similarity of any
  recent ticket to a set of churn-intent phrases ("evaluating other tools", ...). Only tickets
  created BEFORE the scoring date are used, exactly like the SQL features.
* Ablation: XGBoost with vs without the text features, same params, same test weeks.
"""

from __future__ import annotations

import json

import duckdb
import pandas as pd
from sklearn.cluster import KMeans

from churnlab.config import Config
from churnlab.llm.provider import get_embedder

INTENT_PROTOTYPES = [
    "we are evaluating other tools and may switch",
    "thinking about cancelling our subscription",
    "this product is not the right fit for our team anymore",
    "our team has stopped using the product",
]
N_TOPICS = 8


def ticket_embeddings(cfg: Config, tickets: pd.DataFrame, fit_before: pd.Timestamp):
    texts = (tickets["subject"] + ". " + tickets["body"]).tolist()
    emb = get_embedder(cfg)
    fit_mask = tickets["created_at"] < fit_before
    emb.fit([t for t, m in zip(texts, fit_mask, strict=True) if m] + INTENT_PROTOTYPES)
    Z = emb.embed(texts)
    P = emb.embed(INTENT_PROTOTYPES)
    km = KMeans(N_TOPICS, n_init=10, random_state=0).fit(Z[fit_mask.to_numpy()])
    out = tickets[["ticket_id", "account_id", "created_at", "category"]].copy()
    out["topic"] = km.predict(Z)
    out["intent_sim"] = (Z @ P.T).max(axis=1)
    # Name topics by their dominant category + top terms for the report
    names = {}
    for k in range(N_TOPICS):
        sub = tickets.loc[out["topic"] == k]
        top_cat = sub["category"].mode().iat[0] if len(sub) else "?"
        names[k] = f"topic_{k}_{top_cat}"
    return out, names, emb.name


def text_features(snap_keys: pd.DataFrame, tk: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("p", snap_keys[["scoring_date", "account_id"]])
    con.register("tk", tk)
    topic_cols = ", ".join(
        f"COUNT(tk.ticket_id) FILTER (WHERE tk.topic = {k} AND tk.created_at >= p.scoring_date - INTERVAL 30 DAY) AS txt_topic_{k}_30d"
        for k in range(N_TOPICS)
    )
    q = f"""
        SELECT p.scoring_date, p.account_id, {topic_cols},
               COALESCE(MAX(tk.intent_sim) FILTER (WHERE tk.created_at >= p.scoring_date - INTERVAL 30 DAY), 0)
                   AS txt_max_intent_sim_30d
        FROM p LEFT JOIN tk ON tk.account_id = p.account_id AND tk.created_at < p.scoring_date
        GROUP BY p.scoring_date, p.account_id
    """
    return con.execute(q).df()


def run_ticket_text_ablation(cfg: Config) -> dict:
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from xgboost import XGBClassifier

    from churnlab.evaluation.metrics import summarize, weekly_metrics
    from churnlab.models.features import CATEGORICAL, FEATURES, NUMERIC
    from churnlab.models.train import split_blocks
    from churnlab.pipeline import Paths

    p, k = Paths(cfg), cfg.capacity
    snap = pd.read_parquet(p.snapshots)
    tickets = pd.read_parquet(p.raw / "tickets.parquet")
    blocks = split_blocks(snap)
    trainval = pd.concat([blocks["train"], blocks["val"]], ignore_index=True)
    test = blocks["test"]
    # fit text models on tickets created before the validation period ends (no test-period text)
    tk, names, emb_name = ticket_embeddings(cfg, tickets, pd.Timestamp(cfg.calendar.val_end))
    tf_all = text_features(pd.concat([trainval, test])[["scoring_date", "account_id"]], tk)
    tf_all["scoring_date"] = pd.to_datetime(tf_all["scoring_date"])
    text_cols = [c for c in tf_all.columns if c.startswith("txt_")]
    trainval = trainval.merge(tf_all, on=["scoring_date", "account_id"], how="left")
    test = test.merge(tf_all, on=["scoring_date", "account_id"], how="left")

    comp = json.load(open(p.models / "model_comparison.json", encoding="utf-8"))
    params = comp["xgboost"]["params"]
    rows = []
    for label, extra in [
        ("structured features only", []),
        ("structured + ticket-text features", text_cols),
    ]:
        prep = ColumnTransformer(
            [
                ("num", "passthrough", NUMERIC + extra),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ]
        )
        pipe = Pipeline(
            [
                ("prep", prep),
                ("clf", XGBClassifier(tree_method="hist", n_jobs=-1, random_state=42, **params)),
            ]
        )
        pipe.fit(trainval[FEATURES + extra], trainval["churn_30d"])
        t = test[["scoring_date", "account_id", "churn_30d"]].copy()
        t["score"] = pipe.predict_proba(test[FEATURES + extra])[:, 1]
        s = summarize(weekly_metrics(t, "score", k))
        rows.append(
            {
                "feature_set": label,
                "precision_at_k": s["precision_at_k"],
                "hits_at_k": s["hits_at_k"],
                "pr_auc": s["pr_auc"],
            }
        )
    res = {"embedder": emb_name, "topics": names, "ablation": rows}
    out = p.metrics / "ticket_text_ablation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=2, default=str)
    print(pd.DataFrame(rows).to_string(index=False))
    return res
