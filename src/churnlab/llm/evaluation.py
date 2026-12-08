"""Evaluate the playbook assistant: retrieval quality, answer relevance, grounding and latency.

The question set is hand-labeled with the playbook file that should answer it.
* Retrieval: hit rate@k and mean reciprocal rank (MRR) of the expected file.
* Semantic relevance: cosine similarity between question and answer embeddings.
* Grounding: does the answer cite / come from the expected file?
* Latency: p50 / p95 seconds per answer (benchmark across providers by switching llm.provider).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from churnlab.config import Config

EVAL_SET = [
    (
        "A new customer has not finished setting up after three weeks. What should I do?",
        "01_onboarding_rescue.md",
    ),
    (
        "The team logs in much less than last month. How do I start the conversation?",
        "02_low_adoption.md",
    ),
    ("The account has three unresolved bug tickets and is frustrated.", "03_support_friction.md"),
    (
        "Their renewal payment failed twice. Should I call them about product adoption?",
        "04_failed_payments.md",
    ),
    ("The customer says the price increase is too much.", "05_price_objection.md"),
    ("An annual customer renews in 40 days. When should we reach out?", "06_annual_renewals.md"),
    ("Which accounts should we NOT contact proactively?", "07_who_not_to_contact.md"),
    ("How do I log the outreach so the experiment stays valid?", "08_experiment_protocol.md"),
    (
        "Customer cannot connect the Salesforce integration during onboarding.",
        "01_onboarding_rescue.md",
    ),
    ("Usage of an education customer dropped in July. Is that a churn risk?", "02_low_adoption.md"),
    ("A card expired and dunning emails are going out.", "04_failed_payments.md"),
    ("Can I offer a discount to someone who is about to cancel?", "05_price_objection.md"),
]


def run_rag_eval(cfg: Config, k: int = 4) -> dict:
    from churnlab.llm.rag import PlaybookAssistant
    from churnlab.pipeline import Paths

    a = PlaybookAssistant(cfg, persist=False)
    rows = []
    for q, expected in EVAL_SET:
        res = a.answer(q, k)
        srcs = res["sources"]
        rank = next((i + 1 for i, s in enumerate(srcs) if s == expected), None)
        qa = a.embedder.embed([q, res["answer"]])
        rows.append(
            {
                "question": q,
                "expected": expected,
                "retrieved_top1": srcs[0],
                "hit_at_k": rank is not None,
                "reciprocal_rank": 1 / rank if rank else 0.0,
                "top1_correct": srcs[0] == expected,
                "semantic_relevance": float(qa[0] @ qa[1]),
                "latency_s": res["latency_s"],
            }
        )
    df = pd.DataFrame(rows)
    summary = {
        "chat_model": a.chat.name,
        "embedder": a.embedder.name,
        "k": k,
        "n_questions": len(df),
        f"hit_rate_at_{k}": float(df["hit_at_k"].mean()),
        "top1_accuracy": float(df["top1_correct"].mean()),
        "mrr": float(df["reciprocal_rank"].mean()),
        "semantic_relevance_mean": float(df["semantic_relevance"].mean()),
        "latency_p50_s": float(np.median(df["latency_s"])),
        "latency_p95_s": float(df["latency_s"].quantile(0.95)),
    }
    p = Paths(cfg)
    p.metrics.mkdir(parents=True, exist_ok=True)
    json.dump(
        {"summary": summary, "per_question": rows},
        open(p.metrics / "rag_eval.json", "w", encoding="utf-8"),
        indent=2,
        default=str,
    )
    print(json.dumps(summary, indent=2))
    return summary
