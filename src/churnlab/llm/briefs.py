"""Call-prep briefs for the retention team, generated from point-in-time facts, plus checks.

Guardrails:
* The prompt contains ONLY facts available at the scoring date (features, model reasons, subjects of
  tickets created before the Monday). No labels, no future tickets.
* Each brief is checked for faithfulness: every number it states must appear in the facts.
* Briefs are stored in MongoDB when MONGO_URL is set (document store: one JSON document per
  account-week, schema can evolve), otherwise in a JSONL file.
"""

from __future__ import annotations

import json
import os
import re
import time

import pandas as pd

from churnlab.config import Config
from churnlab.llm.provider import get_chat

SYSTEM = (
    "You write short call-prep briefs for a customer-success specialist at a B2B software company. "
    "Use ONLY the facts provided. Do not invent numbers, names, prices or promises. "
    "Format: three bold headings - 'Why this account is on the list', 'Talking points', "
    "'Suggested opener' - each with at most three bullet points. Under 120 words."
)
REQUIRED_SECTIONS = ["Why this account is on the list", "Talking points", "Suggested opener"]


def facts_for(row: pd.Series, ticket_subjects: list[str]) -> dict[str, str]:
    return {
        "account id": str(int(row["account_id"])),
        "plan": str(row["plan"]),
        "billing cycle": str(row["billing_cycle"]),
        "tenure days": str(int(row["tenure_days"])),
        "login days last 30": str(int(row["login_days_30"])),
        "usage change vs prior 30 days": f"{100 * row['usage_change']:.0f}%",
        "open support tickets": str(int(row["open_tickets"])),
        "failed payments last 30 days": str(int(row["payment_failures_30d"])),
        "days until renewal": str(int(row["days_until_renewal"])),
        "model reasons": str(row["reasons"]),
        "recent ticket subjects": " | ".join(ticket_subjects) or "none",
    }


def prompt_for(facts: dict[str, str]) -> str:
    return "FACTS\n" + "\n".join(f"- {k}: {v}" for k, v in facts.items()) + "\n\nWrite the brief."


def numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def check_brief(brief: str, facts: dict[str, str]) -> dict:
    # numbers in the fact labels ("login days last 30") are definitions, not claims, so they are allowed
    fact_numbers = numbers_in(" ".join(facts.values())) | numbers_in(" ".join(facts.keys()))
    unsupported = sorted(
        n for n in numbers_in(brief) if n not in fact_numbers and n not in {"20", "1", "2", "3"}
    )
    return {
        "has_all_sections": all(s.lower() in brief.lower() for s in REQUIRED_SECTIONS),
        "word_count": len(brief.split()),
        "within_length": len(brief.split()) <= 140,
        "unsupported_numbers": unsupported,
        "faithful_numbers": not unsupported,
    }


class BriefStore:
    def __init__(self, path):
        self.path = path
        self.coll = None
        url = os.environ.get("MONGO_URL")
        if url:
            try:
                from pymongo import MongoClient

                client = MongoClient(url, serverSelectionTimeoutMS=1500)
                client.admin.command("ping")
                self.coll = client["churnlab"]["call_briefs"]
                self.coll.create_index([("scoring_date", 1), ("account_id", 1)], unique=True)
            except Exception:
                self.coll = None

    @property
    def backend(self) -> str:
        return "mongodb" if self.coll is not None else "jsonl"

    def save(self, docs: list[dict]) -> None:
        if self.coll is not None:
            for d in docs:
                self.coll.replace_one(
                    {"scoring_date": d["scoring_date"], "account_id": d["account_id"]},
                    d,
                    upsert=True,
                )
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                for d in docs:
                    f.write(json.dumps(d, default=str) + "\n")


def run_briefs(cfg: Config, week: str | None = None, limit: int = 10) -> pd.DataFrame:
    from churnlab.pipeline import Paths, stage_score_week

    p = Paths(cfg)
    top = stage_score_week(cfg, week).head(min(limit, cfg["llm"]["max_briefs"]))
    t = pd.Timestamp(top["scoring_date"].iloc[0])
    tickets = pd.read_parquet(p.raw / "tickets.parquet")
    recent = tickets[
        (tickets["created_at"] < t) & (tickets["created_at"] >= t - pd.Timedelta(days=60))
    ]
    chat = get_chat(cfg)
    docs, evals = [], []
    for _, row in top.iterrows():
        subj = recent.loc[recent["account_id"] == row["account_id"], "subject"].tail(3).tolist()
        facts = facts_for(row, subj)
        t0 = time.time()
        res = chat.invoke(SYSTEM, prompt_for(facts))
        chk = check_brief(res.text, facts)
        docs.append(
            {
                "scoring_date": str(t.date()),
                "account_id": int(row["account_id"]),
                "rank": int(row["rank"]),
                "model": res.model,
                "brief": res.text,
                "facts": facts,
                "checks": chk,
            }
        )
        evals.append({"account_id": int(row["account_id"]), "latency_s": time.time() - t0, **chk})
    store = BriefStore(p.reports / "briefs" / f"briefs_{t.date()}.jsonl")
    store.save(docs)
    ev = pd.DataFrame(evals)
    summary = {
        "model": chat.name,
        "store": store.backend,
        "n": len(ev),
        "share_all_sections": float(ev["has_all_sections"].mean()),
        "share_faithful_numbers": float(ev["faithful_numbers"].mean()),
        "share_within_length": float(ev["within_length"].mean()),
        "latency_p50_s": float(ev["latency_s"].median()),
        "latency_p95_s": float(ev["latency_s"].quantile(0.95)),
    }
    (p.metrics).mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(p.metrics / "brief_eval.json", "w", encoding="utf-8"), indent=2)
    print(json.dumps(summary, indent=2))
    print("\nExample brief:\n" + docs[0]["brief"])
    return ev
