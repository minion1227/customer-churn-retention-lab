"""Unit tests for the offline LLM path, brief guardrails, cache and playbook chunking."""

from __future__ import annotations

import numpy as np

from churnlab.api.cache import Cache
from churnlab.llm.briefs import check_brief, prompt_for
from churnlab.llm.provider import LSAEmbedder, OfflineChat
from churnlab.llm.rag import PLAYBOOK_DIR, chunk_markdown

FACTS = {
    "plan": "pro",
    "tenure days": "45",
    "login days last 30": "3",
    "model reasons": "few login days in the last 30 days; unresolved support tickets",
    "open support tickets": "2",
}


def test_offline_brief_is_faithful_and_complete():
    res = OfflineChat().invoke("system", prompt_for(FACTS))
    chk = check_brief(res.text, FACTS)
    assert chk["has_all_sections"], res.text
    assert chk["faithful_numbers"], chk


def test_faithfulness_check_flags_invented_numbers():
    chk = check_brief("**Why this account is on the list** churn risk 87% and 12 tickets", FACTS)
    assert not chk["faithful_numbers"]
    assert "87" in chk["unsupported_numbers"]


def test_lsa_embeddings_are_normalized_and_semantic():
    docs = [
        "card declined payment failed billing",
        "payment failed card expired billing retry",
        "cannot connect salesforce integration setup",
        "setup the slack integration onboarding",
    ] * 3
    e = LSAEmbedder(dim=3).fit(docs)
    z = e.embed(["billing payment failed", "integration setup"])
    assert np.allclose(np.linalg.norm(z, axis=1), 1)
    zb = e.embed([docs[0], docs[2]])
    assert z[0] @ zb[0] > z[0] @ zb[1]


def test_playbook_chunks_cover_every_file():
    files = sorted(PLAYBOOK_DIR.glob("0[1-8]_*.md"))
    assert len(files) == 8
    for f in files:
        assert chunk_markdown(f), f


def test_memory_cache_roundtrip():
    c = Cache(url=None)
    c.set("k", {"a": 1})
    assert c.get("k") == {"a": 1}
    assert c.backend == "memory"


def test_cache_survives_a_redis_outage():
    """Redis errors after startup fall back to the in-process cache instead of failing requests."""

    class DownRedis:
        def get(self, *args):
            raise ConnectionError("redis down")

        setex = ping = get

    c = Cache(url=None)
    c._redis, c._redis_error = DownRedis(), ConnectionError
    c.set("k", {"a": 1})
    assert c.get("k") == {"a": 1}
    assert c.status().startswith("redis unreachable")
