"""Retention-playbook assistant: retrieval-augmented answers over docs/playbook/*.md and a sample
of resolved support tickets, stored in a Chroma vector database.

    churnlab ask "How should I approach an account whose card keeps failing?"
"""

from __future__ import annotations

import contextlib
import re
from pathlib import Path

import pandas as pd

from churnlab.config import PROJECT_ROOT, Config
from churnlab.llm.provider import get_chat, get_embedder

PLAYBOOK_DIR = PROJECT_ROOT / "docs" / "playbook"
SYSTEM = (
    "You answer questions from customer-success specialists using ONLY the provided playbook excerpts. "
    "Cite the source file in brackets. If the excerpts do not cover the question, say so."
)


def chunk_markdown(path: Path) -> list[dict]:
    """Split a playbook file on level-2 headings; each section is one retrievable chunk."""
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"\n(?=## )", text)
    title = parts[0].splitlines()[0].lstrip("# ").strip()
    chunks = []
    for i, part in enumerate(parts[1:] if len(parts) > 1 else parts):
        heading = part.splitlines()[0].lstrip("# ").strip()
        chunks.append(
            {
                "id": f"{path.stem}#{i}",
                "source": path.name,
                "text": f"{title} - {heading}\n{part.strip()}",
            }
        )
    return chunks


class PlaybookAssistant:
    def __init__(self, cfg: Config, include_tickets: int = 300, persist: bool = True):
        self.cfg = cfg
        self.chat = get_chat(cfg)
        self.chunks = [c for f in sorted(PLAYBOOK_DIR.glob("*.md")) for c in chunk_markdown(f)]
        raw = cfg.path_of("raw_dir") / "tickets.parquet"
        if include_tickets and raw.exists():
            tk = pd.read_parquet(raw)
            tk = tk[tk["resolved_at"].notna()].sample(min(include_tickets, len(tk)), random_state=0)
            self.chunks += [
                {
                    "id": f"ticket#{r.ticket_id}",
                    "source": f"resolved ticket ({r.category})",
                    "text": f"{r.subject}. {r.body}",
                }
                for r in tk.itertuples()
            ]
        self.embedder = get_embedder(cfg).fit([c["text"] for c in self.chunks])
        self._build_index(persist)

    def _build_index(self, persist: bool) -> None:
        import chromadb

        path = self.cfg.path_of("artifacts_dir") / "chroma"
        client = (
            chromadb.PersistentClient(path=str(path)) if persist else chromadb.EphemeralClient()
        )
        name = f"playbook_{self.embedder.name}".replace(".", "_").replace("-", "_")[:60]
        with contextlib.suppress(Exception):
            client.delete_collection(name)
        self.collection = client.create_collection(name, metadata={"hnsw:space": "cosine"})
        emb = self.embedder.embed([c["text"] for c in self.chunks])
        self.collection.add(
            ids=[c["id"] for c in self.chunks],
            embeddings=emb.tolist(),
            documents=[c["text"] for c in self.chunks],
            metadatas=[{"source": c["source"]} for c in self.chunks],
        )

    def retrieve(self, question: str, k: int = 4) -> list[dict]:
        q = self.embedder.embed([question])[0].tolist()
        res = self.collection.query(query_embeddings=[q], n_results=k)
        return [
            {"id": i, "source": m["source"], "text": d, "distance": dist}
            for i, m, d, dist in zip(
                res["ids"][0],
                res["metadatas"][0],
                res["documents"][0],
                res["distances"][0],
                strict=True,
            )
        ]

    def answer(self, question: str, k: int = 4) -> dict:
        hits = self.retrieve(question, k)
        context = "\n".join(f"[source: {h['source']}]\n{h['text']}" for h in hits)
        res = self.chat.invoke(SYSTEM, f"QUESTION: {question}\n\nEXCERPTS:\n{context}")
        return {
            "answer": res.text,
            "sources": [h["source"] for h in hits],
            "ids": [h["id"] for h in hits],
            "latency_s": res.latency_s,
            "model": res.model,
        }
