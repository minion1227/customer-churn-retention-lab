"""LLM and embedding providers behind one interface.

* OpenAI (via LangChain) when OPENAI_API_KEY is set and llm.provider is `auto` or `openai`.
* Offline fallback otherwise: TF-IDF + truncated SVD (latent semantic analysis) embeddings and
  a deterministic template "LLM". This keeps CI, tests and the default `make all` free, private
  and reproducible; the evaluation code is identical for both providers.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass

import numpy as np

from churnlab.config import Config


def use_openai(cfg: Config) -> bool:
    mode = cfg["llm"].get("provider", "auto")
    return mode == "openai" or (mode == "auto" and bool(os.environ.get("OPENAI_API_KEY")))


# ----------------------------------------------------------------------------- embeddings
class LSAEmbedder:
    """Offline embeddings: TF-IDF (word 1-2 grams) -> 128-d truncated SVD -> L2-normalized."""

    name = "tfidf-lsa-128"

    def __init__(self, dim: int = 128, seed: int = 0):
        self.dim, self.seed = dim, seed
        self._fitted = False

    def fit(self, texts: list[str]) -> LSAEmbedder:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english"
        )
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(
            n_components=min(self.dim, X.shape[1] - 1), random_state=self.seed
        ).fit(X)
        self._fitted = True
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit the LSA embedder on a corpus first")
        Z = self.svd.transform(self.vec.transform(texts))
        return Z / np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9, None)


class OpenAIEmbedder:
    def __init__(self, model: str):
        from langchain_openai import OpenAIEmbeddings

        self.name = model
        self.client = OpenAIEmbeddings(model=model)

    def fit(self, texts: list[str]) -> OpenAIEmbedder:  # nothing to fit
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        Z = np.array(self.client.embed_documents(texts))
        return Z / np.clip(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9, None)


def get_embedder(cfg: Config):
    if use_openai(cfg):
        return OpenAIEmbedder(
            os.environ.get("OPENAI_EMBEDDING_MODEL", cfg["llm"]["embedding_model"])
        )
    return LSAEmbedder()


# ----------------------------------------------------------------------------- chat
@dataclass
class ChatResult:
    text: str
    latency_s: float
    model: str


class OfflineChat:
    """Deterministic stand-in for an LLM: fills a fixed template from the facts in the prompt.
    Used when no API key is configured, so the pipeline and its evaluation still run."""

    name = "offline-template"

    def invoke(self, system: str, user: str) -> ChatResult:
        t0 = time.time()
        if "FACTS" in user:
            facts = dict(re.findall(r"^- (\w[\w ]*): (.*)$", user, flags=re.M))
            reasons = facts.get("model reasons", "").split("; ")
            brief = [
                "**Why this account is on the list**",
                *[f"- {r}" for r in reasons if r][:3],
                "**Talking points**",
                f"- Account on the {facts.get('plan', '?')} plan, {facts.get('tenure days', '?')} days of tenure.",
                f"- Login days in the last 30 days: {facts.get('login days last 30', '?')}.",
                "**Suggested opener**",
                "- Offer a 20-minute session to help the team get value from the features they use least.",
            ]
            text = "\n".join(brief)
        else:
            ctx = re.findall(r"\[source: ([^\]]+)\]\n(.*?)(?=\n\[source:|\Z)", user, flags=re.S)
            first = (
                ctx[0][1].strip().split("\n") if ctx else ["No relevant playbook section found."]
            )
            text = " ".join(line.strip("-# ") for line in first[:4] if line.strip())
        return ChatResult(text, time.time() - t0, self.name)


class OpenAIChat:
    def __init__(self, model: str, temperature: float = 0.2):
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_openai import ChatOpenAI

        self.name = model
        prompt = ChatPromptTemplate.from_messages([("system", "{system}"), ("human", "{user}")])
        self.chain = prompt | ChatOpenAI(model=model, temperature=temperature) | StrOutputParser()

    def invoke(self, system: str, user: str) -> ChatResult:
        t0 = time.time()
        text = self.chain.invoke({"system": system, "user": user})
        return ChatResult(text, time.time() - t0, self.name)


def get_chat(cfg: Config):
    if use_openai(cfg):
        return OpenAIChat(os.environ.get("OPENAI_CHAT_MODEL", cfg["llm"]["chat_model"]))
    return OfflineChat()
