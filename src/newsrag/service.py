from __future__ import annotations

import time

from .config import Settings
from .graph import build_graph, format_result
from .llm import get_llm
from .retrieval import Retriever


class Service:
    """Retriever + LLM + compiled graph behind one `ask` call."""

    def __init__(self, settings: Settings | None = None, retriever: Retriever | None = None, llm="auto"):
        self.settings = settings or Settings()
        self.retriever = retriever or Retriever(self.settings)
        self.llm = get_llm(self.settings) if llm == "auto" else llm
        self.graph = build_graph(self.retriever, self.llm, self.settings)
        self.topics = sorted({c["topic"] for c in self.retriever.chunks})

    def warmup(self) -> None:
        """Load the embedding and reranker models now, so the first visitor does not wait for them."""
        self.retriever.search("pemerintah", mode="hybrid_rerank", k=1)

    def ask(self, question: str, topic: str | None = None) -> dict:
        t = time.perf_counter()
        state = self.graph.invoke({"question": question, "topic": topic if topic in self.topics else None})
        out = format_result(state)
        out["latency_ms"] = round((time.perf_counter() - t) * 1000)
        return out

    def info(self) -> dict:
        return {
            "status": "ok",
            "chunks": len(self.retriever.chunks),
            "articles": len({c["article_id"] for c in self.retriever.chunks}),
            "llm": self.llm is not None,
            "mode": "generative" if self.llm is not None else "extractive",
            "embed_model": self.settings.embed_model,
            "topics": self.topics,
        }
