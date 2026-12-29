from __future__ import annotations

import time

from .config import Settings
from .graph import build_graph, extractive_answer, format_result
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

    def ask_stream(self, question: str, topic: str | None = None):
        """Like `ask`, but first yields the sources with quoted sentences (`pending=True`) while the LLM is still writing."""
        t = time.perf_counter()
        previewed, state = False, {}
        inputs = {"question": question, "topic": topic if topic in self.topics else None}
        for state in self.graph.stream(inputs, stream_mode="values"):
            enough = state.get("docs") and state.get("top_score", float("-inf")) >= self.settings.min_rerank_score
            if self.llm is not None and enough and not previewed and "answer" not in state:
                previewed = True
                quoted = {**state, "answer": extractive_answer(state["question"], state["docs"]), "mode": "extractive"}
                yield {**format_result(quoted), "pending": True, "latency_ms": round((time.perf_counter() - t) * 1000)}
        yield {**format_result(state), "pending": False, "latency_ms": round((time.perf_counter() - t) * 1000)}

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
