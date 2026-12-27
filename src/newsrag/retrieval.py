"""Hybrid retrieval: BM25 + dense vectors (Qdrant) fused with RRF, then an optional cross-encoder rerank."""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .config import Settings
from .corpus import Chunk, build_chunks, load_articles
from .text import tokenize

COLLECTION = "news_chunks"
RRF_K = 60


@dataclass
class Hit:
    chunk: dict
    score: float                      # score of the stage that produced the final order
    rerank_score: float | None = None
    ranks: dict = field(default_factory=dict)   # rank per stage, for debugging and the eval report


def build_index(settings: Settings, batch: int = 64, log=print) -> int:
    """Chunk the corpus, embed every chunk and store vectors in an embedded Qdrant collection."""
    from fastembed import TextEmbedding
    from qdrant_client import QdrantClient, models

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    chunks = build_chunks(load_articles(settings.articles_path))
    with open(settings.index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    log(f"{len(chunks)} chunks from the corpus")

    embedder = TextEmbedding(settings.embed_model)
    vectors = []
    for i, v in enumerate(embedder.embed([c.embed_text for c in chunks], batch_size=batch)):
        vectors.append(v)
        if (i + 1) % 500 == 0:
            log(f"  embedded {i + 1}/{len(chunks)}")
    dim = len(vectors[0])
    qdir = settings.index_dir / "qdrant"
    if qdir.exists():
        shutil.rmtree(qdir)  # start from an empty store so a rebuild can never mix old and new vectors
    client = QdrantClient(path=str(qdir))
    client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
    for s in range(0, len(chunks), 256):
        part = chunks[s : s + 256]
        client.upsert(
            COLLECTION,
            points=[models.PointStruct(id=s + j, vector=vectors[s + j].tolist(), payload=c.to_dict()) for j, c in enumerate(part)],
        )
    client.close()
    (settings.index_dir / "meta.json").write_text(json.dumps({"embed_model": settings.embed_model, "dim": dim, "chunks": len(chunks)}))
    log(f"indexed {len(chunks)} chunks, dim {dim}")
    return len(chunks)


class Retriever:
    def __init__(self, settings: Settings | None = None, embedder=None, reranker=None, chunks: list[dict] | None = None, qdrant=None):
        self.s = settings or Settings()
        self.chunks = chunks if chunks is not None else self._load_chunks()
        self.bm25 = BM25Okapi([tokenize(f'{c["title"]}. {c["text"]}') for c in self.chunks])
        self.topic_of = np.array([c["topic"] for c in self.chunks])
        self._embedder = embedder
        self._reranker = reranker
        self._qdrant = qdrant

    # ---- lazy heavy parts -------------------------------------------------
    def _load_chunks(self) -> list[dict]:
        with open(self.s.index_dir / "chunks.jsonl", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    @property
    def embedder(self):
        if self._embedder is None:
            from fastembed import TextEmbedding

            self._embedder = TextEmbedding(self.s.embed_model, enable_cpu_mem_arena=False)
        return self._embedder

    @property
    def qdrant(self):
        if self._qdrant is None:
            from qdrant_client import QdrantClient

            self._qdrant = QdrantClient(path=str(self.s.index_dir / "qdrant"))
        return self._qdrant

    @property
    def reranker(self):
        if self._reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._reranker = TextCrossEncoder(self.s.rerank_model, enable_cpu_mem_arena=False)  # ~270 MB less, same scores
        return self._reranker

    def close(self) -> None:
        """Release the models and the index lock."""
        if self._qdrant is not None:
            self._qdrant.close()
        self._embedder = self._reranker = self._qdrant = None

    # ---- single stages -----------------------------------------------------
    def bm25_search(self, query: str, k: int, topic: str | None = None) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        if topic:
            scores = np.where(self.topic_of == topic, scores, -1.0)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def dense_search(self, query: str, k: int, topic: str | None = None) -> list[tuple[int, float]]:
        from qdrant_client import models

        vec = next(iter(self.embedder.embed([query]))).tolist()
        flt = models.Filter(must=[models.FieldCondition(key="topic", match=models.MatchValue(value=topic))]) if topic else None
        res = self.qdrant.query_points(COLLECTION, query=vec, limit=k, query_filter=flt).points
        return [(int(p.id), float(p.score)) for p in res]

    @staticmethod
    def rrf(*rankings: list[tuple[int, float]], k: int = RRF_K) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, (idx, _) in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])

    def rerank(self, query: str, idxs: list[int]) -> list[tuple[int, float]]:
        docs = [f'{self.chunks[i]["title"]}. {self.chunks[i]["text"]}' for i in idxs]
        scores = list(self.reranker.rerank(query, docs))
        return sorted(zip(idxs, (float(s) for s in scores)), key=lambda x: -x[1])

    # ---- public ------------------------------------------------------------
    def search(self, query: str, mode: str = "hybrid_rerank", topic: str | None = None, k: int | None = None) -> list[Hit]:
        k = k or self.s.k_final
        n1 = self.s.k_first_stage
        if mode == "bm25":
            r = self.bm25_search(query, k, topic)
            return [Hit(self.chunks[i], sc, ranks={"bm25": n}) for n, (i, sc) in enumerate(r)]
        if mode == "dense":
            r = self.dense_search(query, k, topic)
            return [Hit(self.chunks[i], sc, ranks={"dense": n}) for n, (i, sc) in enumerate(r)]
        bm = self.bm25_search(query, n1, topic)
        de = self.dense_search(query, n1, topic)
        fused = self.rrf(bm, de)
        rb = {i: n for n, (i, _) in enumerate(bm)}
        rd = {i: n for n, (i, _) in enumerate(de)}
        if mode == "hybrid":
            return [Hit(self.chunks[i], sc, ranks={"bm25": rb.get(i), "dense": rd.get(i)}) for i, sc in fused[:k]]
        if mode == "hybrid_rerank":
            cand = [i for i, _ in fused[: self.s.k_rerank]]
            rr = self.rerank(query, cand)
            return [
                Hit(self.chunks[i], sc, rerank_score=sc, ranks={"bm25": rb.get(i), "dense": rd.get(i), "rerank": n})
                for n, (i, sc) in enumerate(rr[:k])
            ]
        raise ValueError(f"unknown mode {mode}")


def article_ranking(hits: list[Hit]) -> list[int]:
    """Collapse chunk hits to a ranked list of unique article ids (first occurrence wins)."""
    seen, out = set(), []
    for h in hits:
        a = h.chunk["article_id"]
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out
