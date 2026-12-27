import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from newsrag.config import Settings
from newsrag.retrieval import Hit


def chunk(i, title, text, topic="Ekonomi & Keuangan"):
    return {"chunk_id": f"{i}-0", "article_id": i, "idx": 0, "title": title, "url": f"https://example.com/{i}", "published": "2025-10-20", "topic": topic, "text": text}


CHUNKS = [
    chunk(1, "Inflasi Terjaga", "Presiden menyatakan inflasi berada di sekitar 2 persen pada sidang kabinet. Angka itu salah satu terendah di G20."),
    chunk(2, "Bunga Utang 2026", "Pemerintah mengalokasikan Rp 599,44 triliun untuk membayar bunga utang pada RAPBN 2026. Angka ini naik 8,6 persen."),
    chunk(3, "Razia Miras", "Polresta memusnahkan 38.875 botol minuman keras hasil razia gabungan di Bogor.", "Hukum & Kriminalitas"),
]


class StubRetriever:
    """Returns fixed hits with a chosen rerank score, so graph logic can be tested without any model."""

    def __init__(self, score: float, chunks=CHUNKS):
        self.score, self.chunks, self.calls = score, chunks, []
        self.s = Settings()

    def search(self, query, mode="hybrid_rerank", topic=None, k=5):
        self.calls.append(query)
        return [Hit(c, self.score - n, rerank_score=self.score - n) for n, c in enumerate(self.chunks[:k])]


@pytest.fixture
def stub_high():
    return StubRetriever(score=7.0)


@pytest.fixture
def stub_low():
    return StubRetriever(score=-6.0)
