from conftest import CHUNKS
from newsrag.retrieval import Hit, Retriever, article_ranking
from newsrag.text import tokenize


def test_tokenize_drops_stopwords_and_keeps_numbers():
    assert tokenize("Berapa anggaran bunga utang di RAPBN 2026?") == ["anggaran", "bunga", "utang", "rapbn", "2026"]


def test_rrf_rewards_agreement_between_rankings():
    a = [(1, 9.0), (2, 8.0), (3, 7.0)]
    b = [(2, 0.9), (1, 0.8), (4, 0.7)]
    fused = Retriever.rrf(a, b)
    assert [i for i, _ in fused[:2]] in ([1, 2], [2, 1])
    assert fused[0][1] > fused[2][1]


def test_bm25_finds_the_matching_chunk_without_any_model():
    r = Retriever(chunks=CHUNKS)
    hits = r.search("anggaran bunga utang RAPBN 2026", mode="bm25", k=2)
    assert hits[0].chunk["article_id"] == 2


def test_bm25_topic_filter():
    r = Retriever(chunks=CHUNKS)
    hits = r.search("botol minuman keras inflasi", mode="bm25", topic="Hukum & Kriminalitas", k=3)
    assert {h.chunk["article_id"] for h in hits} == {3}


def test_article_ranking_dedupes_in_order():
    hits = [Hit(CHUNKS[1], 1), Hit(CHUNKS[1], 1), Hit(CHUNKS[0], 1)]
    assert article_ranking(hits) == [2, 1]
