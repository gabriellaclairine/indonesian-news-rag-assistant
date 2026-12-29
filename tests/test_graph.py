from langchain_core.language_models.fake_chat_models import FakeListChatModel

from newsrag.config import Settings
from newsrag.graph import ABSTAIN_TEXT, build_graph, extractive_answer, format_result
from newsrag.service import Service

S = Settings()


def run(retriever, llm, q="Berapa anggaran bunga utang negara dalam RAPBN 2026?"):
    g = build_graph(retriever, llm, S)
    return g.invoke({"question": q})


def nodes(state):
    return [t["node"] for t in state["trace"]]


def test_generative_path_with_valid_citations(stub_high):
    out = run(stub_high, FakeListChatModel(responses=["Anggarannya Rp 599,44 triliun [2]."]))
    assert out["mode"] == "generative" and out["verified"] is True
    assert nodes(out) == ["validate", "retrieve", "generate", "verify"]


def test_invalid_citation_falls_back_to_extractive(stub_high):
    out = run(stub_high, FakeListChatModel(responses=["Anggarannya besar sekali [9]."]))
    assert out["mode"] == "extractive" and out["verified"] is False
    assert "[" in out["answer"]


def test_answer_without_any_citation_is_not_trusted(stub_high):
    out = run(stub_high, FakeListChatModel(responses=["Anggarannya sekitar enam ratus triliun."]))
    assert out["mode"] == "extractive" and out["verified"] is False


def test_no_llm_gives_extractive_answer_with_sources(stub_high):
    out = run(stub_high, None)
    assert out["mode"] == "extractive"
    assert "599,44" in out["answer"]


def test_weak_evidence_abstains_without_calling_the_llm(stub_low):
    llm = FakeListChatModel(responses=["tidak boleh dipakai"])
    out = run(stub_low, llm, q="Siapa pemenang Piala Dunia 2022?")
    assert out["mode"] == "abstain" and out["answer"] == ABSTAIN_TEXT and out["docs"] == []
    assert "generate" not in nodes(out)
    assert len(stub_low.calls) == 1  # far below the threshold: no rewrite attempt


def test_borderline_evidence_triggers_one_rewrite_then_abstains():
    from conftest import StubRetriever

    r = StubRetriever(score=S.min_rerank_score - 1.0)  # weak but inside the rewrite window
    out = run(r, None, q="Apa itu inflasi tahun ini?")
    assert nodes(out)[:4] == ["validate", "retrieve", "rewrite", "retrieve"]
    assert out["mode"] == "abstain" and len(r.calls) == 2 and r.calls[1] != r.calls[0]


def test_format_result_numbers_sources_like_citations(stub_high):
    res = format_result(run(stub_high, None))
    assert [s["n"] for s in res["sources"]] == [1, 2, 3]
    assert res["sources"][0]["url"].startswith("https://")


def test_extractive_answer_with_no_overlap_abstains():
    assert extractive_answer("zzz qqq", [{"text": "Kalimat ini panjang tetapi tidak berkaitan sama sekali dengan itu."}]) == ABSTAIN_TEXT


def test_llm_refusal_becomes_an_abstention(stub_high):
    out = run(stub_high, FakeListChatModel(responses=["Informasi tersebut tidak ditemukan dalam konteks."]))
    assert out["mode"] == "abstain" and out["answer"] == ABSTAIN_TEXT and out["docs"] == []


def test_alternative_citation_brackets_are_normalised(stub_high):
    out = run(stub_high, FakeListChatModel(responses=["Anggarannya Rp 599,44 triliun【2†L1】."]))
    assert out["mode"] == "generative" and out["answer"].endswith("[2].")


def test_stream_shows_sources_before_the_llm_answer(stub_high):
    service = Service(retriever=stub_high, llm=FakeListChatModel(responses=["Anggarannya Rp 599,44 triliun [2]."]), settings=stub_high.s)
    first, last = list(service.ask_stream("Berapa anggaran bunga utang?"))
    assert first["pending"] and first["mode"] == "extractive" and first["sources"]
    assert not last["pending"] and last["mode"] == "generative"


def test_stream_abstains_without_a_preview(stub_low):
    service = Service(retriever=stub_low, llm=FakeListChatModel(responses=["tidak boleh dipakai"]), settings=stub_low.s)
    results = list(service.ask_stream("Siapa pemenang Piala Dunia?"))
    assert [r["mode"] for r in results] == ["abstain"]
