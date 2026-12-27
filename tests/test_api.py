from fastapi.testclient import TestClient

from newsrag.api import create_app
from newsrag.config import Settings
from newsrag.service import Service


def make_client(stub, per_minute=100):
    svc = Service(Settings(), retriever=stub, llm=None)
    import dataclasses

    return TestClient(create_app(svc, dataclasses.replace(Settings(), rate_limit_per_min=per_minute)))


def test_health_reports_mode(stub_high):
    r = make_client(stub_high).get("/health").json()
    assert r["status"] == "ok" and r["mode"] == "extractive" and r["chunks"] == 3


def test_ask_returns_answer_sources_and_trace(stub_high):
    r = make_client(stub_high).post("/api/ask", json={"question": "Berapa anggaran bunga utang RAPBN 2026?"}).json()
    assert r["sources"] and r["trace"][0]["node"] == "validate" and r["latency_ms"] >= 0


def test_rejects_empty_and_long_questions(stub_high):
    c = make_client(stub_high)
    assert c.post("/api/ask", json={"question": "   "}).status_code == 422
    assert c.post("/api/ask", json={"question": "a" * 400}).status_code == 422


def test_rate_limit(stub_high):
    c = make_client(stub_high, per_minute=2)
    codes = [c.post("/api/ask", json={"question": "inflasi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_unknown_topic_is_ignored_not_an_error(stub_high):
    assert make_client(stub_high).post("/api/ask", json={"question": "inflasi", "topic": "bogus"}).status_code == 200


def test_index_page_served(stub_high):
    r = make_client(stub_high).get("/")
    assert r.status_code == 200 and "Asisten Berita" in r.text
