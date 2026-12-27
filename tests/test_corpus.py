from newsrag.corpus import build_chunks, clean_text, split_text


def test_clean_text_removes_scraping_furniture():
    raw = "Paragraf satu.\nSCROLL TO CONTINUE WITH CONTENT\nADVERTISEMENT\nParagraf dua.\nSimak juga Video: Sesuatu"
    assert clean_text(raw) == "Paragraf satu.\nParagraf dua."


def test_split_text_respects_max_and_keeps_all_words():
    para = " ".join(f"kata{i}." for i in range(100))
    text = "\n".join([para] * 6)
    chunks = split_text(text, target=170, max_words=260)
    assert all(len(c.split()) <= 260 for c in chunks)
    assert sum(len(c.split()) for c in chunks) == 600


def test_short_tail_is_merged():
    para = " ".join("kata" for _ in range(180))
    chunks = split_text(para + "\n" + "ekor pendek saja")
    assert len(chunks) == 1 and chunks[0].endswith("ekor pendek saja")


def test_build_chunks_carries_metadata():
    arts = [{"id": 7, "title": "Judul", "url": "u", "published": "2025-10-01", "topic": "T", "text": "Isi berita yang cukup panjang. " * 5}]
    c = build_chunks(arts)
    assert c[0].article_id == 7 and c[0].chunk_id == "7-0" and c[0].embed_text.startswith("Judul.")
