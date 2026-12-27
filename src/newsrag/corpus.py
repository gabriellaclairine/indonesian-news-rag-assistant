"""Load the article CSV and split articles into retrievable chunks."""
from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass
from pathlib import Path

# scraped page furniture that is not article content (found in 985 of 1,000 articles)
_NOISE_LINE = re.compile(r"^(SCROLL TO CONTINUE WITH CONTENT|ADVERTISEMENT|Saksikan LiveDetik.*|Simak juga Video.*|Baca juga.*)\s*$", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“(])")


@dataclass
class Chunk:
    chunk_id: str
    article_id: int
    idx: int
    title: str
    url: str
    published: str
    topic: str
    text: str

    @property
    def embed_text(self) -> str:
        # the title carries the main entities, so it is part of what gets embedded and searched
        return f"{self.title}. {self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(text: str) -> str:
    text = text.replace("SCROLL TO CONTINUE WITH CONTENT", "")
    lines = [ln.strip() for ln in text.replace("\r", "").split("\n")]
    return "\n".join(ln for ln in lines if ln and not _NOISE_LINE.match(ln))


def load_articles(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["id"] = int(r["id"])
        r["text"] = clean_text(r["text"])
    return rows


def _words(s: str) -> int:
    return len(s.split())


def split_text(text: str, target: int = 170, max_words: int = 260) -> list[str]:
    """Greedy merge of paragraphs up to ~target words; oversized paragraphs are split by sentence."""
    paras = [p.strip() for p in text.replace("\r", "").split("\n") if p.strip()]
    units: list[str] = []
    for p in paras:
        if _words(p) <= max_words:
            units.append(p)
        else:
            cur: list[str] = []
            for s in _SENT.split(p):
                cur.append(s)
                if _words(" ".join(cur)) >= target:
                    units.append(" ".join(cur))
                    cur = []
            if cur:
                units.append(" ".join(cur))
    chunks: list[str] = []
    buf: list[str] = []
    for u in units:
        if buf and _words(" ".join(buf + [u])) > max_words:
            chunks.append("\n".join(buf))
            buf = []
        buf.append(u)
        if _words(" ".join(buf)) >= target:
            chunks.append("\n".join(buf))
            buf = []
    if buf:
        # a short tail joins the previous chunk instead of becoming a tiny chunk of its own
        if chunks and _words(" ".join(buf)) < 40:
            chunks[-1] += "\n" + "\n".join(buf)
        else:
            chunks.append("\n".join(buf))
    return chunks


def build_chunks(articles: list[dict]) -> list[Chunk]:
    out: list[Chunk] = []
    for a in articles:
        for i, t in enumerate(split_text(a["text"])):
            out.append(Chunk(f'{a["id"]}-{i}', a["id"], i, a["title"], a["url"], a["published"], a["topic"], t))
    return out
