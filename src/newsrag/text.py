from __future__ import annotations

import re

# small Indonesian stopword list: enough to keep BM25 focused on content words, no stemmer to keep the pipeline simple
STOPWORDS = frozenset(
    """yang dan di ke dari untuk dengan pada itu ini atau juga akan adalah ada dalam oleh sebagai karena saat telah sudah
    tidak bisa dapat agar para serta kami kita mereka dia ia saya anda apa siapa kapan dimana di mana mengapa kenapa bagaimana
    berapa apakah ya tak lebih sebuah suatu antara hingga sampai tentang terkait soal seperti jika bila namun tetapi tapi
    pun lah kah nya lagi masih hanya sangat paling setelah sebelum selama dalam kepada bagi secara yaitu yakni ujar kata
    menurut mengenai""".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
