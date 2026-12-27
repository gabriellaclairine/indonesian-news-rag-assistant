from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v else default


@dataclass(frozen=True)
class Settings:
    articles_path: Path = field(default_factory=lambda: Path(_env("ARTICLES_PATH", str(ROOT / "data" / "articles.csv"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", str(ROOT / "index"))))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))
    rerank_model: str = field(default_factory=lambda: _env("RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8"))
    use_rerank: bool = field(default_factory=lambda: _env("USE_RERANK", "1") == "1")
    # retrieval sizes
    k_first_stage: int = 30
    k_rerank: int = 10
    k_final: int = 5
    # an answer needs at least this reranker score on the best chunk, otherwise the graph abstains (calibrated in eval/)
    min_rerank_score: float = field(default_factory=lambda: float(_env("MIN_RERANK_SCORE", "2.5")))
    # llm
    llm_provider: str | None = field(default_factory=lambda: _env("LLM_PROVIDER"))
    llm_model: str | None = field(default_factory=lambda: _env("LLM_MODEL"))
    # api
    max_question_chars: int = 300
    rate_limit_per_min: int = field(default_factory=lambda: int(_env("RATE_LIMIT_PER_MIN", "12")))
