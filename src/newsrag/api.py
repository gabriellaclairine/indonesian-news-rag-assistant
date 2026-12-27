"""FastAPI app: POST /api/ask, GET /health and a small single-page UI at /."""
from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .config import Settings

STATIC = Path(__file__).parent / "static"


class AskBody(BaseModel):
    question: str
    topic: str | None = None


class RateLimiter:
    """Sliding window per client IP. Public demos with a paid LLM key need a cap."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return False
        q.append(now)
        return True


def create_app(service=None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    holder = {"svc": service}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if holder["svc"] is None:
            from .netfix import use_system_certs
            from .service import Service

            use_system_certs()
            holder["svc"] = Service(settings)
            holder["svc"].warmup()
        yield

    app = FastAPI(title="Indonesian News RAG Assistant", version="0.1.0", lifespan=lifespan)
    limiter = RateLimiter(settings.rate_limit_per_min)

    @app.get("/health")
    def health():
        return holder["svc"].info()

    @app.post("/api/ask")
    def ask(body: AskBody, request: Request):
        q = " ".join(body.question.split())
        if not q:
            raise HTTPException(422, "Pertanyaan tidak boleh kosong.")
        if len(q) > settings.max_question_chars:
            raise HTTPException(422, f"Pertanyaan terlalu panjang (maksimal {settings.max_question_chars} karakter).")
        client = request.headers.get("x-forwarded-for", request.client.host if request.client else "unknown").split(",")[0].strip()
        if not limiter.allow(client):
            return JSONResponse({"detail": "Terlalu banyak permintaan. Coba lagi sebentar."}, status_code=429)
        return holder["svc"].ask(q, body.topic)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app


def app_factory() -> FastAPI:  # uvicorn newsrag.api:app_factory --factory
    return create_app()
