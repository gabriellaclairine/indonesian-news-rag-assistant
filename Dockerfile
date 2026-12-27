FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed PORT=7860

# non-root user (Hugging Face Spaces runs containers as uid 1000)
RUN useradd -m -u 1000 app
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY data ./data

# Bake the models and the search index into the image so a cold start only has to load them.
RUN python scripts/build_index.py \
 && python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder as T; T('BAAI/bge-reranker-v2-m3-int8')" \
 && chown -R app:app /app
USER app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request,os;urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health')"
CMD ["sh", "-c", "uvicorn newsrag.api:app_factory --factory --host 0.0.0.0 --port ${PORT}"]
